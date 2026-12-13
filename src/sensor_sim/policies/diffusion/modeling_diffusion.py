"""Diffusion Policy (Chi et al. 2023), ported from LeRobot's ``policies/diffusion/modeling_diffusion.py``.

Kept from the reference: two observation steps; a 16-action horizon starting at
the oldest observation step, of which the 8 from the current step are executed;
a 1D temporal conv UNet (512, 1024, 2048) whose residual blocks are FiLM-modulated
(scale and bias) by the diffusion-step embedding and the flattened observation
features; a squared-cosine DDPM schedule over 100 steps with epsilon prediction
and an MSE loss; min/max normalization of state and actions to [-1, 1], with the
predicted clean sample clipped to that range; per-camera ResNet-18 trunks with
GroupNorm, trained from scratch, pooled by a 32-keypoint spatial softmax.

Changed for this study, and why:

- Each image modality has its own trunk from ``encoders.modules`` (LeRobot's
  ``use_separate_rgb_encoder_per_camera``); stereo uses the siamese trunk with
  cross-attention. The IMU has its own MLP feature.
- Sampling uses DDIM with 8 steps instead of DDPM over all 100, so a chunk
  costs the 8 noise-net calls counted in ``envs.timing``.
- No random crop: the policy images are 128 × 128 and both versions are fed the same way.
- With ``pretrained_stems`` the trunks start from ImageNet weights with frozen BatchNorm.
- ``modality_dropout`` zeroes a whole sensor's features per sample.

``diffusers`` is not a dependency here, so the schedule and the DDIM step are
written out below, following diffusers' ``DDPMScheduler`` and ``DDIMScheduler``
(``squaredcos_cap_v2`` betas, ``leading`` timestep spacing, ``set_alpha_to_one``).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from sensor_sim.policies.base import ACTION
from sensor_sim.policies.diffusion.configuration_diffusion import DiffusionConfig
from sensor_sim.policies.encoders.data import POLICY_CHANNELS, STATE_DIM
from sensor_sim.policies.encoders.modules import (
    TRUNK_CHANNELS,
    ImuEncoder,
    SensorStems,
    SpatialSoftmax,
    modality_keep,
)
from sensor_sim.policies.encoders.policy import SensorPolicy
from sensor_sim.utils.profiler import span

FEATURE_MAP = (TRUNK_CHANNELS, 4, 4)  # a 128 × 128 image through ResNet-18


def squaredcos_alphas_cumprod(steps: int, max_beta: float = 0.999) -> torch.Tensor:
    """ᾱ_t of diffusers' ``squaredcos_cap_v2`` schedule (Nichol & Dhariwal 2021)."""

    def alpha_bar(t: float) -> float:
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = [min(1 - alpha_bar((i + 1) / steps) / alpha_bar(i / steps), max_beta) for i in range(steps)]
    return torch.cumprod(1.0 - torch.tensor(betas, dtype=torch.float64), dim=0).float()


def ddim_timesteps(train_steps: int, inference_steps: int) -> list[int]:
    """diffusers' ``leading`` spacing: 100 train steps and 8 inference steps give 84, 72, ..., 0."""
    ratio = train_steps // inference_steps
    return [int(round(i * ratio)) for i in range(inference_steps)][::-1]


def ddim_step(
    sample: torch.Tensor,
    epsilon: torch.Tensor,
    alpha: torch.Tensor,
    alpha_prev: torch.Tensor,
    clip: float,
) -> torch.Tensor:
    """Deterministic DDIM update (eta = 0) with the clean-sample estimate clipped to ±clip."""
    clean = (sample - (1 - alpha).sqrt() * epsilon) / alpha.sqrt()
    clean = clean.clamp(-clip, clip)
    return alpha_prev.sqrt() * clean + (1 - alpha_prev).sqrt() * epsilon


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        scale = math.log(10000) / (half - 1)
        frequency = torch.exp(torch.arange(half, device=x.device) * -scale)
        angle = x.float().unsqueeze(-1) * frequency.unsqueeze(0)
        return torch.cat((angle.sin(), angle.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    """Conv1d, GroupNorm, Mish."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, groups: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock1d(nn.Module):
    """Two conv blocks; the condition sets a per-channel scale and bias (FiLM) between them."""

    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, kernel_size: int, groups: int, scale: bool):
        super().__init__()
        self.out_channels = int(out_channels)
        self.scale = bool(scale)
        self.conv1 = Conv1dBlock(in_channels, out_channels, kernel_size, groups)
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_channels * (2 if scale else 1)))
        self.conv2 = Conv1dBlock(out_channels, out_channels, kernel_size, groups)
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        embed = self.cond_encoder(cond).unsqueeze(-1)
        if self.scale:
            out = embed[:, : self.out_channels] * out + embed[:, self.out_channels :]
        else:
            out = out + embed
        return self.conv2(out) + self.residual(x)


class ConditionalUnet1d(nn.Module):
    def __init__(self, config: DiffusionConfig, global_cond_dim: int) -> None:
        super().__init__()
        embed = int(config.diffusion_step_embed_dim)
        self.step_encoder = nn.Sequential(
            SinusoidalEmbedding(embed), nn.Linear(embed, embed * 4), nn.Mish(), nn.Linear(embed * 4, embed)
        )
        cond_dim = embed + int(global_cond_dim)
        dims = [int(value) for value in config.down_dims]
        in_out = [(int(config.action_dim), dims[0]), *zip(dims[:-1], dims[1:], strict=True)]
        block = {
            "cond_dim": cond_dim,
            "kernel_size": int(config.kernel_size),
            "groups": int(config.n_groups),
            "scale": bool(config.use_film_scale_modulation),
        }
        self.down = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(in_out):
            last = index >= len(in_out) - 1
            self.down.append(
                nn.ModuleList(
                    [
                        ResidualBlock1d(dim_in, dim_out, **block),
                        ResidualBlock1d(dim_out, dim_out, **block),
                        nn.Conv1d(dim_out, dim_out, 3, 2, 1) if not last else nn.Identity(),
                    ]
                )
            )
        self.mid = nn.ModuleList([ResidualBlock1d(dims[-1], dims[-1], **block) for _ in range(2)])
        self.up = nn.ModuleList()
        for index, (dim_out, dim_in) in enumerate(reversed(in_out[1:])):
            last = index >= len(in_out) - 1
            self.up.append(
                nn.ModuleList(
                    [
                        ResidualBlock1d(dim_in * 2, dim_out, **block),
                        ResidualBlock1d(dim_out, dim_out, **block),
                        nn.ConvTranspose1d(dim_out, dim_out, 4, 2, 1) if not last else nn.Identity(),
                    ]
                )
            )
        self.final = nn.Sequential(
            Conv1dBlock(dims[0], dims[0], int(config.kernel_size), int(config.n_groups)),
            nn.Conv1d(dims[0], int(config.action_dim), 1),
        )

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, global_cond: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        cond = torch.cat([self.step_encoder(timestep), global_cond], dim=-1)
        skips = []
        for level in self.down:
            first, second, downsample = level  # type: ignore[misc]
            x = second(first(x, cond), cond)
            skips.append(x)
            x = downsample(x)
        for module in self.mid:
            x = module(x, cond)
        for level in self.up:
            first, second, upsample = level  # type: ignore[misc]
            x = torch.cat((x, skips.pop()), dim=1)
            x = upsample(second(first(x, cond), cond))
        return self.final(x).transpose(1, 2)


class ObservationEncoder(nn.Module):
    """Per-step features: state, then each image's spatial-softmax keypoints, then the IMU."""

    def __init__(self, config: DiffusionConfig, image_names: tuple[str, ...], use_imu: bool) -> None:
        super().__init__()
        keypoints = int(config.spatial_softmax_num_keypoints)
        self.image_names = tuple(image_names)
        self.stems = SensorStems({name: POLICY_CHANNELS[name] for name in self.image_names}, config.pretrained_stems)
        self.pools = nn.ModuleDict({name: SpatialSoftmax(FEATURE_MAP, keypoints) for name in self.image_names})
        self.outs = nn.ModuleDict({name: nn.Linear(keypoints * 2, keypoints * 2) for name in self.image_names})
        self.imu = ImuEncoder(int(config.imu_features)) if use_imu else None
        self.feature_dim = (
            STATE_DIM + keypoints * 2 * len(self.image_names) + (int(config.imu_features) if use_imu else 0)
        )

    def forward(self, inputs: dict[str, torch.Tensor], keep: dict[str, torch.Tensor]) -> torch.Tensor:
        state = inputs["state"]
        batch, steps = state.shape[:2]

        def flat(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(batch * steps, *value.shape[2:])

        images = {name: flat(inputs[name]) for name in self.image_names}
        if "stereo" in self.image_names:
            images["stereo_right"] = flat(inputs["stereo_right"])
        maps = self.stems(images)
        features = [state]
        for name in self.image_names:
            feature = F.relu(self.outs[name](self.pools[name](maps[name]))).view(batch, steps, -1)
            features.append(feature * keep[name].view(batch, 1, 1))
        if self.imu is not None:
            features.append(self.imu(inputs["imu"]) * keep["imu"].view(batch, 1, 1))
        return torch.cat(features, dim=-1).flatten(1)


class DiffusionNet(nn.Module):
    alphas_cumprod: torch.Tensor

    def __init__(self, config: DiffusionConfig, image_names: tuple[str, ...], use_imu: bool) -> None:
        super().__init__()
        self.config = config
        self.encoder = ObservationEncoder(config, image_names, use_imu)
        self.unet = ConditionalUnet1d(config, self.encoder.feature_dim * int(config.n_obs_steps))
        self.register_buffer("alphas_cumprod", squaredcos_alphas_cumprod(int(config.num_train_timesteps)))
        self.names = (*image_names, "imu") if use_imu else tuple(image_names)
        self.missing: frozenset[str] = frozenset()

    def condition(self, inputs: dict[str, torch.Tensor], dropout: float = 0.0) -> torch.Tensor:
        batch = inputs["state"].shape[0]
        keep = modality_keep(
            batch,
            self.names,
            dropout if self.training else 0.0,
            inputs["state"].device,
            drop_rgb=bool(self.config.dropout_rgb),
            missing=self.missing,
        )
        return self.encoder(inputs, keep)

    def loss(self, inputs: dict[str, torch.Tensor], target: torch.Tensor, dropout: float) -> torch.Tensor:
        cond = self.condition(inputs, dropout)
        noise = torch.randn_like(target)
        steps = torch.randint(0, int(self.config.num_train_timesteps), (target.shape[0],), device=target.device)
        alpha = self.alphas_cumprod[steps].view(-1, 1, 1)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        return F.mse_loss(self.unet(noisy, steps, cond), noise)

    def sample(self, inputs: dict[str, torch.Tensor], generator: torch.Generator) -> torch.Tensor:
        with span("encode_obs"):
            cond = self.condition(inputs)
        batch = cond.shape[0]
        device = cond.device
        sample = torch.randn(
            batch, int(self.config.horizon), int(self.config.action_dim), device=device, generator=generator
        )
        timesteps = ddim_timesteps(int(self.config.num_train_timesteps), int(self.config.num_inference_steps))
        ratio = int(self.config.num_train_timesteps) // int(self.config.num_inference_steps)
        one = torch.ones((), device=device)
        for step in timesteps:
            with span("denoise_step", f"t={step}"):
                epsilon = self.unet(sample, torch.full((batch,), step, dtype=torch.long, device=device), cond)
            previous = step - ratio
            alpha_prev = self.alphas_cumprod[previous] if previous >= 0 else one
            sample = ddim_step(
                sample, epsilon, self.alphas_cumprod[step], alpha_prev, float(self.config.clip_sample_range)
            )
        return sample


class DiffusionPolicy(SensorPolicy):
    """Denoises 16 actions from two observation steps and executes the 8 from the current step."""

    name = "diffusion"
    state_mode = "unit"
    action_mode = "unit"

    def __init__(self, config: DiffusionConfig | None = None, stats: dict | None = None) -> None:
        config = config or DiffusionConfig()
        self.n_obs_steps = int(config.n_obs_steps)
        super().__init__(config, stats)
        self.model = DiffusionNet(config, self.image_names, self.use_imu)
        self._noise: torch.Generator | None = None
        self._episode_seed = 0

    def training_horizon(self) -> int:
        return int(self.config.horizon)

    def drop_last_frames(self) -> int:
        """LeRobot's ``drop_n_last_frames``: horizon - executed - observation steps + 1 = 7."""
        return int(self.config.horizon) - int(self.config.chunk) - self.n_obs_steps + 1

    def make_optimizer(self, lr: float) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.parameter_groups(lr),
            lr=float(lr),
            betas=(0.95, 0.999),
            eps=1e-8,
            weight_decay=float(self.config.weight_decay),
        )

    def lr_factor(self, step: int, total: int) -> float:
        """Linear warmup, then cosine decay to 0 (LeRobot's diffusion preset)."""
        warmup = int(self.config.warmup_steps)
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        target = self.normalize_action(batch[ACTION])
        loss = self.model.loss(self.inputs(batch), target, float(self.config.modality_dropout))
        return loss, {"mse": float(loss.detach())}

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        if seed is not None:
            self._episode_seed = int(seed)
            self._noise = None

    def noise(self, device: torch.device) -> torch.Generator:
        """One stream per episode: every replan draws fresh noise, and a rerun of the episode repeats it.

        Restarting it at each replan repeated one noise sample's action error, which
        added up over the push (1.9 mrad of yaw per step with seed 0).
        """
        if self._noise is None or self._noise.device != device:
            self._noise = torch.Generator(device=device).manual_seed(int(self.config.sample_seed) + self._episode_seed)
        return self._noise

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        batch = self.to_model_device(batch)
        inputs = self.inputs(batch)
        sample = self.model.sample(inputs, self.noise(inputs["state"].device))
        start = self.n_obs_steps - 1
        actions = sample[:, start : start + int(self.config.chunk)]
        return self.unnormalize_action(actions).cpu()
