"""ACT (Zhao et al. 2023), ported from LeRobot's ``policies/act/modeling_act.py``.

Kept from the reference: the CVAE encoder over [CLS, state, action chunk] with a
32-d style latent and KL weight 10 (z = 0 at inference); the post-norm
transformer encoder over [latent, state, image tokens] with learned 1D and 2D
sine position embeddings; one decoder layer (the original's effective depth)
with learned queries; an L1 loss on mean/std-normalized actions.

Changed for this study, and why:

- Every image modality has its own ResNet-18 stem (``encoders.modules``). With
  ``pretrained_stems`` each starts from the ImageNet weights with frozen
  BatchNorm, as in LeRobot, also for Stokes, iToF and event images. Without it
  they are trained from scratch with GroupNorm.
- Each modality's tokens get a learned modality embedding, and the IMU gets its
  own token, so the encoder can tell the sensors apart.
- ``modality_dropout`` masks a whole sensor's tokens (key padding) per sample.
- The learning rate warms up and decays, and gradients are clipped at norm 1
  (LeRobot: constant rate, clip 10), so the from-scratch stem does not collapse.
- The chunk is 8 with all 8 executed, to keep the 20 Hz timing in
  ``envs.timing``; the paper uses 100 at 50 Hz.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sensor_sim.policies.act.configuration_act import ACTConfig
from sensor_sim.policies.base import ACTION, OBS_IMAGE
from sensor_sim.policies.encoders.data import ACTION_IS_PAD, POLICY_CHANNELS, STATE_DIM
from sensor_sim.policies.encoders.modules import (
    TRUNK_CHANNELS,
    ImuEncoder,
    SensorStems,
    modality_keep,
    sine_position_2d,
)
from sensor_sim.policies.encoders.policy import SensorPolicy


def sinusoidal_table(positions: int, dimension: int) -> torch.Tensor:
    """1D sine table (positions, dimension) as in "Attention Is All You Need"."""
    position = np.arange(positions)[:, None]
    hidden = np.arange(dimension)[None, :]
    table = position / np.power(10000, 2 * (hidden // 2) / dimension)
    table[:, 0::2] = np.sin(table[:, 0::2])
    table[:, 1::2] = np.cos(table[:, 1::2])
    return torch.from_numpy(table).float()


class EncoderLayer(nn.Module):
    """Post-norm self-attention layer; inputs are (sequence, batch, dim)."""

    def __init__(self, dim: int, heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout)
        self.linear1 = nn.Linear(dim, feedforward)
        self.linear2 = nn.Linear(feedforward, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, pos: torch.Tensor | None = None, padding: torch.Tensor | None = None):
        query = x if pos is None else x + pos
        x = self.norm1(x + self.dropout1(self.self_attn(query, query, x, key_padding_mask=padding)[0]))
        x = self.norm2(x + self.dropout2(self.linear2(self.dropout(F.relu(self.linear1(x))))))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(dim, heads, dropout=dropout)
        self.linear1 = nn.Linear(dim, feedforward)
        self.linear2 = nn.Linear(feedforward, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, memory, query_pos, memory_pos, memory_padding=None):
        query = x + query_pos
        x = self.norm1(x + self.dropout1(self.self_attn(query, query, x)[0]))
        attended = self.multihead_attn(x + query_pos, memory + memory_pos, memory, key_padding_mask=memory_padding)[0]
        x = self.norm2(x + self.dropout2(attended))
        x = self.norm3(x + self.dropout3(self.linear2(self.dropout(F.relu(self.linear1(x))))))
        return x


class ACTNet(nn.Module):
    def __init__(self, config: ACTConfig, image_names: tuple[str, ...], use_imu: bool) -> None:
        super().__init__()
        dim = int(config.dim_model)
        self.config = config
        self.image_names = tuple(image_names)
        self.use_imu = bool(use_imu)
        self.chunk = int(config.chunk)
        layer = (dim, int(config.n_heads), int(config.dim_feedforward), float(config.dropout))

        # CVAE encoder: [CLS, state, actions].
        self.vae_layers = nn.ModuleList([EncoderLayer(*layer) for _ in range(int(config.n_vae_encoder_layers))])
        self.vae_cls = nn.Embedding(1, dim)
        self.vae_state = nn.Linear(STATE_DIM, dim)
        self.vae_action = nn.Linear(int(config.action_dim), dim)
        self.vae_latent = nn.Linear(dim, int(config.latent_dim) * 2)
        self.register_buffer("vae_pos", sinusoidal_table(2 + self.chunk, dim).unsqueeze(1))

        # Observation tokens.
        self.missing: frozenset[str] = frozenset()
        self.stems = SensorStems({name: POLICY_CHANNELS[name] for name in self.image_names}, config.pretrained_stems)
        if config.fusion == "gated":
            self.pol_gate = nn.Parameter(torch.tensor(-3.0))
        self.image_proj = nn.ModuleDict({name: nn.Conv2d(TRUNK_CHANNELS, dim, 1) for name in self.image_names})
        self.modality = nn.ParameterDict({name: nn.Parameter(torch.zeros(dim)) for name in self.image_names})
        self.latent_proj = nn.Linear(int(config.latent_dim), dim)
        self.state_proj = nn.Linear(STATE_DIM, dim)
        self.imu = ImuEncoder(dim) if self.use_imu else None
        self.pos_1d = nn.Embedding(3 if self.use_imu else 2, dim)

        self.encoder = nn.ModuleList([EncoderLayer(*layer) for _ in range(int(config.n_encoder_layers))])
        self.decoder = nn.ModuleList([DecoderLayer(*layer) for _ in range(int(config.n_decoder_layers))])
        self.decoder_norm = nn.LayerNorm(dim)
        self.queries = nn.Embedding(self.chunk, dim)
        self.action_head = nn.Linear(dim, int(config.action_dim))
        for parameter in [*self.encoder.parameters(), *self.decoder.parameters()]:
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def latent(
        self, state: torch.Tensor, action: torch.Tensor | None, pad: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, ...]:
        batch = state.shape[0]
        size = int(self.config.latent_dim)
        if action is None or not self.training:
            zero = torch.zeros(batch, size, device=state.device)
            return zero, zero, zero
        padding = None
        if pad is not None:
            action = action.masked_fill(pad.bool().unsqueeze(-1), 0)
            padding = F.pad(pad.bool(), (2, 0), value=False)
        tokens = torch.cat(
            [
                self.vae_cls.weight.expand(batch, -1).unsqueeze(1),
                self.vae_state(state).unsqueeze(1),
                self.vae_action(action),
            ],
            dim=1,
        ).transpose(0, 1)
        for layer in self.vae_layers:
            tokens = layer(tokens, pos=self.vae_pos, padding=padding)
        params = self.vae_latent(tokens[0])
        mu, log_sigma_x2 = params[:, :size], params[:, size:]
        sample = mu + (log_sigma_x2 / 2).exp() * torch.randn_like(mu)
        return sample, mu, log_sigma_x2

    def forward(
        self,
        inputs: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        dropout: float = 0.0,
        pad: torch.Tensor | None = None,
        *,
        mask_rates: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state = inputs["state"][:, -1]
        batch = state.shape[0]
        device = state.device
        latent, mu, log_sigma_x2 = self.latent(state, action, pad)
        names = (*self.image_names, "imu") if self.use_imu else self.image_names
        keep = modality_keep(
            batch,
            names,
            dropout if self.training else 0.0,
            device,
            drop_rgb=bool(self.config.dropout_rgb),
            missing=self.missing,
        )

        if mask_rates is not None:
            # Measure the actual per-example masks before expanding to image tokens.
            mask_rates.update({f"masked_{name}": 1 - mask.mean() for name, mask in keep.items()})

        tokens = [self.latent_proj(latent), self.state_proj(state)]
        padding = [torch.zeros(batch, 2, dtype=torch.bool, device=device)]
        if self.imu is not None:
            tokens.append(self.imu(inputs["imu"][:, -1]))
            padding.append((keep["imu"] == 0).view(batch, 1))
        pos = list(self.pos_1d.weight.unsqueeze(1))
        tokens_1d = torch.stack(tokens, dim=0)
        images = {name: inputs[name][:, -1] for name in self.stems.names} | self._right(inputs)
        if self.config.fusion == "qu":
            # Keep a three-plane pretrained stem. Zero DoLP after standardization.
            pol = images["polarization"]
            images["polarization"] = torch.cat((torch.zeros_like(pol[:, :1]), pol[:, 1:].clamp(-4, 4)), dim=1)
        maps = self.stems(images)
        image_tokens, image_pos = [], []
        for name in self.image_names:
            if self.config.fusion == "gated" and name == "polarization":
                continue
            feature = maps[name]
            position = sine_position_2d(feature, self.config.dim_model) + self.modality[name].view(1, -1, 1, 1)
            projected = self.image_proj[name](feature)
            if self.config.fusion == "gated" and name == "rgb":
                extra = self.image_proj["polarization"](maps["polarization"])
                projected = projected + self.pol_gate.sigmoid() * extra * keep["polarization"].view(batch, 1, 1, 1)
            image_tokens.append(projected.flatten(2).permute(2, 0, 1))
            image_pos.append(position.flatten(2).permute(2, 0, 1))
            count = projected.shape[-1] * projected.shape[-2]
            padding.append((keep[name] == 0).view(batch, 1).expand(batch, count))
        sequence = torch.cat([tokens_1d, *image_tokens], dim=0)
        position = torch.cat([torch.stack(pos, dim=0), *image_pos], dim=0)
        mask = torch.cat(padding, dim=1)
        memory = sequence
        for layer in self.encoder:
            memory = layer(memory, pos=position, padding=mask)
        query_pos = self.queries.weight.unsqueeze(1)
        out = torch.zeros(self.chunk, batch, self.config.dim_model, device=device)
        for layer in self.decoder:
            out = layer(out, memory, query_pos, position, memory_padding=mask)
        actions = self.action_head(self.decoder_norm(out).transpose(0, 1))
        return actions, mu, log_sigma_x2

    def _right(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"stereo_right": inputs["stereo_right"][:, -1]} if "stereo" in self.image_names else {}


class ACTPolicy(SensorPolicy):
    """ACT on the wrist sensors: a chunk of 8 actions per forward pass."""

    name = "act"

    def __init__(self, config: ACTConfig | None = None, stats: dict | None = None) -> None:
        config = config or ACTConfig()
        super().__init__(config, stats)
        if config.fusion not in {"tokens", "shuffled", "qu", "gated", "frozen"} or (
            config.fusion != "tokens" and config.condition != "stokes"
        ):
            raise ValueError("ACT fusion requires RGB and polarization")
        if config.fusion == "gated" and config.dropout_rgb:
            raise ValueError("gated fusion requires RGB")
        if config.fusion == "frozen" and not (config.rgb_source and config.rgb_sha256):
            raise ValueError("missing RGB checkpoint identity")
        self.model = ACTNet(config, self.image_names, self.use_imu)
        if config.fusion == "frozen":
            self.model.stems.trunks["rgb"].requires_grad_(False)
        if config.fusion == "shuffled":
            self.register_buffer("donors", torch.zeros(256, 3, 128, 128, dtype=torch.float16))
            self.reset()

    def reset(self, seed=None):
        super().reset(seed)
        self.donor_rng = torch.Generator().manual_seed(int(seed or 0) + 1887)

    def prepare_training(self, data):
        super().prepare_training(data)
        if self.config.fusion == "frozen":
            from pathlib import Path

            from sensor_sim.training.jobs import weights_hash

            source = Path(self.config.rgb_source)
            if weights_hash(source) != self.config.rgb_sha256:
                raise ValueError("RGB encoder drift")
            state = torch.load(source / "model.pt", map_location="cpu", weights_only=True)
            prefix = "model.stems.trunks.rgb."
            self.model.stems.trunks["rgb"].load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            )
        if self.config.fusion == "shuffled":
            frames = data[f"frames.{OBS_IMAGE}.polarization"]
            idx = torch.randperm(len(frames), generator=torch.Generator().manual_seed(18))[:256]
            if len(idx) != 256:
                raise ValueError("need 256 training frames")
            self.get_buffer("donors").copy_(frames[idx])

    def inputs(self, batch):
        if self.config.fusion == "shuffled":
            key = f"{OBS_IMAGE}.polarization"
            x = batch[key]
            if len(x) > 1:
                sample = x.roll(1, 0)
            else:
                index = int(torch.randint(256, (1,), generator=self.donor_rng))
                sample = self.get_buffer("donors")[index].float().reshape_as(x)
            batch = {**batch, key: sample}
        return super().inputs(batch)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        inputs = self.inputs(batch)
        target = self.normalize_action(batch[ACTION])
        # Copies past the episode end do not count (LeRobot masks them the same way).
        pad = batch.get(ACTION_IS_PAD)
        if pad is not None:
            target = target.masked_fill(pad.bool().unsqueeze(-1), 0)
        rates: dict[str, torch.Tensor] = {}
        prediction, mu, log_sigma_x2 = self.model(
            inputs, target, dropout=float(self.config.modality_dropout), pad=pad, mask_rates=rates
        )
        valid = torch.ones_like(target[..., 0]) if pad is None else (~pad.bool()).float()
        l1 = (torch.abs(prediction - target) * valid.unsqueeze(-1)).sum() / (valid.sum() * target.shape[-1]).clamp_min(
            1.0
        )
        kld = (-0.5 * (1 + log_sigma_x2 - mu.pow(2) - log_sigma_x2.exp())).sum(-1).mean()
        loss = l1 + float(self.config.kl_weight) * kld
        metrics = {"l1": l1.detach(), "kld": kld.detach(), **rates}
        return loss, dict(zip(metrics, torch.stack(list(metrics.values())).tolist(), strict=True))

    def lr_factor(self, step: int, total: int) -> float:
        warmup = int(self.config.lr_warmup_steps)
        if warmup <= 0:
            return 1.0
        return min(1.0, (step + 1) / warmup) * 0.5 * (1.0 + math.cos(math.pi * step / max(total, 1)))

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        batch = self.to_model_device(batch)
        prediction, _mu, _sigma = self.model(self.inputs(batch))
        return self.unnormalize_action(prediction).cpu()
