"""Diffusion policy: the ACT observation encoder and a noise-prediction MLP.

Restored from the pre-refactor ``PolicyNet(kind="diffusion")``. Training draws
a noise level ``t`` in ``{1/K, ..., 1}`` and learns epsilon in
``noisy = action + t * epsilon``. Sampling starts from Gaussian noise and runs
``denoise_epsilon`` over the same K levels.

One change from the pre-refactor net: the observation is encoded once per
chunk, and only the noise net runs K times. That is how Diffusion Policy
(Chi et al., 2023) is deployed. The pre-refactor net re-ran the encoders at
every level.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from sensor_sim.policies.act.modeling_act import ACTPolicy, PolicyNet
from sensor_sim.policies.base import ACTION, OBS_IMAGE, OBS_STATE
from sensor_sim.policies.diffusion.configuration_diffusion import DiffusionConfig
from sensor_sim.policies.processors import scale_action, unscale_action
from sensor_sim.utils.profiler import span


def denoise_epsilon(sample: torch.Tensor, predict: Callable[[torch.Tensor, float], torch.Tensor], steps: int = 8):
    """Invert ``noisy = clean + t * epsilon`` over t = 1, (K-1)/K, ..., 1/K.

    ``predict(sample, t)`` returns epsilon. The same epsilon is reused at the
    next smaller t, so a perfect predictor returns the clean sample.
    """
    steps = int(steps)
    for step in range(steps, 0, -1):
        scale = step / float(steps)
        with span("denoise_step", f"t={step}/{steps}"):
            epsilon = predict(sample, scale)
        clean = sample - scale * epsilon
        sample = clean + ((step - 1) / float(steps)) * epsilon
    return sample


class DiffusionNet(nn.Module):
    """Condition from ``PolicyNet.features``; epsilon from an MLP on (condition, time, noisy chunk)."""

    def __init__(
        self,
        use_second: bool,
        chunk: int = 8,
        sensors: tuple[str, ...] = (),
        dropout: float = 0.0,
        steps: int = 8,
        sample_seed: int = 0,
    ) -> None:
        super().__init__()
        self.chunk = int(chunk)
        self.steps = int(steps)
        self.sample_seed = int(sample_seed)
        self.encoder = PolicyNet("act", use_second=use_second, chunk=chunk, sensors=sensors, dropout=dropout)
        # The ACT regression head is not used by this policy.
        self.encoder.head.requires_grad_(False)
        self.time_net = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32))
        self.noise_net = nn.Sequential(
            nn.Linear(128 + 32 + self.chunk * 5, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.chunk * 5),
        )

    def epsilon(self, cond: torch.Tensor, noisy: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        step = self.time_net(time.view(-1, 1))
        flat = noisy.reshape(noisy.shape[0], -1)
        return self.noise_net(torch.cat([cond, step, flat], dim=-1)).view(-1, self.chunk, 5)

    def condition(self, rgb, state, extra=None, extras=None, imu=None, event_packet=None) -> torch.Tensor:
        return self.encoder.features(rgb, state, extra, extras, imu, event_packet)

    def sample_chunk(self, rgb, state, extra=None, extras=None, imu=None, event_packet=None) -> torch.Tensor:
        with span("encode_obs"):
            cond = self.condition(rgb, state, extra, extras, imu, event_packet)

        def predict(sample: torch.Tensor, scale: float) -> torch.Tensor:
            time = torch.full((sample.shape[0],), scale, device=sample.device)
            return self.epsilon(cond, sample, time)

        generator = torch.Generator(device=rgb.device).manual_seed(self.sample_seed)
        sample = torch.randn(rgb.shape[0], self.chunk, 5, device=rgb.device, generator=generator)
        return denoise_epsilon(sample, predict, self.steps)


class DiffusionPolicy(ACTPolicy):
    """Same observation processing and normalization as ACT; epsilon-prediction loss."""

    name = "diffusion"

    def __init__(self, config: DiffusionConfig | None = None, stats: dict | None = None) -> None:
        config = config or DiffusionConfig()
        super().__init__(config, stats)  # type: ignore[arg-type]
        self.model = DiffusionNet(  # type: ignore[assignment]
            use_second=self.use_second,
            chunk=config.chunk,
            sensors=self.sensors,
            dropout=config.dropout,
            steps=config.denoise_steps,
            sample_seed=config.sample_seed,
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        model: DiffusionNet = self.model  # type: ignore[assignment]
        target = scale_action(batch[ACTION], self.action_mean, self.action_std)
        cond = model.condition(batch[f"{OBS_IMAGE}.rgb"], batch[OBS_STATE], **self._inputs(batch))
        steps = model.steps
        draw = torch.randint(1, steps + 1, (target.shape[0],), device=target.device)
        scale = draw.float().view(-1, 1, 1) / float(steps)
        noise = torch.randn_like(target)
        prediction = model.epsilon(cond, target + scale * noise, scale.view(-1))
        loss = torch.mean((prediction - noise) ** 2)
        return loss, {"mse": float(loss.detach())}

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        batch = self.to_model_device(batch)
        chunk = self.model.sample_chunk(batch[f"{OBS_IMAGE}.rgb"], batch[OBS_STATE], **self._inputs(batch))
        return unscale_action(chunk.cpu(), self.action_mean.cpu(), self.action_std.cpu())
