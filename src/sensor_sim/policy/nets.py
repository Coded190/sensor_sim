"""ACT and a small diffusion policy. Both read RGB, and optionally a second image.

The second image is fused through a linear layer whose weights start at zero,
so the first forward pass matches the RGB policy. A normal map does not use
ImageNet statistics, so its encoder is trained from scratch.
"""

from __future__ import annotations

import torch
from torch import nn


class _Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.bn1(self.conv1(x)))
        hidden = self.bn2(self.conv2(hidden))
        return torch.relu(hidden + self.skip(x))


class ResNet18Encoder(nn.Module):
    """ResNet-18 trunk. The output is a 128-d pooled vector, not a class logit."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(_Block(64, 64, 1), _Block(64, 64, 1))
        self.layer2 = nn.Sequential(_Block(64, 128, 2), _Block(128, 128, 1))
        self.layer3 = nn.Sequential(_Block(128, 256, 2), _Block(256, 256, 1))
        self.layer4 = nn.Sequential(_Block(256, 512, 2), _Block(512, 512, 1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(512, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.stem(x)
        hidden = self.layer1(hidden)
        hidden = self.layer2(hidden)
        hidden = self.layer3(hidden)
        hidden = self.layer4(hidden)
        return self.proj(self.pool(hidden).flatten(1))


IMAGE_SENSORS = ("stereo", "polarization", "itof", "events")


def _zero_linear(in_features: int, out_features: int) -> nn.Linear:
    layer = nn.Linear(in_features, out_features)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class SensorViT(nn.Module):
    """Self-attention on one sensor, then cross-attention from RGB patches.

    The output projection starts at zero, so the residual added to the RGB
    embedding is zero until that sensor is trained.
    """

    def __init__(self, dim: int = 128, patch: int = 16, heads: int = 4, sensor_channels: int = 3) -> None:
        super().__init__()
        self.rgb_embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.sensor_embed = nn.Conv2d(int(sensor_channels), dim, patch, stride=patch)
        block = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2, batch_first=True, dropout=0.0
        )
        self.self_attn = nn.TransformerEncoder(block, num_layers=2)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.out = _zero_linear(dim, dim)

    def forward(self, rgb: torch.Tensor, sensor: torch.Tensor) -> torch.Tensor:
        queries = self.rgb_embed(rgb).flatten(2).transpose(1, 2)
        keys = self.self_attn(self.sensor_embed(sensor).flatten(2).transpose(1, 2))
        attended, _weights = self.cross(queries, keys, keys, need_weights=False)
        return self.out(attended.mean(dim=1))


class EventPacketEncoder(nn.Module):
    """Reads a fixed-length ``[x, y, t, p]`` packet. The output projection starts at zero."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128))
        self.out = _zero_linear(128, 128)

    def forward(self, packet: torch.Tensor) -> torch.Tensor:
        return self.out(self.net(packet).mean(dim=1))


class PolicyNet(nn.Module):
    """Chunk predictor. ``kind`` is ``act`` (L1 regression) or ``diffusion`` (noise prediction).

    ``sensors`` names extra image stems. Each has its own encoder and a zero-init
    fuse, so a fine-tune that loads the RGB weights starts at the RGB action.
    The IMU branch is a zero-init map from a 6-vector onto the state token.
    """

    def __init__(self, kind: str, use_second: bool, chunk: int = 8, sensors: tuple[str, ...] = (), dropout: float = 0.1) -> None:
        super().__init__()
        if kind not in ("act", "diffusion"):
            raise ValueError(f"kind must be act or diffusion, got {kind}")
        unknown = [name for name in sensors if name not in IMAGE_SENSORS]
        if unknown:
            raise ValueError(f"unknown sensor {unknown}")
        self.kind = kind
        self.chunk = int(chunk)
        self.sensor_names = tuple(sensors)
        self.rgb = ResNet18Encoder()
        self.extra = ResNet18Encoder() if use_second else None
        self.fuse = _zero_linear(128, 128)
        self.sensor_vit = nn.ModuleDict(
            {
                name: SensorViT(sensor_channels=4 if name == "itof" else 3)
                for name in sensors
                if name != "events"
            }
        )
        self.events = EventPacketEncoder() if "events" in self.sensor_names else None
        self.imu = _zero_linear(6, 128)
        self.state = nn.Sequential(nn.Linear(8, 128), nn.ReLU(), nn.Linear(128, 128))
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, batch_first=True, dropout=float(dropout)
        )
        self.register_buffer("policy_code", torch.tensor([0.0 if kind == "act" else 1.0]))
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(128, self.chunk * 5)
        self.noise_net = nn.Sequential(
            nn.Linear(128 + 32 + self.chunk * 5, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.chunk * 5),
        )
        self.time_net = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 32))

    def features(
        self,
        rgb: torch.Tensor,
        state: torch.Tensor,
        extra: torch.Tensor | None,
        extras: dict[str, torch.Tensor] | None = None,
        imu: torch.Tensor | None = None,
        event_packet: torch.Tensor | None = None,
    ) -> torch.Tensor:
        visual = self.rgb(rgb)
        if self.extra is not None:
            if extra is None:
                raise ValueError("this checkpoint expects a second image")
            visual = visual + self.fuse(self.extra(extra))
        for name, image in (extras or {}).items():
            if name == "events":
                continue
            if name not in self.sensor_vit:
                raise ValueError(f"sensor {name} is not on this checkpoint")
            visual = visual + self.sensor_vit[name](rgb, image)
        if self.events is not None:
            if event_packet is None:
                raise ValueError("this checkpoint expects an event packet")
            visual = visual + self.events(event_packet)
        state_token = self.state(state)
        if imu is not None:
            state_token = state_token + self.imu(imu)
        tokens = torch.stack([visual, state_token], dim=1)
        return self.encoder(tokens)[:, 0]

    def forward(
        self,
        rgb: torch.Tensor,
        state: torch.Tensor,
        extra: torch.Tensor | None = None,
        noisy: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
        imu: torch.Tensor | None = None,
        event_packet: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.features(rgb, state, extra, extras, imu, event_packet)
        if self.kind == "act":
            return self.head(cond).view(-1, self.chunk, 5)
        if noisy is None or time is None:
            raise ValueError("diffusion forward needs the noisy action and the timestep")
        step = self.time_net(time.view(-1, 1))
        flat = noisy.view(noisy.shape[0], -1)
        return self.noise_net(torch.cat([cond, step, flat], dim=-1)).view(-1, self.chunk, 5)

    def sample_chunk(
        self,
        rgb: torch.Tensor,
        state: torch.Tensor,
        extra: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
        imu: torch.Tensor | None = None,
        event_packet: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full action chunk, shape ``(B, 8, 5)``, in the space the net was trained on.

        Diffusion uses ``denoise_epsilon`` at the same 8 levels used in training.
        The sample is not clipped to ``[-1, 1]``.
        """
        if self.kind == "act":
            return self.forward(rgb, state, extra, extras=extras, imu=imu, event_packet=event_packet)

        def predict(sample: torch.Tensor, scale: float) -> torch.Tensor:
            time = torch.full((sample.shape[0],), scale, device=sample.device)
            return self.forward(rgb, state, extra, sample, time, extras, imu, event_packet)

        sample = torch.randn(rgb.shape[0], self.chunk, 5, device=rgb.device)
        return denoise_epsilon(sample, predict)

    def act(
        self,
        rgb: torch.Tensor,
        state: torch.Tensor,
        extra: torch.Tensor | None = None,
        extras: dict[str, torch.Tensor] | None = None,
        imu: torch.Tensor | None = None,
        event_packet: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """First action of the chunk."""
        return self.sample_chunk(rgb, state, extra, extras, imu, event_packet)[:, 0]


def refuse_cross_policy(model: PolicyNet, state: dict) -> None:
    """An ACT checkpoint must not initialize a diffusion net. The keys match."""
    if "policy_code" not in state:
        if model.kind != "act":
            raise ValueError("reason=act_state_refused")
        return
    expected = 0.0 if model.kind == "act" else 1.0
    found = float(state["policy_code"].detach().float().view(-1)[0])
    if found != expected:
        raise ValueError(f"reason=policy_mismatch expected={expected} found={found}")


def load_rgb_weights(model: PolicyNet, state: dict) -> None:
    """Copy RGB weights. New sensor fuses and the IMU branch stay at zero."""
    refuse_cross_policy(model, state)
    own = model.state_dict()
    for key, value in state.items():
        if key == "policy_code" or key.startswith("sensor_") or key.startswith("imu."):
            continue
        if key in own and tuple(own[key].shape) == tuple(value.shape):
            own[key] = value
    model.load_state_dict(own)
    for vit in model.sensor_vit.values():
        nn.init.zeros_(vit.out.weight)
        nn.init.zeros_(vit.out.bias)
    if model.events is not None:
        nn.init.zeros_(model.events.out.weight)
        nn.init.zeros_(model.events.out.bias)
    nn.init.zeros_(model.imu.weight)
    nn.init.zeros_(model.imu.bias)


def denoise_epsilon(sample: torch.Tensor, predict) -> torch.Tensor:
    """Invert ``noisy = clean + t * epsilon`` over t = 1, 7/8, ..., 1/8.

    ``predict(sample, t)`` returns epsilon. The same epsilon is reused at the
    next smaller t, so a perfect predictor returns the clean sample.
    """
    for step in range(8, 0, -1):
        scale = step / 8.0
        epsilon = predict(sample, scale)
        clean = sample - scale * epsilon
        next_scale = (step - 1) / 8.0
        sample = clean + next_scale * epsilon
    return sample
