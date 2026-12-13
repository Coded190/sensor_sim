"""Per-modality sensor stems shared by ACT and Diffusion Policy.

Every image modality has its own ResNet-18 trunk, trained from scratch with
GroupNorm (Diffusion Policy's choice when no pretrained weights are used; no
ImageNet weights are available offline here). A trunk returns a C×h×w feature
map. ACT turns the map into tokens with 2D sine position embeddings; Diffusion
Policy pools it with a spatial softmax. Stereo runs one trunk on both eyes
(siamese) and lets left-eye features attend to right-eye features, so
disparity can be learned without an explicit cost volume.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TRUNK_CHANNELS = 512


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(max(1, channels // 16), channels)


class _Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = _norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = _norm(out_channels)
        self.skip: nn.Module = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False), _norm(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(self.norm1(self.conv1(x)))
        hidden = self.norm2(self.conv2(hidden))
        return torch.relu(hidden + self.skip(x))


class ResNetTrunk(nn.Module):
    """ResNet-18 up to layer4. A 128×128 input gives a 512×4×4 map."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(int(in_channels), 64, 7, stride=2, padding=3, bias=False),
            _norm(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layers = nn.Sequential(
            _Block(64, 64, 1),
            _Block(64, 64, 1),
            _Block(64, 128, 2),
            _Block(128, 128, 1),
            _Block(128, 256, 2),
            _Block(256, 256, 1),
            _Block(256, 512, 2),
            _Block(512, 512, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(self.stem(x))


def sine_position_2d(feature_map: torch.Tensor, dimension: int) -> torch.Tensor:
    """ACT's 2D sine embedding: (1, dimension, h, w), y half then x half, positions scaled to (0, 2π]."""
    half = dimension // 2
    height, width = feature_map.shape[-2:]
    device = feature_map.device
    y = torch.arange(1, height + 1, dtype=torch.float32, device=device).view(height, 1).expand(height, width)
    x = torch.arange(1, width + 1, dtype=torch.float32, device=device).view(1, width).expand(height, width)
    y = y / (height + 1e-6) * 2 * math.pi
    x = x / (width + 1e-6) * 2 * math.pi
    inverse = 10000 ** (2 * (torch.arange(half, dtype=torch.float32, device=device) // 2) / half)
    x = x.unsqueeze(-1) / inverse
    y = y.unsqueeze(-1) / inverse
    pos_x = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), dim=-1).flatten(2)
    pos_y = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), dim=-1).flatten(2)
    return torch.cat((pos_y, pos_x), dim=-1).permute(2, 0, 1).unsqueeze(0)


class StereoTrunk(nn.Module):
    """One trunk on both eyes, then left tokens attend to right tokens (one residual cross-attention layer)."""

    def __init__(self, in_channels: int = 3, heads: int = 8) -> None:
        super().__init__()
        self.trunk = ResNetTrunk(in_channels)
        self.cross = nn.MultiheadAttention(TRUNK_CHANNELS, heads, batch_first=True)
        self.norm = nn.LayerNorm(TRUNK_CHANNELS)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        both = self.trunk(torch.cat([left, right], dim=0))
        left_map, right_map = both.chunk(2, dim=0)
        batch, channels, height, width = left_map.shape
        position = sine_position_2d(left_map, channels).flatten(2).transpose(1, 2)
        left_tokens = left_map.flatten(2).transpose(1, 2)
        right_tokens = right_map.flatten(2).transpose(1, 2)
        attended, _ = self.cross(left_tokens + position, right_tokens + position, right_tokens, need_weights=False)
        fused = self.norm(left_tokens + attended)
        return fused.transpose(1, 2).reshape(batch, channels, height, width)


class SensorStems(nn.Module):
    """One trunk per image modality. ``forward`` maps each name to its feature map."""

    def __init__(self, channels: dict[str, int]) -> None:
        super().__init__()
        self.names = tuple(channels)
        self.trunks = nn.ModuleDict(
            {name: StereoTrunk(count) if name == "stereo" else ResNetTrunk(count) for name, count in channels.items()}
        )

    def forward(self, images: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        maps = {}
        for name in self.names:
            trunk = self.trunks[name]
            if name == "stereo":
                maps[name] = trunk(images["stereo"], images["stereo_right"])
            else:
                maps[name] = trunk(images[name])
        return maps


class SpatialSoftmax(nn.Module):
    """Keypoints as softmax-weighted image coordinates (Finn et al. 2016; Diffusion Policy's pooling)."""

    grid: torch.Tensor

    def __init__(self, input_shape: tuple[int, int, int], keypoints: int = 32) -> None:
        super().__init__()
        channels, height, width = input_shape
        self.height, self.width = int(height), int(width)
        self.keypoints = int(keypoints)
        self.net = nn.Conv2d(channels, self.keypoints, kernel_size=1)
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, width), np.linspace(-1.0, 1.0, height))
        grid = np.stack([pos_x.reshape(-1), pos_y.reshape(-1)], axis=1)
        self.register_buffer("grid", torch.from_numpy(grid).float())

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.net(features).reshape(-1, self.height * self.width), dim=-1)
        return (weights @ self.grid).view(features.shape[0], self.keypoints * 2)


class ImuEncoder(nn.Module):
    """Standardized 6-vector (accelerometer, gyroscope) to a feature: 6 → 128 → ``out``."""

    def __init__(self, out_features: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, hidden), nn.ReLU(), nn.Linear(hidden, out_features))

    def forward(self, imu: torch.Tensor) -> torch.Tensor:
        return self.net(imu)


def modality_keep(
    batch: int,
    names: tuple[str, ...],
    rate: float,
    device: torch.device,
    *,
    drop_rgb: bool = False,
    missing: frozenset[str] = frozenset(),
) -> dict[str, torch.Tensor]:
    """Per-sample keep masks (B,) for each sensor. Each sensor is dropped with probability ``rate``.

    RGB is dropped only with ``drop_rgb``. A sensor in ``missing`` is always dropped
    (``Policy.set_missing``): an eval without that sensor.
    """
    masks = {}
    for name in names:
        if name in missing:
            masks[name] = torch.zeros(batch, device=device)
        elif (name == "rgb" and not drop_rgb) or rate <= 0.0:
            masks[name] = torch.ones(batch, device=device)
        else:
            masks[name] = (torch.rand(batch, device=device) >= rate).float()
    return masks
