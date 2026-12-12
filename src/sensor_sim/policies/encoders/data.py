"""Datasets, observation history and normalization shared by the sensor policies.

Training data keeps every frame once (``frames.<key>``, float16) and each sample
holds the indices of its observation frames (``frame_index``, shape (S, T)).
``gather`` builds a batch by indexing, so a two-step observation history does
not double the frames held on the GPU.

Inside a policy every observation tensor is (B, T, ...), with T the policy's
observation steps. ``as_history`` also accepts flat (B, ...) tensors and
repeats them to T steps.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from sensor_sim.policies.base import ACTION, OBS_IMAGE, OBS_IMU, OBS_STATE

FRAMES = "frames."
FRAME_INDEX = "frame_index"
ACTION_IS_PAD = "action_is_pad"
POLICY_CHANNELS = {"rgb": 3, "polarization": 3, "stereo": 3, "itof": 3, "events": 2}
STATE_DIM = 8
IMU_DIM = 6


def image_names(sensors: tuple[str, ...]) -> tuple[str, ...]:
    """Image modalities a condition reads. RGB is always first."""
    return ("rgb", *[name for name in sensors if name != "rgb"])


def frame_keys(sensors: tuple[str, ...], use_imu: bool) -> tuple[str, ...]:
    """Batch keys that come from the stored frames (images, the right eye, the IMU)."""
    keys = [f"{OBS_IMAGE}.{name}" for name in image_names(sensors)]
    if "stereo" in sensors:
        keys.append(f"{OBS_IMAGE}.stereo_right")
    if use_imu:
        keys.append(OBS_IMU)
    return tuple(keys)


def stored_name(key: str) -> str:
    """``observations.npz`` suffix of a batch key: ``observation.images.rgb`` -> ``rgb``."""
    if key == OBS_IMU:
        return "imu"
    return key.removeprefix(f"{OBS_IMAGE}.")


def episode_samples(rows: list[dict], *, horizon: int, n_obs_steps: int = 1, drop_last: int = 0) -> list[dict]:
    """Samples of one episode: observation frames [t-T+1 .. t] and actions [t-T+1 .. t-T+horizon].

    As in LeRobot, indices outside the episode repeat the first or last frame,
    and ``action_is_pad`` marks the copies past the end. The last ``drop_last``
    frames are not used as the current step (Diffusion Policy drops 7).
    """
    count = len(rows)
    first = int(n_obs_steps) - 1
    states = np.stack([np.asarray(row["state"], dtype=np.float32) for row in rows])
    actions = np.stack([np.asarray(row.get("label", row["action"]), dtype=np.float32) for row in rows])
    samples = []
    for t in range(count - int(drop_last)):
        start = t - first
        frames = [max(0, index) for index in range(start, t + 1)]
        wanted = np.arange(start, start + int(horizon))
        action_index = np.clip(wanted, 0, count - 1)
        samples.append(
            {
                "frames": frames,
                "state": states[frames],
                "action": actions[action_index],
                "action_is_pad": wanted > count - 1,
            }
        )
    return samples


def frame_dataset(observations, samples: list[dict], *, version: str, keys: tuple[str, ...]) -> dict[str, torch.Tensor]:
    """Frames of every key once, plus each sample's frame indices, states and actions."""
    data: dict[str, torch.Tensor] = {}
    for key in keys:
        array = np.asarray(observations[f"{version}_{stored_name(key)}"])
        data[FRAMES + key] = torch.from_numpy(array.astype(np.float16))
    data[FRAME_INDEX] = torch.tensor([sample["frames"] for sample in samples], dtype=torch.long)
    data[OBS_STATE] = torch.from_numpy(np.stack([sample["state"] for sample in samples])).float()
    data[ACTION] = torch.from_numpy(np.stack([sample["action"] for sample in samples])).float()
    data[ACTION_IS_PAD] = torch.from_numpy(np.stack([sample["action_is_pad"] for sample in samples]))
    return data


def gather(data: dict[str, torch.Tensor], draw: torch.Tensor) -> dict[str, torch.Tensor]:
    """The batch for sample indices ``draw``: frame keys become (B, T, ...)."""
    draw = draw.to(data[ACTION].device)
    index = data[FRAME_INDEX][draw]
    batch = {key: data[key][draw] for key in (OBS_STATE, ACTION, ACTION_IS_PAD)}
    for key, frames in data.items():
        if key.startswith(FRAMES):
            batch[key.removeprefix(FRAMES)] = frames[index].float()
    return batch


def as_history(value: torch.Tensor, steps: int, frame_ndim: int) -> torch.Tensor:
    """(B, ...) or (B, T, ...) to (B, steps, ...). A short history repeats its oldest frame."""
    if value.ndim == frame_ndim + 1:
        value = value.unsqueeze(1)
    have = value.shape[1]
    if have >= steps:
        return value[:, have - steps :]
    pad = value[:, :1].expand(-1, steps - have, *value.shape[2:])
    return torch.cat([pad, value], dim=1)


class History:
    """The newest ``steps`` live observations of one episode."""

    def __init__(self, steps: int) -> None:
        self.frames: deque[dict[str, torch.Tensor]] = deque(maxlen=int(steps))

    def clear(self) -> None:
        self.frames.clear()

    def push(self, frame: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.frames.append(frame)
        return {key: torch.stack([item[key] for item in self.frames], dim=1) for key in frame}


class Normalizer(nn.Module):
    """Mean/std and min/max per key, kept as buffers and in ``stats.json``.

    Images are normalized per channel, vectors per dimension. A constant
    dimension gets std 1 and range 2, so it maps to 0 or -1 instead of dividing by 0.
    """

    def __init__(self, dims: dict[str, int], stats: dict | None = None) -> None:
        super().__init__()
        self.dims = dict(dims)
        for key, dim in self.dims.items():
            for kind, fill in (("mean", 0.0), ("std", 1.0), ("min", -1.0), ("max", 1.0)):
                values = torch.full((dim,), fill)
                if stats is not None and f"{key}:{kind}" in stats:
                    values = torch.as_tensor(stats[f"{key}:{kind}"], dtype=torch.float32)
                self.register_buffer(self._name(key, kind), values.float())

    @staticmethod
    def _name(key: str, kind: str) -> str:
        return f"{key.replace('.', '__')}__{kind}"

    def get(self, key: str, kind: str) -> torch.Tensor:
        return getattr(self, self._name(key, kind))

    def fit(self, key: str, values: torch.Tensor, channel_dim: int) -> None:
        """Statistics of ``values`` along every axis except ``channel_dim``, computed in float64."""
        moved = values.movedim(channel_dim, 0).reshape(values.shape[channel_dim], -1)
        mean = torch.zeros(moved.shape[0], dtype=torch.float64, device=values.device)
        square = torch.zeros_like(mean)
        low = torch.full_like(mean, float("inf"))
        high = torch.full_like(mean, float("-inf"))
        count = moved.shape[1]
        step = 1 << 22
        for start in range(0, count, step):
            part = moved[:, start : start + step].double()
            mean += part.sum(dim=1)
            square += (part * part).sum(dim=1)
            low = torch.minimum(low, part.min(dim=1).values)
            high = torch.maximum(high, part.max(dim=1).values)
        mean /= count
        std = (square / count - mean * mean).clamp_min(0.0).sqrt()
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        span = high - low
        high = torch.where(span < 1e-6, low + 2.0, high)
        for kind, value in (("mean", mean), ("std", std), ("min", low), ("max", high)):
            self.get(key, kind).copy_(value.float())

    def _shape(self, key: str, value: torch.Tensor, channel_dim: int, kind: str) -> torch.Tensor:
        stat = self.get(key, kind).to(value)
        shape = [1] * value.ndim
        shape[channel_dim] = -1
        return stat.view(shape)

    def standardize(self, key: str, value: torch.Tensor, channel_dim: int = -1) -> torch.Tensor:
        return (value - self._shape(key, value, channel_dim, "mean")) / self._shape(key, value, channel_dim, "std")

    def unstandardize(self, key: str, value: torch.Tensor) -> torch.Tensor:
        return value * self.get(key, "std").to(value) + self.get(key, "mean").to(value)

    def to_unit_range(self, key: str, value: torch.Tensor) -> torch.Tensor:
        low, high = self.get(key, "min").to(value), self.get(key, "max").to(value)
        return (value - low) / (high - low) * 2.0 - 1.0

    def from_unit_range(self, key: str, value: torch.Tensor) -> torch.Tensor:
        low, high = self.get(key, "min").to(value), self.get(key, "max").to(value)
        return (value + 1.0) * 0.5 * (high - low) + low

    def stats(self) -> dict[str, list[float]]:
        return {
            f"{key}:{kind}": self.get(key, kind).tolist() for key in self.dims for kind in ("mean", "std", "min", "max")
        }
