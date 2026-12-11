"""Turn sensor measurements and stored episodes into ACT batches.

Live control: ``observation_batch`` converts one measured snapshot.
Training: ``episode_dataset`` loads a collected episode as tensors.
Both use the batch keys from ``sensor_sim.policies.base``.
"""

from __future__ import annotations

import numpy as np
import torch

from sensor_sim.policies.base import ACTION, OBS_EVENTS, OBS_IMAGE, OBS_IMU, OBS_STATE
from sensor_sim.sensors.measurements import require_policy_rgb


def observation_batch(
    packet: dict,
    measurements: dict,
    *,
    sensors: tuple[str, ...],
    use_second: bool,
    use_imu: bool,
    allow_dark: bool = False,
) -> dict[str, torch.Tensor]:
    """A batch of one from the wrist measurements of one snapshot."""
    images = measurements["policy"]["images"]
    require_policy_rgb(images["rgb"], allow_dark=allow_dark)
    batch = {
        f"{OBS_IMAGE}.rgb": torch.tensor(images["rgb"], dtype=torch.float32).unsqueeze(0),
        OBS_STATE: torch.tensor(packet["state"], dtype=torch.float32).view(1, 8),
    }
    for name in sensors:
        if name != "events":
            batch[f"{OBS_IMAGE}.{name}"] = torch.tensor(images[name], dtype=torch.float32).unsqueeze(0)
    if use_second:
        batch[f"{OBS_IMAGE}.stereo_right"] = torch.tensor(
            measurements["policy"]["stereo_right"], dtype=torch.float32
        ).unsqueeze(0)
    if "events" in sensors:
        batch[OBS_EVENTS] = torch.tensor(measurements["policy"]["event_packet"], dtype=torch.float32).unsqueeze(0)
    if use_imu:
        batch[OBS_IMU] = torch.tensor(measurements["policy"]["imu"], dtype=torch.float32).view(1, 6)
    return batch


def episode_dataset(
    observations,
    samples: list[dict],
    *,
    version: str,
    sensors: tuple[str, ...],
    use_second: bool,
    use_imu: bool,
) -> dict[str, torch.Tensor]:
    """Tensors for every chunk start of a collected episode.

    ``observations`` is the episode's ``observations.npz``; ``samples`` comes
    from ``envs.closed_loop.chunks_from_episode`` (state and the next chunk of
    expert actions). ``version`` picks the physical or fast sensor stack.
    """
    indices = [sample.get("index", index) for index, sample in enumerate(samples)]
    rgb = torch.tensor(observations[f"{version}_rgb"][indices], dtype=torch.float32)
    require_policy_rgb(rgb.numpy())
    data = {f"{OBS_IMAGE}.rgb": rgb}
    for name in sensors:
        if name != "events":
            data[f"{OBS_IMAGE}.{name}"] = torch.tensor(observations[f"{version}_{name}"][indices], dtype=torch.float32)
    if use_second:
        data[f"{OBS_IMAGE}.stereo_right"] = torch.tensor(
            observations[f"{version}_stereo_right"][indices], dtype=torch.float32
        )
    if "events" in sensors:
        data[OBS_EVENTS] = torch.tensor(observations[f"{version}_events_packet"][indices], dtype=torch.float32)
    if use_imu:
        data[OBS_IMU] = torch.tensor(observations[f"{version}_imu"][indices], dtype=torch.float32)
    data[OBS_STATE] = torch.tensor(np.stack([sample["state"] for sample in samples]), dtype=torch.float32)
    data[ACTION] = torch.tensor(np.stack([sample["action"] for sample in samples]), dtype=torch.float32)
    return data
