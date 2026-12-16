"""Base class for policies that read the wrist sensors through the shared stems."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import torch

from sensor_sim.policies.base import ACTION, OBS_IMU, OBS_STATE, Policy
from sensor_sim.policies.encoders.data import (
    ACTION_IS_PAD,
    FRAMES,
    IMU_DIM,
    POLICY_CHANNELS,
    STATE_DIM,
    History,
    Normalizer,
    as_history,
    episode_samples,
    frame_dataset,
    frame_keys,
    gather,
    image_names,
    stored_name,
)
from sensor_sim.policies.encoders.pretrained import load_imagenet, trunk_parameters


class SensorPolicy(Policy):
    """Condition handling, normalization, observation history and the training dataset.

    Subclasses set ``n_obs_steps`` and ``state_mode`` (``standard`` or ``unit``
    range) and implement ``forward`` and ``predict_action_chunk`` on the
    normalized inputs from ``inputs``.
    """

    n_obs_steps: int = 1
    state_mode: str = "standard"
    action_mode: str = "standard"

    def __init__(self, config, stats: dict | None = None) -> None:
        super().__init__()
        from sensor_sim.sensors.measurements import condition_spec

        self.config = config
        self.sensors, self.use_imu = condition_spec(config.condition)
        self.image_names = image_names(self.sensors)
        self.frame_keys = frame_keys(self.sensors, self.use_imu)
        dims = {OBS_STATE: STATE_DIM, ACTION: int(config.action_dim)}
        for key in self.frame_keys:
            name = stored_name(key)
            dims[key] = IMU_DIM if key == OBS_IMU else POLICY_CHANNELS["stereo" if name == "stereo_right" else name]
        self.normalizer = Normalizer(dims, stats)
        self.history = History(self.n_obs_steps)

    # Shapes and data -------------------------------------------------------

    def training_horizon(self) -> int:
        """Actions in one training sample."""
        return int(self.config.chunk)

    def drop_last_frames(self) -> int:
        """Frames at the end of each episode that are not used as the current step."""
        return 0

    def training_chunk_size(self) -> int:
        return self.training_horizon()

    def training_samples(self, rows: list[dict], *, offset: int = 0) -> list[dict]:
        samples = episode_samples(
            rows, horizon=self.training_horizon(), n_obs_steps=self.n_obs_steps, drop_last=self.drop_last_frames()
        )
        for sample in samples:
            sample["frames"] = [offset + index for index in sample["frames"]]
        return samples

    def episode_dataset(self, observations: np.lib.npyio.NpzFile, samples: list[dict], *, version: str):
        return frame_dataset(observations, samples, version=version, keys=self.frame_keys)

    def gather(self, data: dict[str, torch.Tensor], draw: torch.Tensor) -> dict[str, torch.Tensor]:
        return gather(data, draw)

    def prepare_training(self, data: dict[str, torch.Tensor]) -> None:
        if self.config.pretrained_stems:
            load_imagenet(self)
        for key in self.frame_keys:
            frames = data[FRAMES + key]
            self.normalizer.fit(key, frames, channel_dim=-1 if key == OBS_IMU else 1)
        self.normalizer.fit(OBS_STATE, data[OBS_STATE], channel_dim=-1)
        actions = data[ACTION]
        if self.name == "act" and ACTION_IS_PAD in data:
            actions = actions[~data[ACTION_IS_PAD].bool()]
            if not actions.numel():
                raise ValueError("No valid ACT targets")
        self.normalizer.fit(ACTION, actions, channel_dim=-1)

    def stats(self) -> dict[str, list[float]]:
        return self.normalizer.stats()

    def training_metadata(self) -> dict:
        return {
            "sensors": list(self.sensors),
            "use_imu": self.use_imu,
            "n_obs_steps": self.n_obs_steps,
            "pretrained_stems": bool(self.config.pretrained_stems),
            "modality_dropout": float(getattr(self.config, "modality_dropout", 0.0)),
        }

    def set_missing(self, sensors: tuple[str, ...]) -> None:
        """Mask these sensors the way ``modality_dropout`` does in training."""
        read = {*self.image_names, *(("imu",) if self.use_imu else ())}
        absent = set(sensors) - read
        if absent:
            raise ValueError(
                f"reason=sensor_not_read sensors={','.join(sorted(absent))} reads={','.join(sorted(read))}"
            )
        cast(Any, self).model.missing = frozenset(sensors)

    def reset(self, seed: int | None = None) -> None:
        del seed
        self.history.clear()

    def make_optimizer(self, lr: float) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            self.parameter_groups(lr), lr=float(lr), weight_decay=float(getattr(self.config, "weight_decay", 0.0))
        )

    def parameter_groups(self, lr: float) -> list[dict]:
        """Pretrained trunks learn at ``stem_lr_scale`` times the rate of the rest."""
        if not self.config.pretrained_stems:
            return [{"params": list(self.parameters())}]
        trunks = trunk_parameters(self)
        known = {id(parameter) for parameter in trunks}
        rest = [parameter for parameter in self.parameters() if id(parameter) not in known]
        return [{"params": rest}, {"params": trunks, "lr": float(lr) * float(self.config.stem_lr_scale)}]

    # Live observations -----------------------------------------------------

    def observation_batch(self, packet: dict, measurements: dict, *, allow_dark: bool = False):
        """The newest ``n_obs_steps`` observations, each key (1, T, ...). Call once per control step."""
        from sensor_sim.sensors.measurements import require_policy_rgb

        policy = measurements["policy"]
        require_policy_rgb(policy["images"]["rgb"], allow_dark=allow_dark)
        frame = {OBS_STATE: torch.as_tensor(np.asarray(packet["state"]), dtype=torch.float32).view(1, STATE_DIM)}
        for key in self.frame_keys:
            name = stored_name(key)
            if key == OBS_IMU:
                value = policy["imu"]
            elif name == "stereo_right":
                value = policy["stereo_right"]
            else:
                value = policy["images"][name]
            frame[key] = torch.as_tensor(np.asarray(value), dtype=torch.float32).unsqueeze(0)
        return self.history.push(frame)

    # Normalized inputs -----------------------------------------------------

    def inputs(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Normalized (B, T, ...) tensors keyed by modality name, plus ``state`` and ``imu``."""
        steps = self.n_obs_steps
        state = as_history(batch[OBS_STATE], steps, frame_ndim=1)
        if self.state_mode == "unit":
            out = {"state": self.normalizer.to_unit_range(OBS_STATE, state)}
        else:
            out = {"state": self.normalizer.standardize(OBS_STATE, state)}
        for key in self.frame_keys:
            if key == OBS_IMU:
                imu = as_history(batch[OBS_IMU], steps, frame_ndim=1)
                out["imu"] = self.normalizer.standardize(OBS_IMU, imu)
                continue
            image = as_history(batch[key], steps, frame_ndim=3)
            out[stored_name(key)] = self.normalizer.standardize(key, image, channel_dim=2)
        return out

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        if self.action_mode == "unit":
            return self.normalizer.to_unit_range(ACTION, action)
        return self.normalizer.standardize(ACTION, action)

    def unnormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        if self.action_mode == "unit":
            return self.normalizer.from_unit_range(ACTION, action)
        return self.normalizer.unstandardize(ACTION, action)
