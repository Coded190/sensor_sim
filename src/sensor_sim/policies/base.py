"""Policy interface, modelled on LeRobot's ``PreTrainedPolicy``.

A policy is a ``torch.nn.Module`` with:

- ``forward(batch) -> (loss, info)`` for training on a batch of demonstrations;
- ``predict_action_chunk(batch) -> (B, chunk, action_dim)`` actions in robot units;
- ``select_action(batch) -> (B, action_dim)``, the first action of the chunk;
- ``reset()`` between episodes, for policies that keep state;
- ``save_pretrained(dir)`` / ``from_pretrained(dir)``: ``config.json`` + ``model.pt``
  (state dict, loaded with ``weights_only=True``) + ``stats.json`` (normalization).

Batches are flat dicts with LeRobot-style keys (see ``BATCH_KEYS``). Policies
own their normalization: they receive raw actions and return raw actions.

To add a policy, create ``sensor_sim/policies/<name>/`` with
``configuration_<name>.py`` (a dataclass), ``modeling_<name>.py`` (the policy)
and ``processor_<name>.py`` (sensor measurements -> batch), then register it:

    from sensor_sim.policies.base import POLICIES, PolicyEntry

    POLICIES.register("my_policy")(PolicyEntry(config=MyConfig, policy=MyPolicy))
"""

from __future__ import annotations

import dataclasses
import json
from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from sensor_sim.utils.registry import Registry

OBS_STATE = "observation.state"
OBS_IMAGE = "observation.images"  # prefix: observation.images.<camera or sensor>
OBS_IMU = "observation.imu"
OBS_EVENTS = "observation.event_packet"
ACTION = "action"
BATCH_KEYS = (OBS_STATE, OBS_IMAGE, OBS_IMU, OBS_EVENTS, ACTION)

CONFIG_FILE = "config.json"
WEIGHTS_FILE = "model.pt"
STATS_FILE = "stats.json"


class Policy(nn.Module):
    name: str = ""
    config: Any
    # False for policies whose network runs in another process (e.g. SmolVLA in LeRobot);
    # they are trained by their own script, not ``sensor-sim train``.
    in_process: bool = True

    def training_chunk_size(self) -> int:
        return 8

    n_obs_steps: int = 1
    """Control steps of observations that one plan reads. A sync eval measures the images only on those."""

    def observation_batch(
        self, packet: dict, measurements: dict, *, allow_dark: bool = False
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError(f"{self.name} needs a live observation processor")

    def episode_dataset(
        self, observations: np.lib.npyio.NpzFile, samples: list[dict], *, version: str
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError(f"{self.name} needs a training data processor")

    def training_samples(self, rows: list[dict], *, offset: int = 0) -> list[dict]:
        """Training samples of one episode whose first frame is row ``offset`` of the dataset."""
        from sensor_sim.envs.closed_loop import chunks_from_episode

        chunks = chunks_from_episode(rows, chunk=self.training_chunk_size())
        return [dict(sample, index=offset + index) for index, sample in enumerate(chunks)]

    def gather(self, data: dict[str, torch.Tensor], draw: torch.Tensor) -> dict[str, torch.Tensor]:
        """The training batch for sample indices ``draw``."""
        return {key: value[draw] for key, value in data.items()}

    def make_optimizer(self, lr: float) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.get_optim_params(), lr=float(lr))

    def lr_factor(self, step: int, total: int) -> float:
        """Learning-rate multiplier at ``step`` of ``total``. Constant by default."""
        del step, total
        return 1.0

    def prepare_training(self, data: dict[str, torch.Tensor]) -> None:
        """Fit any normalization statistics from the training set."""

    def get_optim_params(self):
        return self.parameters()

    def training_metadata(self) -> dict:
        return {}

    def reset(self, seed: int | None = None) -> None:
        """Clear per-episode state. A policy that samples restarts its noise from ``seed``,
        so an episode's result does not depend on the episodes before it."""

    def set_missing(self, sensors: tuple[str, ...]) -> None:
        """Run without these sensors. Policies that cannot mask an input refuse."""
        if sensors:
            raise NotImplementedError(f"reason=cannot_drop_sensors policy={self.name}")

    @abstractmethod
    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """Training loss on a batch and a dict of loggable floats."""

    @abstractmethod
    def predict_action_chunk(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Actions in robot units, shape ``(B, chunk, action_dim)``."""

    def to_model_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Move a batch to the device of the policy's weights. A no-op on CPU."""
        try:
            device = next(self.parameters()).device
        except StopIteration:
            return batch
        return {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }

    def select_action(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.predict_action_chunk(batch)[:, 0]

    @abstractmethod
    def stats(self) -> dict[str, list[float]]:
        """Normalization statistics to save with the weights."""

    def save_pretrained(self, directory: Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        config = {"type": self.name, **dataclasses.asdict(self.config)}
        (directory / CONFIG_FILE).write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        (directory / STATS_FILE).write_text(json.dumps(self.stats(), indent=2) + "\n", encoding="utf-8")
        torch.save(self.state_dict(), directory / WEIGHTS_FILE)
        return directory


@dataclass(frozen=True)
class PolicyEntry:
    config: type  # dataclass with the policy's hyperparameters
    policy: type[Policy]
    action_steps: int = 8
    forwards_per_chunk: int = 1


POLICIES: Registry[PolicyEntry] = Registry(
    "policy", builtins=("sensor_sim.policies.act", "sensor_sim.policies.diffusion", "sensor_sim.policies.smolvla")
)
