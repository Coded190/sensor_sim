"""Settings of the SmolVLA client. The model itself is configured by its LeRobot checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

TASK_TEXT = "Push the T-shaped block onto its goal pose, then release it."


@dataclass(frozen=True)
class SmolVLAConfig:
    # SmolVLA reads the wrist RGB and the robot state only; it has no input for
    # polarization, iToF, events or IMU.
    condition: str = "s0_rgb"
    chunk: int = 8  # actions executed per call; SmolVLA predicts its own chunk_size (50)
    action_dim: int = 5
    state_dim: int = 8
    checkpoint: str = "lerobot/smolvla_base"  # LeRobot pretrained_model directory or hub id
    task: str = TASK_TEXT
