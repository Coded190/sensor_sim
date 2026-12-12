"""Settings of the SmolVLA client. The model itself is configured by its LeRobot checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

# Success needs no release since the coverage criterion (2026-12-11).
TASK_TEXT = "Push the T-shaped block onto its goal outline."


@dataclass(frozen=True)
class SmolVLAConfig:
    # Each image sensor of the condition is an extra camera and the IMU extends
    # the state (see policies/smolvla/cameras.py).
    condition: str = "s0_rgb"
    chunk: int = 8  # actions executed per call; SmolVLA predicts its own chunk_size (50)
    action_dim: int = 5
    state_dim: int = 8
    checkpoint: str = "lerobot/smolvla_base"  # LeRobot pretrained_model directory or hub id
    task: str = TASK_TEXT
