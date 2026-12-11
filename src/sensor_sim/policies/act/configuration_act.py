"""Hyperparameters of the ACT policy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ACTConfig:
    condition: str = "all"  # which sensors the policy reads; see sensors.measurements.SENSOR_CONDITIONS
    chunk: int = 8  # actions predicted per forward pass
    action_dim: int = 5
    state_dim: int = 8
    dropout: float = 0.0
