"""Hyperparameters of the diffusion policy."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiffusionConfig:
    condition: str = "all"  # which sensors the policy reads; see sensors.measurements.SENSOR_CONDITIONS
    chunk: int = 8  # actions predicted per sample
    action_dim: int = 5
    state_dim: int = 8
    dropout: float = 0.0
    denoise_steps: int = 8  # noise levels t = 1, (K-1)/K, ..., 1/K; one noise-net call each
    sample_seed: int = 0  # seed of the starting noise; fixed so a checkpoint predicts reproducibly
