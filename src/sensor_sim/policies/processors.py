"""Per-dimension action normalization. The statistics are saved with each checkpoint."""

from __future__ import annotations

import torch


def action_stats(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension mean and std of one expert chunk. A constant dimension uses std 1."""
    values = target.detach().float().reshape(-1, target.shape[-1])
    mean = values.mean(dim=0)
    std = values.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean, std


def scale_action(action: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (action - mean) / std


def unscale_action(action: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return action * std + mean
