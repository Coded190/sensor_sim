"""Analytic expert action chunk for the place_t approach."""

from __future__ import annotations

import torch


def expert_chunk(goal: list[float], base: list[float], yaw: float) -> "torch.Tensor":
    """Eight deltas that cover the last 4 cm to the mark, then open the gripper.

    The summed translation is the 4 cm approach. The last gripper value is 1,
    which this slice treats as open.
    """
    import numpy as np

    approach = np.zeros(3, dtype=np.float64)
    approach[0] = goal[0] - base[0]
    approach[1] = goal[1] - base[1]
    length = float(np.linalg.norm(approach[:2]))
    if length > 1e-8:
        approach[:2] *= 0.04 / length
    chunk = np.zeros((8, 5), dtype=np.float32)
    chunk[:, :3] = (approach / 8.0).astype(np.float32)
    chunk[:, 3] = np.float32(yaw / 8.0)
    chunk[:, 4] = 1.0
    return torch.from_numpy(chunk)
