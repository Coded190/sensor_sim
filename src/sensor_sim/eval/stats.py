"""Latency and bootstrap summaries used by the evaluation report."""

from __future__ import annotations

import numpy as np

from sensor_sim.envs.timing import CHUNK_BUDGET_S, STEP_BUDGET_S
from sensor_sim.errors import ClosedLoopError


def latency_summary(sensor_seconds: list[float]) -> dict:
    """Median arrival on frames 2 through the end. The policy forward is not included.

    Real-time means that median is at most one control step, ``1/20`` s.
    """
    summary = percentile_summary(sensor_seconds)
    summary["step_budget_s"] = STEP_BUDGET_S
    summary["chunk_budget_s"] = CHUNK_BUDGET_S
    summary["realtime_20hz"] = int(summary["median_s"] is not None and summary["median_s"] <= STEP_BUDGET_S)
    summary["policy_in_clock"] = 0
    summary["clock"] = "sensor_only_frames_2_end"
    return summary


def bootstrap_interval(
    paired: np.ndarray, *, seed: int, n_boot: int = 1000, alpha: float = 0.05
) -> tuple[float, float]:
    """95% percentile interval of the mean of paired episode differences."""
    values = np.asarray(paired, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ClosedLoopError("reason=bootstrap_empty")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for index in range(n_boot):
        draw = rng.choice(values, size=values.size, replace=True)
        means[index] = float(np.mean(draw))
    low = float(np.percentile(means, 100.0 * alpha / 2.0))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return low, high


def percentile_summary(samples: list[float]) -> dict:
    """Median, 95th, and 99th percentile. Frame 1 is dropped when more than one sample exists."""
    values = [float(value) for value in samples]
    if len(values) > 1:
        values = values[1:]
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    return {
        "median_s": median,
        "p95_s": float(np.percentile(array, 95)),
        "p99_s": float(np.percentile(array, 99)),
        "fps": 1.0 / median if median > 0.0 else None,
        "frames": "2-end" if len(samples) > 1 else "all",
    }


def wilson_interval(successes: int, count: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson score interval of a success rate. Unlike the normal interval it stays useful at 0 of n and n of n."""
    if count <= 0:
        return 0.0, 1.0
    rate = successes / count
    scale = 1.0 + z * z / count
    centre = (rate + z * z / (2 * count)) / scale
    half = z * float(np.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count))) / scale
    return max(0.0, centre - half), min(1.0, centre + half)
