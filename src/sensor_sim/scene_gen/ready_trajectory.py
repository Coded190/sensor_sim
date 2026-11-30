"""Quintic joint timing for the SO-ARM101 ready trajectory.

The acceleration bound is an evaluation choice. It is not a measured
hardware limit. Durations use the most restrictive velocity limit supplied
by the caller and are rounded up to an integer number of physics steps.
"""

from __future__ import annotations

import numpy as np

EVALUATION_ACCELERATION_RAD_S2 = 2.0
TIMESTEP_S = 1.0 / 120.0
WAYPOINT_DELTAS = (
    (0.08, 0.08, -0.08, 0.08, 0.10, 0.0),
    (-0.08, 0.08, -0.08, 0.08, -0.10, 0.0),
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
)
SCALE_FACTORS = (1.0, 0.75, 0.5, 0.25)


def quintic(u: float) -> float:
    value = float(u)
    return 10.0 * value**3 - 15.0 * value**4 + 6.0 * value**5


def quintic_velocity_scale(u: float) -> float:
    """``ds/du``. Zero at both ends of the unit interval."""
    value = float(u)
    return 30.0 * value**2 - 60.0 * value**3 + 30.0 * value**4


def segment_duration_s(delta_rad, velocity_limit_rad_s, acceleration_rad_s2: float = EVALUATION_ACCELERATION_RAD_S2, timestep_s: float = TIMESTEP_S) -> dict:
    delta = np.asarray(delta_rad, dtype=np.float64)
    velocity = np.asarray(velocity_limit_rad_s, dtype=np.float64)
    if np.any(velocity <= 0.0) or acceleration_rad_s2 <= 0.0:
        raise ValueError("reason=limit_unavailable")
    per_joint = np.maximum(1.875 * np.abs(delta) / velocity, np.sqrt(5.7735 * np.abs(delta) / acceleration_rad_s2))
    continuous = float(np.max(per_joint)) if delta.size else 0.0
    steps = int(np.ceil(continuous / timestep_s - 1e-12))
    steps = max(steps, 1 if continuous > 0.0 else 0)
    return {
        "continuous_s": continuous,
        "steps": steps,
        "duration_s": steps * timestep_s,
        "acceleration_rad_s2": acceleration_rad_s2,
        "acceleration_bound_is_evaluation_choice": True,
        "per_joint_s": per_joint.tolist(),
    }


def effective_velocity_limits(sources: dict[str, list[float | None]]) -> list[float]:
    """Most restrictive positive finite limit from every recorded source.

    A missing source is recorded by the caller. A source that is present but
    has no positive finite value for a joint blocks that joint.
    """
    if not sources:
        raise ValueError("reason=limit_unavailable")
    width = None
    for values in sources.values():
        width = len(values) if width is None else width
        if len(values) != width:
            raise ValueError("reason=limit_width")
    limits = []
    for index in range(width or 0):
        candidates = []
        for values in sources.values():
            value = values[index]
            if value is None:
                continue
            number = float(value)
            if np.isfinite(number) and number > 0.0:
                candidates.append(number)
        if not candidates:
            raise ValueError(f"reason=limit_unavailable joint_index={index}")
        limits.append(min(candidates))
    return limits


def scaled_waypoints(ready: list[float], scale: float) -> list[list[float]]:
    start = [float(value) for value in ready]
    rows = [start]
    for delta in WAYPOINT_DELTAS:
        rows.append([value + scale * offset for value, offset in zip(start, delta, strict=True)])
    return rows


def sample_quintic(start: list[float], end: list[float], steps: int) -> list[list[float]]:
    if steps < 0:
        raise ValueError("reason=steps")
    if steps == 0:
        return [[float(value) for value in start]]
    rows = []
    origin = np.asarray(start, dtype=np.float64)
    delta = np.asarray(end, dtype=np.float64) - origin
    for index in range(steps + 1):
        rows.append((origin + delta * quintic(index / steps)).tolist())
    return rows
