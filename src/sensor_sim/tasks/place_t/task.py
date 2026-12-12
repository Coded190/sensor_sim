"""Success predicate for the place_t (push-T) task.

Success is footprint coverage at the last control step: the share of the goal
outline that the T covers, in the support plane. Coverage at least 0.80 passes.
On the 50 x 52 mm T (1140 mm^2) that allows about 4.5 mm of position error
(4.4-4.8 mm by direction) or about 12 degrees of yaw about the T origin, each
on its own (tests/test_place_t_predicate.py). There is no gripper
condition. Push-T benchmarks score coverage the same way.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.tasks.place_t.geometry import footprint_overlap, wrapped_angle

COVERAGE_THRESHOLD = 0.80


def place_t_metrics(last: dict) -> dict[str, float]:
    """Coverage, IoU, planar position error (m) and absolute yaw error (deg) of a predicate pose."""
    position = np.asarray(last["position"], dtype=np.float64)
    goal = np.asarray(last["goal"], dtype=np.float64)
    overlap = footprint_overlap(position, float(last["yaw"]), goal, float(last["goal_yaw"]), last.get("rects"))
    return {
        **overlap,
        "position_error_m": float(np.linalg.norm(position[:2] - goal[:2])),
        "yaw_error_deg": abs(float(np.degrees(wrapped_angle(float(last["yaw"]) - float(last["goal_yaw"]))))),
    }


def place_t_episode_success(last: dict) -> bool:
    """Coverage of the goal outline at the last control step is at least ``COVERAGE_THRESHOLD``."""
    return place_t_metrics(last)["coverage"] >= COVERAGE_THRESHOLD
