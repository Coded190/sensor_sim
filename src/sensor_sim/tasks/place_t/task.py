"""Success predicate for the place_t task."""

from __future__ import annotations

import numpy as np

POSITION_TOLERANCE_M = 0.005


YAW_TOLERANCE_RAD = np.deg2rad(15.0)


def place_t_episode_success(last: dict) -> bool:
    """Last of 100 control steps. The T is released, so the gripper must be open.

    Position error is ``||position - goal||`` in meters. Yaw error is the
    absolute wrapped angle. Attachment is not required.
    """
    position_error = float(
        np.linalg.norm(np.asarray(last["position"], dtype=np.float64) - np.asarray(last["goal"], dtype=np.float64))
    )
    yaw_error = abs(float((float(last["yaw"]) - float(last["goal_yaw"]) + np.pi) % (2.0 * np.pi) - np.pi))
    return position_error <= POSITION_TOLERANCE_M and yaw_error <= YAW_TOLERANCE_RAD and bool(last["gripper_open"])
