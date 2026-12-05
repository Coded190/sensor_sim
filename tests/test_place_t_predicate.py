"""The place_t predicate is the last control step, with the gripper open."""

import numpy as np

from sensor_sim.policy.tasks import success


def _pose(position, yaw, gripper_open, goal=None, goal_yaw=0.0):
    return {
        "position": np.asarray(position, dtype=np.float64),
        "yaw": yaw,
        "goal": np.zeros(3) if goal is None else np.asarray(goal, dtype=np.float64),
        "goal_yaw": goal_yaw,
        "gripper_open": gripper_open,
    }


def test_open_gripper_inside_5mm_and_15deg_passes():
    start = _pose([0.04, 0.0, 0.0], 0.2, False)
    last = _pose([0.004, 0.0, 0.0], np.deg2rad(10.0), True)
    assert success("place_t", "t", 0.0, [start, last])


def test_six_millimetres_fails():
    start = _pose([0.04, 0.0, 0.0], 0.0, False)
    last = _pose([0.006, 0.0, 0.0], 0.0, True)
    assert not success("place_t", "t", 0.0, [start, last])


def test_closed_gripper_fails():
    start = _pose([0.04, 0.0, 0.0], 0.0, False)
    last = _pose([0.0, 0.0, 0.0], 0.0, False)
    assert not success("place_t", "t", 0.0, [start, last])


def test_sixteen_degrees_fails():
    start = _pose([0.04, 0.0, 0.0], 0.0, False)
    last = _pose([0.0, 0.0, 0.0], np.deg2rad(16.0), True)
    assert not success("place_t", "t", 0.0, [start, last])
