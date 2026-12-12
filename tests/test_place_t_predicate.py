"""place_t success is goal-outline coverage >= 0.80 at the last step, in the support plane."""

import numpy as np
import pytest

from sensor_sim.tasks.place_t.geometry import TEE_RECTS, footprint_area_m2, footprint_overlap, stem_axis_world
from sensor_sim.tasks.place_t.task import place_t_episode_success, place_t_metrics


def _pose(position, yaw, goal=None, goal_yaw=0.0, gripper_open=False):
    return {
        "position": np.asarray(position, dtype=np.float64),
        "yaw": yaw,
        "goal": np.zeros(3) if goal is None else np.asarray(goal, dtype=np.float64),
        "goal_yaw": goal_yaw,
        "gripper_open": gripper_open,
    }


def test_footprint_area_is_1140_mm2():
    assert footprint_area_m2() * 1e6 == pytest.approx(1140.0, abs=2.0)


def test_coverage_is_one_at_the_goal_and_ignores_z():
    overlap = footprint_overlap([0.3, -0.2, 0.05], 1.0, [0.3, -0.2, 0.0], 1.0)
    assert overlap["coverage"] == pytest.approx(1.0)
    assert overlap["iou"] == pytest.approx(1.0)


def test_one_and_a_half_millimetre_shift_covers_about_93_percent():
    overlap = footprint_overlap([0.0015, 0.0, 0.0], 0.0, [0.0, 0.0, 0.0], 0.0)
    assert overlap["coverage"] == pytest.approx(0.935, abs=0.01)


def test_success_needs_no_open_gripper():
    assert place_t_episode_success(_pose([0.0, 0.0, 0.0], 0.0, gripper_open=False))


def test_four_millimetres_passes_and_six_fails():
    assert place_t_episode_success(_pose([0.0035, 0.0, 0.0], 0.0))
    assert not place_t_episode_success(_pose([0.006, 0.0, 0.0], 0.0))


def test_eleven_degrees_passes_and_fourteen_fails():
    assert place_t_episode_success(_pose([0.0, 0.0, 0.0], np.deg2rad(11.0)))
    assert not place_t_episode_success(_pose([0.0, 0.0, 0.0], np.deg2rad(14.0)))


def test_metrics_report_planar_error_and_yaw():
    metrics = place_t_metrics(_pose([0.003, 0.004, 0.02], np.deg2rad(-7.0)))
    assert metrics["position_error_m"] == pytest.approx(0.005)
    assert metrics["yaw_error_deg"] == pytest.approx(7.0)


def test_stem_points_along_local_minus_y():
    np.testing.assert_allclose(stem_axis_world(0.0, TEE_RECTS), [0.0, -1.0], atol=1e-12)
