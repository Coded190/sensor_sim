"""Sensor comparison questions: paired differences, gain order and the goal gate."""

from __future__ import annotations

import pytest

from sensor_sim.policy.sensor_questions import (
    diminishing_at,
    goal_is_measured,
    increments,
    order_by_gain,
    paired_difference,
    rq_blocked,
    scene_sensor_table,
)


def test_scene_scores_leave_a_missing_room_out_and_block_rq():

    rows = []
    for seed, base, stokes, stereo in ((0, 0.2, 0.5, 0.3), (1, 0.4, 0.4, 0.6)):
        rows.append({"scene": "ultramodern", "condition": "s0_rgb", "seed": seed, "steps": 12500, "success_rate": base})
        rows.append(
            {"scene": "ultramodern", "condition": "stokes", "seed": seed, "steps": 12500, "success_rate": stokes}
        )
        rows.append(
            {"scene": "ultramodern", "condition": "stereo", "seed": seed, "steps": 12500, "success_rate": stereo}
        )
    rows.append({"scene": "ultramodern", "condition": "imu", "seed": 0, "steps": 100, "success_rate": 1.0})
    table = scene_sensor_table(rows)
    assert "kitchen1" not in table["scenes"]
    assert table["scenes"]["ultramodern"]["stokes"]["mean"] == pytest.approx((0.3 + 0.0) / 2)
    assert table["scenes"]["ultramodern"]["stereo"]["mean"] == pytest.approx((0.1 + 0.2) / 2)
    assert "imu" not in table["scenes"]["ultramodern"]
    assert table["headline_stokes_minus_s0"] == table["scenes"]["ultramodern"]["stokes"]["mean"]
    assert rq_blocked({"status": "unset"}) is True
    assert rq_blocked({"status": "measured_pending_review", "goal_position_m": [0.1, 0.2, 0.7]}) is False


def test_rq_scores_and_the_goal_gate():
    pair = paired_difference([0.4, 0.5, 0.6], [0.2, 0.5, 0.4])
    assert pair["mean"] == pytest.approx((0.2 + 0.0 + 0.2) / 3)
    order = order_by_gain({"events": 0.1, "stereo": 0.4, "imu": 0.4, "polarization": -0.1, "itof": 0.2})
    assert order[0] == "stereo"
    steps = increments([0.2, 0.5, 0.7, 0.75])
    assert steps[0] is None
    assert diminishing_at(steps) == 2
    assert goal_is_measured({"status": "unset"}) is False
    assert goal_is_measured({"status": "measured_pending_review", "goal_position_m": [0.1, 0.2, 0.7]}) is True
