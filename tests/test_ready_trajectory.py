"""Quintic timing for the ready trajectory."""

import numpy as np
import pytest

from sensor_sim.scene_gen.ready_trajectory import (
    EVALUATION_ACCELERATION_RAD_S2,
    effective_velocity_limits,
    quintic,
    quintic_velocity_scale,
    sample_quintic,
    scaled_waypoints,
    segment_duration_s,
)


def test_quintic_is_zero_at_the_start_and_one_at_the_end():
    assert quintic(0.0) == 0.0
    assert quintic(1.0) == pytest.approx(1.0)
    assert quintic_velocity_scale(0.0) == 0.0
    assert quintic_velocity_scale(1.0) == pytest.approx(0.0)


def test_duration_uses_the_velocity_and_acceleration_bounds():
    duration = segment_duration_s([0.08, 0.0, 0.0, 0.0, 0.0, 0.0], [1.5, 1.5, 1.5, 1.5, 1.5, 1.5])
    velocity_term = 1.875 * 0.08 / 1.5
    acceleration_term = (5.7735 * 0.08 / EVALUATION_ACCELERATION_RAD_S2) ** 0.5
    assert duration["continuous_s"] == pytest.approx(max(velocity_term, acceleration_term))
    assert duration["duration_s"] >= duration["continuous_s"] - 1e-12
    assert duration["duration_s"] % (1.0 / 120.0) == pytest.approx(0.0, abs=1e-12)
    assert duration["acceleration_bound_is_evaluation_choice"] is True


def test_effective_limit_is_the_smallest_positive_finite_source():
    limits = effective_velocity_limits(
        {
            "urdf": [1.5, None, 2.0, 1.0, 1.2, 1.4],
            "articulation": [1.2, 1.1, None, 0.8, 1.2, 1.4],
        }
    )
    assert limits == [1.2, 1.1, 2.0, 0.8, 1.2, 1.4]


def test_a_joint_with_no_positive_limit_is_blocked():
    with pytest.raises(ValueError, match="limit_unavailable"):
        effective_velocity_limits({"urdf": [1.0, None]})


def test_missing_velocity_limit_blocks_the_duration():
    with pytest.raises(ValueError, match="limit_unavailable"):
        segment_duration_s([0.1, 0.0], [1.0, 0.0])


def test_waypoint_scale_returns_to_the_ready_posture():
    ready = [0.1, -0.2, 0.3, -0.4, 0.5, 1.2]
    poses = scaled_waypoints(ready, 0.5)
    assert poses[0] == ready
    assert poses[-1] == ready
    assert poses[1][0] == pytest.approx(0.1 + 0.04)
    assert poses[1][5] == pytest.approx(1.2)
    samples = sample_quintic(poses[0], poses[1], 4)
    assert np.allclose(samples[0], poses[0])
    assert np.allclose(samples[-1], poses[1])
