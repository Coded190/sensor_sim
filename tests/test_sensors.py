"""Fast sensor models and the sensor comparison metrics."""

from __future__ import annotations

import numpy as np
import pytest

from sensor_sim.policy.sensor_methods import (
    disparity_from_depth,
    homodyne_phase,
    imu_from_positions,
    quantize,
    stokes_policy_image,
    v2e_counts,
)
from sensor_sim.policy.sensor_metrics import (
    depth_mae,
    event_image,
    fps_from_frames,
    is_realtime,
    median_after_warmup,
    stokes_mae,
    vector_mae,
)


def test_stokes_image_is_zero_at_equal_channels_and_uses_s0():
    shape = (4, 4)
    stokes = {name: np.zeros(shape) for name in ("s0", "s1", "s2", "s3")}
    stokes["s0"][:] = 1.0
    image = stokes_policy_image(stokes)
    assert image.shape == (4, 4, 3)
    assert np.allclose(image, 0.5)


def test_disparity_shrinks_as_depth_grows():
    near = disparity_from_depth(np.array([[1.0]]))
    far = disparity_from_depth(np.array([[2.0]]))
    assert near[0, 0] == pytest.approx(2.0 * far[0, 0])


def test_phase_is_a_fraction_of_one_cycle():
    phase = homodyne_phase(np.array([0.0, 1.0, 10.0]))
    assert np.all(phase >= 0.0)
    assert np.all(phase < 1.0)


def test_v2e_fires_only_after_the_contrast_threshold():
    quiet = np.ones((3, 2, 2))
    positive, negative = v2e_counts(quiet, contrast=0.2)
    assert positive.sum() == 0.0 and negative.sum() == 0.0
    jump = np.stack([np.ones((2, 2)), np.full((2, 2), 2.0)])
    positive, negative = v2e_counts(jump, contrast=0.2)
    assert positive.sum() > 0.0
    assert negative.sum() == 0.0


def test_imu_acceleration_matches_a_constant_speedup():
    positions = np.stack(
        [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0])]
    )
    yaw = np.zeros(4)
    signal = imu_from_positions(positions, yaw, dt_s=1.0)
    assert signal[0] == pytest.approx(1.0)
    quantized = quantize(signal, step=0.5)
    assert quantized[0] == pytest.approx(1.0)


def test_stokes_and_depth_masks():
    coarse = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    physical = np.array([[[0.0, 0.0], [0.0, 0.0]]])
    s0 = np.array([[1e-6, 2e-4]])
    mae, count = stokes_mae(coarse, physical, s0)
    assert count == 1
    assert mae == pytest.approx(0.5)
    estimate = np.array([0.01, 0.2, 9.0])
    reference = np.array([0.2, 0.4, 1.0])
    depth, depth_count = depth_mae(estimate, reference)
    assert depth_count == 1
    assert depth == pytest.approx(0.2)
    assert vector_mae(np.array([0.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.5)
    image = event_image(np.array([[0.0, 2.0]]), np.array([[0.0, 0.0]]), np.array([[4.0, 0.0]]))
    assert image.shape[-1] == 3
    assert image[0, 1, 0] == pytest.approx(1.0)


def test_fps_drops_frame_1_and_the_realtime_gate():
    frames = [1.0, 0.04, 0.04, 0.04]
    assert median_after_warmup(frames) == pytest.approx(0.04)
    assert fps_from_frames(frames) == pytest.approx(25.0)
    assert is_realtime(0.04) == 1
    assert is_realtime(0.10) == 0
