"""The physical sensor math, and the refusal of a beauty-PNG shortcut."""

import numpy as np
import pytest

from sensor_sim.policy.resource_log import group_resources
from sensor_sim.policy.sensor_fusion import encode_version, open_loop_100
from sensor_sim.policy.sensor_methods import (
    disparity_from_depth,
    homodyne_phase,
    imu_from_positions,
    quantize,
    stokes_policy_image,
    v2e_counts,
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
    positions = np.stack([np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0])])
    yaw = np.zeros(4)
    signal = imu_from_positions(positions, yaw, dt_s=1.0)
    assert signal[0] == pytest.approx(1.0)
    quantized = quantize(signal, step=0.5)
    assert quantized[0] == pytest.approx(1.0)


def test_physical_polarization_refuses_a_beauty_frame():
    rgb = np.zeros((8, 8, 3))
    with pytest.raises(ValueError, match="physical_shortcut"):
        encode_version("polarization", "physical", rgb, rgb, None, np.zeros(6))


def test_open_loop_uses_one_hundred_steps():
    import torch

    chunk = torch.zeros(8, 5)
    chunk[:, 0] = 0.01
    chunk[:, 4] = 1.0
    pose = open_loop_100(chunk, torch.zeros(3))
    assert pose["steps"] == 100
    assert pose["pose_m"][0] == pytest.approx(1.0)
    assert pose["gripper"] == pytest.approx(1.0)


def test_resource_summary_skips_a_cell_without_a_sample():
    grouped = group_resources(
        [
            {"policy": "act", "scene": "kitchen1", "condition": "stokes", "resources": {"gpu_memory_mib": {"peak": 1200}}},
            {"policy": "act", "scene": "kitchen1", "condition": "imu"},
        ]
    )
    assert grouped["by_policy"]["act"]["cells"] == 1
    assert grouped["by_scene"]["kitchen1"]["gpu_memory_mib_max"] == 1200
