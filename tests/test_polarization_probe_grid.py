"""Scale-free checks for the polarization comparison grid."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.qualification.compare_polarization_probe import (
    aolp_from_stokes,
    choose_s1_sign,
    circular_difference,
    rec709,
)


def test_circular_difference_wraps_a_half_turn():
    reference = np.array([math.pi / 2.0 - 0.01])
    candidate = np.array([-math.pi / 2.0 + 0.01])
    delta = circular_difference(reference, candidate)
    assert abs(float(delta[0])) < 0.03


def test_s1_sign_follows_the_smaller_highlight_error():
    reference = np.array([[0.4, 0.4], [0.4, 0.4]])
    s2 = np.zeros((2, 2))
    s1 = np.full((2, 2), 1.0)
    mask = np.ones((2, 2), dtype=bool)
    # AoLP of (S1>0, S2=0) is 0. Reference 0.4 is closer to 0 than to pi/2 from negated S1.
    choice = choose_s1_sign(reference, s1, s2, mask)
    assert choice["s1_sign"] == 1
    assert choice["mean_abs_circular_aolp_direct"] < choice["mean_abs_circular_aolp_flipped"]


def test_rec709_luma_weights_sum_to_one():
    white = np.array([1.0, 1.0, 1.0])
    assert float(rec709(white)) == 1.0


def test_blender_camera_negates_mitsuba_x_and_z():
    from scripts.qualification.compare_polarization_cornell_stress import blender_rows_from_mitsuba

    source = np.array(
        [
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.2631174, 0.9647638, -2.2],
            [0.0, 0.9647638, -0.2631174, 0.6],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    rows = blender_rows_from_mitsuba(source)
    assert rows[0, 0] == 1.0
    assert rows[1, 3] == -2.2
    assert rows[2, 3] == 0.6
    assert rows[1, 2] == pytest.approx(-0.9647638)


def test_copper_normal_incidence_is_redder_than_blue():
    from scripts.qualification.compare_polarization_cornell_stress import normal_incidence_reflectance

    eta = np.array([0.201005, 0.92375, 1.10222])
    extinction = np.array([3.91326, 2.45305, 2.14209])
    reflectance = normal_incidence_reflectance(eta, extinction)
    assert reflectance[0] > reflectance[1] > reflectance[2]
    assert reflectance[0] < 1.0


def test_input_exposure_keeps_red_and_green():
    from scripts.qualification.compare_polarization_probe import _percentile_scale, _srgb

    red = np.array([0.570068, 0.0430135, 0.0443706])
    green = np.array([0.105421, 0.37798, 0.076425])
    scale = _percentile_scale([rec709(red), rec709(green)])
    encoded = _srgb(np.stack([red, green]) / scale)
    assert encoded[0, 0] > encoded[0, 1]
    assert encoded[0, 0] > encoded[0, 2]
    assert encoded[1, 1] > encoded[1, 0]
    assert encoded.shape[-1] == 3
