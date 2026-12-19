"""Sensor method audit B2: the Sony IMX250MZR division-of-focal-plane camera, and iToF saturation."""

import numpy as np
import pytest

from sensor_sim.sensors import dofp, hardware
from sensor_sim.sensors.camera_noise import ITOF_FULL_WELL_E, CameraNoise, invalidate_saturated, itof_e_per_unit


def _uniform(s0: float, dolp: float, aolp_deg: float, size: int = 64) -> dict[str, np.ndarray]:
    angle = np.radians(2.0 * aolp_deg)
    full = np.full((size, size), 1.0)
    return {"s0": s0 * full, "s1": s0 * dolp * np.cos(angle) * full, "s2": s0 * dolp * np.sin(angle) * full}


def test_mosaic_cell_and_analyzer_law():
    index = dofp.mosaic_index(4, 4)
    assert [[dofp.ANGLES_DEG[i] for i in row] for row in index[:2, :2]] == [list(r) for r in hardware.POL_MOSAIC_DEG]
    images = dofp.analyzer_images(_uniform(1.0, 1.0, 0.0), extinction_ratio=1e9)
    # Fully polarized along 0 degrees: Malus's law through ideal analyzers.
    assert images[:, 0, 0] == pytest.approx([1.0, 0.5, 0.0, 0.5], abs=1e-9)


@pytest.mark.parametrize("aolp_deg", [0.0, 30.0, 75.0, 135.0])
def test_noise_free_dofp_recovers_a_uniform_patch_up_to_the_diattenuation(aolp_deg):
    measured = dofp.dofp_measure(_uniform(0.5, 0.3, aolp_deg))
    diattenuation = (hardware.POL_EXTINCTION_RATIO - 1.0) / (hardware.POL_EXTINCTION_RATIO + 1.0)
    s0, s1, s2 = (measured[k] for k in ("s0", "s1", "s2"))
    assert s0 == pytest.approx(np.full_like(s0, 0.5), rel=1e-9)  # border pixels included: normalized convolution
    assert np.hypot(s1, s2) / s0 == pytest.approx(np.full_like(s0, 0.3 * diattenuation), rel=1e-9)
    angle = np.degrees(0.5 * np.arctan2(s2, s1)) % 180.0
    assert angle == pytest.approx(np.full_like(s0, aolp_deg % 180.0), abs=1e-6)
    assert "s3" not in measured


def test_demosaicking_puts_false_polarization_on_an_unpolarized_edge():
    """A real DoFP artefact: each analyzer samples the edge at a different place."""
    stokes = _uniform(0.2, 0.0, 0.0, size=16)
    stokes["s0"][:, 8:] = 1.0
    measured = dofp.dofp_measure(stokes)
    dolp = np.hypot(measured["s1"], measured["s2"]) / measured["s0"]
    assert dolp[:, 2:5].max() < 1e-9 and dolp[:, 11:14].max() < 1e-9
    assert dolp[:, 7:9].max() > 0.1


def test_dofp_noise_matches_shot_noise_at_the_imx250mzr_full_well():
    """Unpolarized patch at the exposure the camera picks: S1 noise is the shot noise of two analyzer pixels."""
    camera = CameraNoise(seed=3)
    measured = dofp.dofp_measure(_uniform(1.0, 0.0, 0.0, size=128), lambda raw: camera.polarization(raw, 0))
    electrons = 0.8 * hardware.POL_FULL_WELL_E  # each analyzer reads S0/2 = the 99th percentile
    # S1 = I0 - I90 of interpolated pixels; at a pixel holding one of them the variance is about 2 electrons-worth.
    interior = measured["s1"][8:-8, 8:-8] / measured["s0"][8:-8, 8:-8].mean()
    shot = np.sqrt(2.0 * electrons) / (2.0 * electrons)
    # Bilinear interpolation averages neighbours: measured 0.74-0.76 of the two-pixel shot noise over five seeds.
    assert 0.65 * shot < np.std(interior) < 0.85 * shot
    # Noise alone gives an unpolarized patch a DoLP of about 0.007, the camera's polarization floor.
    dolp = np.hypot(measured["s1"], measured["s2"])[8:-8, 8:-8] / measured["s0"][8:-8, 8:-8]
    assert 0.005 < float(dolp.mean()) < 0.01
    assert camera.polarization_e_per_unit == pytest.approx(electrons / 0.5)


def test_itof_pixels_with_a_saturated_tap_are_invalid():
    taps = np.ones((4, 2, 2))
    taps[:3, 0, 0] = 9.0  # three of four taps clipped: the pre-2026-12-18 model decoded a biased phase here
    out = invalidate_saturated(taps, full_scale=9.0)
    assert np.all(out[:, 0, 0] == 0.0) and np.all(out[:, 1, 1] == 1.0)
    near = np.ones((4, 8, 8))
    near[:, 0, 0] = [400.0, 300.0, 0.001, 300.0]  # a gripper pixel 80 times above the median scene pixel
    read = CameraNoise(seed=0).itof(near, physics_step=0)
    assert np.all(read[:, 0, 0] == 0.0) and np.all(read[:, 4, 4] > 0.0)
    assert ITOF_FULL_WELL_E / itof_e_per_unit(near) < 400.0
