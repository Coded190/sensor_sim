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
    measured = dofp.dofp_measure(
        _uniform(1.0, 0.0, 0.0, size=128), lambda raw, pixels: camera.polarization(raw, 0, pixels)
    )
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


def test_full_resolution_sensor_averages_its_pixels_into_each_film_pixel():
    """IMX250MZR read at a 128 px film: each film pixel averages (2448/128)^2 sensor pixels, a quarter per analyzer.
    S1 noise falls to the shot noise of two analyzers' blocks, and the DoLP floor with it."""
    camera = CameraNoise(seed=4)
    width = 128
    pixels = camera.sensor_pixels(width, hardware.POL_SENSOR_WIDTH_PX)
    assert pixels == pytest.approx((2448 / 128) ** 2)
    measured = dofp.dofp_measure(
        _uniform(1.0, 0.0, 0.0, size=width), lambda raw, n: camera.polarization(raw, 0, n), sensor_pixels=pixels
    )
    electrons = 0.8 * hardware.POL_FULL_WELL_E * pixels / 4.0  # per analyzer block
    shot = np.sqrt(2.0 * electrons) / (2.0 * electrons)
    interior = measured["s1"] / measured["s0"].mean()
    assert 0.9 * shot < np.std(interior) < 1.1 * shot
    # The DoLP of unpolarized light is a Rayleigh floor of mean sqrt(pi/2) x (S1 noise / S0).
    dolp = np.hypot(measured["s1"], measured["s2"]) / measured["s0"]
    assert float(dolp.mean()) == pytest.approx(np.sqrt(np.pi / 2.0) * shot, rel=0.15)


def test_rgb_camera_reads_a_bayer_sensor_block_and_8_bit_srgb():
    from sensor_sim.sensors.camera_noise import BAYER_SHARE, srgb8

    gray = np.full((64, 64, 3), 0.4)
    film = CameraNoise(seed=1)
    sensor = CameraNoise(seed=1)
    sensor.rgb_sensor_width_px = 1280
    noisy_film = film(gray, 0, "rgb")
    noisy_sensor = sensor(gray, 0, "rgb")
    # 400 sensor pixels per film pixel: green averages 200 of them, red and blue 100.
    ratio = np.std(noisy_film[..., 1]) / np.std(noisy_sensor[..., 1])
    assert ratio == pytest.approx(np.sqrt(400 * BAYER_SHARE[1]), rel=0.25)
    assert np.std(noisy_sensor[..., 0]) > np.std(noisy_sensor[..., 1])
    # Averaged codes are no longer on the 8-bit grid, but each film-scale pixel is.
    white = film.adc_range_e / film.e_per_unit
    coarse_one = CameraNoise(seed=1)
    coarse_one.rgb_sensor_width_px = 64
    one = coarse_one(gray, 0, "rgb")
    assert np.allclose(srgb8(one, white), one, atol=1e-6)
    # Below 2 x 2 pixels per film pixel the film itself is the Bayer mosaic, demosaicked bilinearly.
    coarse = CameraNoise(seed=1)
    coarse.rgb_sensor_width_px = 64
    edge = np.zeros((16, 16, 3))
    edge[:, 8:] = 0.8
    read = coarse(edge, 0, "rgb")
    assert np.all(np.isfinite(read)) and read[:, 2:5].mean() < 0.05 and read[:, 11:14].mean() > 0.6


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
