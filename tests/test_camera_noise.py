import numpy as np
import pytest

from sensor_sim.sensors.camera_noise import (
    ADC_BITS,
    EXPOSURE_FILL,
    FULL_WELL_E,
    READ_NOISE_E,
    CameraNoise,
    expose,
    exposure_e_per_unit,
)


def test_noise_variance_matches_the_poisson_gaussian_prediction():
    gain = 2_000.0  # electrons per unit radiance
    level = 1.5  # 3,000 e-, far from saturation
    image = np.full((400, 400, 3), level)
    out = expose(image, gain, np.random.default_rng(0)).astype(np.float64)
    electrons = out * gain
    quant_e = FULL_WELL_E / (2**ADC_BITS - 1)
    predicted = level * gain + READ_NOISE_E**2 + quant_e**2 / 12.0
    assert float(np.mean(electrons)) == pytest.approx(level * gain, rel=0.01)
    assert float(np.var(electrons)) == pytest.approx(predicted, rel=0.05)


def test_saturation_clips_at_the_full_well():
    gain = 1_000.0
    out = expose(np.full((8, 8, 3), 50.0), gain, np.random.default_rng(1))
    assert float(np.max(out)) == pytest.approx(FULL_WELL_E / gain, rel=1e-6)


def test_exposure_puts_the_99th_percentile_at_80_percent_of_full_well():
    image = np.linspace(0.0, 2.0, 10_000).reshape(100, 100)
    gain = exposure_e_per_unit(np.repeat(image[..., None], 3, axis=-1))
    assert float(np.percentile(image, 99.0)) * gain == pytest.approx(EXPOSURE_FILL * FULL_WELL_E, rel=1e-6)


def test_noise_is_seeded_per_episode_step_and_eye():
    image = np.random.default_rng(2).uniform(0.1, 1.0, (32, 32, 3))
    first, again = CameraNoise(), CameraNoise()
    first.begin_episode(7)
    again.begin_episode(7)
    assert np.array_equal(first(image, 25, "rgb"), again(image, 25, "rgb"))
    assert not np.array_equal(first(image, 25, "rgb"), first(image, 25, "left"))
    assert not np.array_equal(first(image, 25, "rgb"), first(image, 50, "rgb"))
    other = CameraNoise()
    other.begin_episode(8)
    assert not np.array_equal(first(image, 25, "rgb"), other(image, 25, "rgb"))


def test_exposure_is_fixed_by_the_first_frame_until_the_next_episode():
    camera = CameraNoise()
    camera.begin_episode(0)
    camera(np.full((16, 16, 3), 1.0), 25, "rgb")
    fixed = camera.e_per_unit
    camera(np.full((16, 16, 3), 0.1), 50, "rgb")
    assert camera.e_per_unit == fixed
    camera.begin_episode(1)
    camera(np.full((16, 16, 3), 0.1), 25, "rgb")
    assert camera.e_per_unit == pytest.approx(fixed * 10.0)

