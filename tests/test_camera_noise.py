import numpy as np
import pytest

from sensor_sim.sensors.camera_noise import (
    ADC_BITS,
    EXPOSURE_FILL,
    FULL_WELL_E,
    ITOF_ADC_BITS,
    ITOF_FULL_WELL_E,
    ITOF_READ_NOISE_E,
    READ_NOISE_E,
    CameraNoise,
    expose,
    exposure_e_per_unit,
    itof_e_per_unit,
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


def test_session_seeds_the_imu_and_camera_noise_per_episode():
    from sensor_sim.sensors.stream import SensorSession

    session = SensorSession(render=None)
    session.begin_episode(5)
    first = session._imu_rng.standard_normal(3)
    session.begin_episode(5)
    assert np.array_equal(first, session._imu_rng.standard_normal(3))
    assert session.camera.seed == 5 and session.camera.e_per_unit is None
    session.begin_episode(6)
    assert not np.array_equal(first, session._imu_rng.standard_normal(3))


def test_policy_resize_box_averages_integer_multiples():
    from sensor_sim.sensors.measurements import _fit_chw, _fit_map

    image = np.random.default_rng(3).uniform(size=(512, 512, 3))
    fitted = _fit_chw(image)
    assert fitted.shape == (3, 128, 128)
    assert float(fitted[1, 5, 7]) == pytest.approx(float(image[20:24, 28:32, 1].mean()), rel=1e-5)
    taps = np.random.default_rng(4).uniform(size=(4, 256, 256))
    assert float(_fit_map(taps)[2, 0, 0]) == pytest.approx(float(taps[2, :2, :2].mean()), rel=1e-5)
    odd = _fit_chw(np.random.default_rng(5).uniform(size=(100, 100, 3)))
    assert odd.shape == (3, 128, 128)


def _taps(distance: np.ndarray, albedo: float = 0.3) -> np.ndarray:
    phase = 2 * np.pi * distance / 7.4948
    angles = 2 * np.pi * np.arange(4) / 4
    return np.stack([albedo / distance**2 * (0.5 + 0.25 * np.cos(angle - phase)) for angle in angles])


def test_itof_phase_noise_matches_the_four_tap_prediction():
    from sensor_sim.sensors.policy_inputs import itof_iq

    taps = _taps(np.full((300, 300), 0.2))
    i, q = itof_iq(CameraNoise(3).itof(taps, 25))
    clean_i, clean_q = itof_iq(taps)
    phase = np.arctan2(q, i) - np.arctan2(clean_q, clean_i)
    electrons = taps[:, 0, 0] * itof_e_per_unit(taps)
    quant_e = ITOF_FULL_WELL_E / (2**ITOF_ADC_BITS - 1)
    # phase = atan2(t1 - t3, t0 - t2), so each tap's variance enters weighted by sin2 or cos2 of the phase.
    variance = electrons + ITOF_READ_NOISE_E**2 + quant_e**2 / 12.0
    angle = np.arctan2(clean_q, clean_i)[0, 0]
    noise = (variance[0] + variance[2]) * np.sin(angle) ** 2 + (variance[1] + variance[3]) * np.cos(angle) ** 2
    amplitude = np.hypot(clean_i, clean_q)[0, 0] * itof_e_per_unit(taps)
    assert float(np.std(phase)) == pytest.approx(np.sqrt(noise) / (2 * amplitude), rel=0.05)


def test_itof_exposure_follows_the_frame_and_near_pixels_saturate():
    from sensor_sim.sensors.policy_inputs import itof_input_from_taps

    distance = np.full((40, 40), 0.2)
    distance[:4] = 0.00033  # the hand at the top edge of the view
    camera = CameraNoise(0)
    far, near = camera.itof(_taps(distance), 25), camera.itof(_taps(distance / 4), 25)
    policy = itof_input_from_taps(far)
    np.testing.assert_allclose(policy[:, :4], 0.0, atol=1e-4)  # saturated: no phase, no amplitude
    np.testing.assert_allclose(np.hypot(policy[0, 4:], policy[1, 4:]), 1.0, atol=1e-5)
    # Four times closer is 16 times brighter, and the workspace still does not saturate.
    assert itof_input_from_taps(near)[2, 4:].mean() - policy[2, 4:].mean() == pytest.approx(np.log10(16) / 8, abs=1e-3)
    assert np.array_equal(far, camera.itof(_taps(distance), 25))
    assert not np.array_equal(far, camera.itof(_taps(distance), 50))
