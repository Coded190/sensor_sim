"""BMI088 output stage: fixed errors, digital low-pass and Allan deviation (sensor method audit C4)."""

import math

import numpy as np
import pytest

from sensor_sim.sensors import hardware
from sensor_sim.sensors.imu_model import bmi088_output, draw_errors, low_pass
from sensor_sim.sensors.methods import imu_settings

DT = 0.002  # the 500 Hz physics pose history


def _allan(signal: np.ndarray, dt: float, tau: float) -> float:
    """Non-overlapping Allan deviation of a rate signal at averaging time ``tau``."""
    m = int(round(tau / dt))
    means = signal[: len(signal) // m * m].reshape(-1, m).mean(axis=1)
    return float(np.sqrt(0.5 * np.mean(np.diff(means) ** 2)))


def _stationary(seconds: float, seed: int = 0):
    from sensor_sim.sensors.stream import _visionsim

    _visionsim()
    from visionsim.emulate.imu import emulate_imu

    poses = np.repeat(np.eye(4)[None], int(seconds / DT), axis=0)
    readings = list(emulate_imu(poses, dt=DT, **imu_settings(), rng=np.random.default_rng(seed)))
    acc = np.stack([np.asarray(r["acc_reading"], dtype=np.float64).reshape(3) for r in readings])
    gyro = np.stack([np.asarray(r["gyro_reading"], dtype=np.float64).reshape(3) for r in readings])
    return acc, gyro


def test_low_pass_has_its_cutoff_gain():
    t = np.arange(20000) * DT
    for hz in (5.0, 47.0):
        y = low_pass(np.sin(2 * math.pi * hz * t), DT, hz)
        assert np.std(y[5000:]) * math.sqrt(2) == pytest.approx(1 / math.sqrt(2), rel=0.05)


def test_ten_stationary_minutes_match_the_data_sheet_noise():
    acc, gyro = _stationary(600.0)
    acc_out, gyro_out = bmi088_output(acc, gyro, DT, None)
    # Filtered white noise: variance density^2 / dt x a / (2 - a), a = 1 - exp(-2 pi f dt).
    for out, density, bandwidth in (
        (gyro_out, hardware.IMU_GYRO_NOISE_DENSITY, hardware.IMU_GYRO_BANDWIDTH_HZ),
        (acc_out, hardware.IMU_ACC_NOISE_DENSITY, hardware.IMU_ACC_BANDWIDTH_HZ),
    ):
        a = 1 - math.exp(-2 * math.pi * bandwidth * DT)
        expected = density / math.sqrt(DT) * math.sqrt(a / (2 - a))
        detrended = out[:1000] - out[:1000].mean(axis=0)  # 2 s, before the bias walk moves
        assert np.std(detrended) == pytest.approx(expected, rel=0.1)
    # Table 5 gives 0.1 °/s rms at 47 Hz, i.e. 0.014 °/s/√Hz x √47 Hz with a one-sided density. VisionSIM draws
    # density / sqrt(dt) (Crassidis), a two-sided density: sqrt(2) more, and the first-order filter's noise
    # bandwidth (pi/2 x 47 Hz at 500 Hz sampling) adds the rest. 0.17 °/s is the model as it stands (open issue).
    rms_dps = math.degrees(float(np.std(gyro_out[:1000] - gyro_out[:1000].mean(axis=0))))
    assert rms_dps == pytest.approx(0.168, rel=0.1)
    # Allan deviation: white rate noise N / sqrt(tau) plus the random-walk bias K sqrt(tau / 3).
    for tau in (1.0, 10.0):
        n, k = hardware.IMU_GYRO_NOISE_DENSITY, hardware.IMU_GYRO_BIAS_WALK
        expected = math.sqrt(n**2 / tau + k**2 * tau / 3)
        measured = np.mean([_allan(gyro_out[:, axis], DT, tau) for axis in range(3)])
        assert measured == pytest.approx(expected, rel=0.2)


def test_per_episode_errors_follow_the_data_sheet():
    draws = [draw_errors(np.random.default_rng(seed)) for seed in range(2000)]
    offsets = np.stack([d["gyro_offset"] for d in draws])
    assert math.degrees(float(np.std(offsets))) == pytest.approx(hardware.IMU_GYRO_OFFSET_DPS, rel=0.05)
    acc_offsets = np.stack([d["acc_offset"] for d in draws]) / hardware.STANDARD_GRAVITY
    assert float(np.std(acc_offsets)) == pytest.approx(hardware.IMU_ACC_OFFSET_G, rel=0.05)
    scale = np.stack([np.diag(d["gyro_matrix"]) for d in draws]) - 1.0
    assert float(np.std(scale)) == pytest.approx(hardware.IMU_GYRO_SENSITIVITY_TOLERANCE, rel=0.05)
    np.testing.assert_array_equal(draw_errors(np.random.default_rng(3))["acc_matrix"], draws[3]["acc_matrix"])
    # At rest, gravity reads through the misaligned axes: about 9.8 m/s² x 0.5° on x and y.
    level = np.stack([d["acc_matrix"] @ np.array([0.0, 0.0, 9.8]) for d in draws])
    tilt = np.std(level[:, :2]) / 9.8
    assert math.degrees(float(tilt)) == pytest.approx(
        math.degrees(math.hypot(math.radians(hardware.IMU_ACC_ALIGNMENT_DEG), hardware.IMU_ACC_CROSS_AXIS)), rel=0.1
    )


def test_session_draws_errors_per_episode_and_names_the_model():
    from sensor_sim.sensors.stream import SensorSession

    session = SensorSession(lambda *a, **k: None)
    session.begin_episode(5)
    assert session._imu_errors is None
    session.imu_model = "bmi088"
    session.begin_episode(5)
    first = session._imu_errors["gyro_offset"].copy()
    session.begin_episode(5)
    np.testing.assert_array_equal(session._imu_errors["gyro_offset"], first)
    session.begin_episode(6)
    assert not np.array_equal(session._imu_errors["gyro_offset"], first)
    poses = np.repeat(np.eye(4)[None], 26, axis=0)
    readings = list(session._live_imu(poses, DT))
    # A resting part reads its zero-rate offset (1 °/s typical) through a 47 Hz filter, not zero.
    assert np.linalg.norm(readings[-1]["gyro_reading"]) > 3 * hardware.IMU_GYRO_NOISE_DENSITY * math.sqrt(47.0)
