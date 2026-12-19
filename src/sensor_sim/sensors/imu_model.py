"""BMI088 output stage after VisionSIM's noise and bias (sensor method audit C4).

VisionSIM ``emulate_imu`` gives specific force and angular velocity with white noise and a random-walk bias at
each pose of the 500 Hz history. A BMI088 then adds its fixed errors (scale, cross-axis, alignment, offsets,
gyroscope g-sensitivity; drawn once per episode from the data sheet's typical values) and filters each axis in
its digital low-pass before the 400 Hz output (``hardware.IMU_*``). The filter is modelled as first order at the
data sheet's -3 dB bandwidth; the part's filter order is not published.

Measured (tests/test_imu_model.py): the gyroscope reads 0.17 °/s rms through the 47 Hz filter, against the data
sheet's 0.1 °/s. A factor sqrt(2) is the noise convention: VisionSIM draws density / sqrt(dt), a two-sided
density, while the data sheet's 0.014 °/s/√Hz x √47 Hz = 0.096 °/s is one-sided. The first-order filter's noise
bandwidth adds a factor 1.2. Decided 2026-12-18: keep VisionSIM's convention, so both stacks share one noise
draw; the physical gyroscope is about 1.7x noisier than the data sheet's typical value (sensor fixes report, C4).
"""

from __future__ import annotations

import math

import numpy as np

from sensor_sim.sensors import hardware


def _skew_free_cross(rng: np.random.Generator, sigma: float) -> np.ndarray:
    """Off-diagonal cross-axis couplings, each N(0, sigma)."""
    matrix = rng.normal(0.0, sigma, size=(3, 3))
    np.fill_diagonal(matrix, 0.0)
    return matrix


def draw_errors(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One part's fixed errors. Each data sheet typical value is one standard deviation (assumed)."""
    from scipy.spatial.transform import Rotation

    tilt = rng.normal(0.0, math.radians(hardware.IMU_ACC_ALIGNMENT_DEG), size=3)
    acc_matrix = Rotation.from_rotvec(tilt).as_matrix() @ (
        np.eye(3) + _skew_free_cross(rng, hardware.IMU_ACC_CROSS_AXIS)
    )
    gyro_matrix = np.diag(1.0 + rng.normal(0.0, hardware.IMU_GYRO_SENSITIVITY_TOLERANCE, size=3))
    gyro_matrix = gyro_matrix + _skew_free_cross(rng, hardware.IMU_GYRO_CROSS_AXIS)
    g_sensitivity = math.radians(hardware.IMU_GYRO_G_SENSITIVITY_DPS_PER_G) / hardware.STANDARD_GRAVITY
    return {
        "acc_matrix": acc_matrix,
        "acc_offset": rng.normal(0.0, hardware.IMU_ACC_OFFSET_G * hardware.STANDARD_GRAVITY, size=3),
        "gyro_matrix": gyro_matrix,
        "gyro_offset": rng.normal(0.0, math.radians(hardware.IMU_GYRO_OFFSET_DPS), size=3),
        # rad/s per m/s² of specific force; the data sheet's 0.1 °/s/g is a maximum over all axes, so each
        # coupling is drawn at a third of it.
        "gyro_g": rng.normal(0.0, g_sensitivity / 3.0, size=(3, 3)),
    }


def low_pass(signal: np.ndarray, dt: float, cutoff_hz: float) -> np.ndarray:
    """First-order low-pass along axis 0, started at the first sample (exact discretization of 1 / (1 + s/w))."""
    values = np.asarray(signal, dtype=np.float64)
    alpha = 1.0 - math.exp(-2.0 * math.pi * float(cutoff_hz) * float(dt))
    out = np.empty_like(values)
    out[0] = values[0]
    for k in range(1, len(values)):
        out[k] = out[k - 1] + alpha * (values[k] - out[k - 1])
    return out


def bmi088_output(acc: np.ndarray, gyro: np.ndarray, dt: float, errors: dict[str, np.ndarray] | None):
    """Specific force and angular velocity (N x 3 each, sensor frame, pose rate) as the part's filters output them.

    ``errors`` from ``draw_errors``; None filters only. The gyroscope's g-sensitivity reads the specific force.
    """
    acc = np.asarray(acc, dtype=np.float64).reshape(-1, 3)
    gyro = np.asarray(gyro, dtype=np.float64).reshape(-1, 3)
    if errors is not None:
        acc, gyro = (
            acc @ errors["acc_matrix"].T + errors["acc_offset"],
            gyro @ errors["gyro_matrix"].T + errors["gyro_offset"] + acc @ errors["gyro_g"].T,
        )
    return (
        low_pass(acc, dt, hardware.IMU_ACC_BANDWIDTH_HZ),
        low_pass(gyro, dt, hardware.IMU_GYRO_BANDWIDTH_HZ),
    )
