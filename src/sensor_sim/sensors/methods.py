"""Fast and physical place_t sensors.

Physical polarization is a Mitsuba Stokes render. Physical stereo is two
camera renders. Physical iToF, events, and IMU are VisionSIM calls.
``FAST`` names are the cheaper simulator of that same sensor."""

from __future__ import annotations

import numpy as np

PHYSICAL = {
    "polarization": "mitsuba_stokes",
    "stereo": "mitsuba_stereo_pair",
    "itof": "visionsim_simulate_measurements",
    "events": "visionsim_generate_events",
    "imu": "visionsim_emulate_imu",
}


FAST = {
    "polarization": "coarse_from_beauty",
    "stereo": "spp1_stereo_pair",
    "itof": "idealized_depth",
    "events": "two_frame_threshold",
    "imu": "quantized_kinematics",
}


ITOF_HZ = 20e6


SPEED_OF_LIGHT = 299_792_458.0


STEREO_BASELINE_M = 0.065


STEREO_FOCAL_PX = 512.0


EVENT_CONTRAST = 0.15


def stokes_policy_image(stokes: dict[str, np.ndarray]) -> np.ndarray:
    """S1, S2, S3 each divided by S0, clipped to [-1, 1], then shifted into [0, 1]."""
    s0 = np.asarray(stokes["s0"], dtype=np.float64)
    channels = []
    for name in ("s1", "s2", "s3"):
        divided = np.zeros_like(s0)
        mask = s0 > 1e-4
        divided[mask] = np.asarray(stokes[name], dtype=np.float64)[mask] / s0[mask]
        divided = np.clip(divided, -1.0, 1.0)
        channels.append((divided + 1.0) * 0.5)
    return np.stack(channels, axis=-1).astype(np.float32)


def disparity_from_depth(
    distance_m: np.ndarray, focal_px: float = STEREO_FOCAL_PX, baseline_m: float = STEREO_BASELINE_M
) -> np.ndarray:
    """Perpendicular-depth approximation: disparity = baseline * focal / Z.

    ``distance_m`` is the Mitsuba ray distance. Nonpositive distances stay 0.
    """
    depth = np.asarray(distance_m, dtype=np.float64)
    disparity = np.zeros_like(depth)
    mask = depth > 1e-6
    disparity[mask] = baseline_m * float(focal_px) / depth[mask]
    return disparity


def homodyne_phase(distance_m: np.ndarray, frequency_hz: float = ITOF_HZ) -> np.ndarray:
    """Phase in [0, 1) of a round trip at ``frequency_hz``. One cycle is 1."""
    distance = np.asarray(distance_m, dtype=np.float64)
    cycles = (2.0 * float(frequency_hz) * distance) / SPEED_OF_LIGHT
    return np.mod(cycles, 1.0)


def v2e_counts(luminance: np.ndarray, contrast: float = EVENT_CONTRAST) -> tuple[np.ndarray, np.ndarray]:
    """Positive and negative event counts. Log intensity must cross ``contrast``.

    ``luminance`` is T×H×W and must be positive. A pixel does not fire again
    until the log intensity has moved another ``contrast`` from the last event.
    """
    frames = np.asarray(luminance, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError(f"reason=luminance_sequence shape={frames.shape}")
    log_frames = np.log(np.clip(frames, 1e-8, None))
    positive = np.zeros(frames.shape[1:], dtype=np.float64)
    negative = np.zeros_like(positive)
    reference = log_frames[0]
    for frame in log_frames[1:]:
        delta = frame - reference
        up = np.floor(np.clip(delta, 0.0, None) / contrast)
        down = np.floor(np.clip(-delta, 0.0, None) / contrast)
        positive += up
        negative += down
        moved = (up + down) > 0
        reference = np.where(moved, reference + np.sign(delta) * (up + down) * contrast, reference)
    return positive, negative


def imu_from_positions(positions_m: np.ndarray, yaw_rad: np.ndarray, dt_s: float) -> np.ndarray:
    """6-vector: linear acceleration (m/s^2) and angular velocity (rad/s).

    Acceleration is the second difference of position. Angular velocity is the
    first difference of yaw, written into the z component.
    """
    position = np.asarray(positions_m, dtype=np.float64)
    yaw = np.asarray(yaw_rad, dtype=np.float64).reshape(-1)
    if position.shape[0] < 3 or yaw.shape[0] != position.shape[0]:
        raise ValueError(f"reason=imu_trajectory positions={position.shape} yaw={yaw.shape}")
    if dt_s <= 0.0:
        raise ValueError(f"reason=imu_dt dt_s={dt_s}")
    velocity = (position[1:] - position[:-1]) / dt_s
    acceleration = (velocity[1:] - velocity[:-1]) / dt_s
    angular = np.zeros(3, dtype=np.float64)
    angular[2] = float((yaw[-1] - yaw[0]) / ((yaw.shape[0] - 1) * dt_s))
    signal = np.concatenate([acceleration[-1], angular])
    return signal.astype(np.float32)


def quantize(signal: np.ndarray, step: float = 0.05) -> np.ndarray:
    """Fast IMU. The same kinematic signal, rounded to ``step``."""
    values = np.asarray(signal, dtype=np.float64)
    return (np.round(values / step) * step).astype(np.float32)


def trajectory_from_expert(base_xyz: np.ndarray, expert: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions and yaw along the expert chunk, including the start pose."""
    cursor = np.asarray(base_xyz, dtype=np.float64).reshape(3).copy()
    yaw = 0.0
    positions = [cursor.copy()]
    yaws = [0.0]
    for action in np.asarray(expert, dtype=np.float64):
        cursor = cursor + action[:3]
        yaw = yaw + float(action[3])
        positions.append(cursor.copy())
        yaws.append(yaw)
    return np.stack(positions), np.asarray(yaws, dtype=np.float64)
