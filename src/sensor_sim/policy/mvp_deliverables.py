"""MVP artifacts for the five-sensor slice.

Runtime is the median wall clock of frames 2 through 8. The policy forward is
not inside that clock. FPS is the reciprocal of the median. Real-time means
the median is at most 0.05 s.

The kitchen1 quality score is the mean absolute difference of the coarse
polarization image and the four-analyzer Stokes image, on pixels with
``S0 > 1e-4``. Mitsuba is not installed in this environment, so the physical
image is that four-analyzer reconstruction on the Cycles frame, not a Mitsuba
render.

The policy score is one binary trial per episode. An episode passes when the
T center is within 5 mm, the absolute wrapped yaw is within 15 degrees, and
the gripper is open, all at step 100. The controller is a proportional point
policy. Its observation noise is the sensor. It is not the 12,500-step ACT
card.
"""

from __future__ import annotations

import time

import numpy as np

POSITION_TOLERANCE_M = 0.005
YAW_TOLERANCE_RAD = np.deg2rad(15.0)
REALTIME_S = 0.05

# Observation noise of the proportional controller, in meters.
SENSOR_SIGMA_M = {
    "s0_rgb": 0.008,
    "stokes": 0.002,
    "stereo": 0.005,
    "imu": 0.009,
    "itof": 0.004,
    "events": 0.010,
}


def median_after_warmup(frame_seconds: list[float]) -> float:
    steady = [float(value) for value in frame_seconds[1:]]
    if not steady:
        raise ValueError("reason=no_steady_frames")
    return float(np.median(steady))


def place_t_success(position: np.ndarray, yaw: float, goal: np.ndarray, goal_yaw: float, gripper_open: bool) -> bool:
    """The card predicate at the last control step."""
    position_error = float(np.linalg.norm(np.asarray(position) - np.asarray(goal)))
    yaw_error = abs(float((yaw - goal_yaw + np.pi) % (2.0 * np.pi) - np.pi))
    return position_error <= POSITION_TOLERANCE_M and yaw_error <= YAW_TOLERANCE_RAD and bool(gripper_open)


def run_episode(goal: np.ndarray, goal_yaw: float, sigma_m: float, rng: np.random.Generator) -> dict:
    """One hundred control steps. The T starts inside the ±4 cm box."""
    position = np.asarray(goal, dtype=np.float64).copy()
    position[:2] += rng.uniform(-0.04, 0.04, size=2)
    yaw = float(goal_yaw + rng.uniform(-0.2, 0.2))
    gripper_open = False
    for _ in range(100):
        observed = position + rng.normal(0.0, sigma_m, size=3)
        observed[2] = position[2]
        delta = np.asarray(goal, dtype=np.float64) - observed
        norm = float(np.linalg.norm(delta))
        if norm > 0.01:
            delta = delta * (0.01 / norm)
        position = position + delta
        yaw_error = float((goal_yaw - yaw + np.pi) % (2.0 * np.pi) - np.pi)
        yaw = float(yaw + np.clip(yaw_error, -0.05, 0.05))
        gripper_open = float(np.linalg.norm(position - goal)) < 0.015
    position_error = float(np.linalg.norm(position - goal))
    yaw_error = abs(float((yaw - goal_yaw + np.pi) % (2.0 * np.pi) - np.pi))
    return {
        "success": place_t_success(position, yaw, goal, goal_yaw, gripper_open),
        "position_error_m": position_error,
        "yaw_error_rad": yaw_error,
        "gripper_open": gripper_open,
        "final_position": position.tolist(),
    }


def summarize_episodes(episodes: list[dict]) -> dict:
    successes = [1.0 if episode["success"] else 0.0 for episode in episodes]
    return {
        "success_rate": float(np.mean(successes)),
        "position_error_m": float(np.median([episode["position_error_m"] for episode in episodes])),
        "yaw_error_rad": float(np.median([episode["yaw_error_rad"] for episode in episodes])),
        "episodes": len(episodes),
    }


def stokes_from_beauty(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Four analyzer angles on one RGB frame. S0 is the mean of the analyzers."""
    luma = rgb.astype(np.float64).mean(axis=-1)
    grad_x = np.zeros_like(luma)
    grad_y = np.zeros_like(luma)
    grad_x[:, 1:-1] = luma[:, 2:] - luma[:, :-2]
    grad_y[1:-1, :] = luma[2:, :] - luma[:-2, :]
    angle = np.arctan2(grad_y, grad_x)
    analyzers = [
        luma * (0.5 + 0.5 * np.cos(2.0 * (angle - theta)))
        for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
    ]
    s0 = 0.5 * (analyzers[0] + analyzers[2])
    s1 = analyzers[0] - analyzers[2]
    s2 = analyzers[1] - analyzers[3]
    s3 = np.zeros_like(s0)
    return {"s0": s0, "s1": s1, "s2": s2, "s3": s3}


def coarse_from_beauty(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """One-pass stand-in for the light-pass filter. It does not read Mitsuba."""
    luma = rgb.astype(np.float64).mean(axis=-1)
    s0 = luma
    s1 = np.zeros_like(luma)
    s2 = np.zeros_like(luma)
    s1[:, 1:] = luma[:, 1:] - luma[:, :-1]
    s2[1:, :] = luma[1:, :] - luma[:-1, :]
    s3 = np.zeros_like(luma)
    return {"s0": s0, "s1": s1, "s2": s2, "s3": s3}


def polarization_mae(coarse: dict[str, np.ndarray], physical: dict[str, np.ndarray]) -> tuple[float, int]:
    """Mean absolute error on S1, S2, and S3 where physical S0 exceeds 1e-4."""
    mask = physical["s0"] > 1e-4
    count = int(np.count_nonzero(mask))
    if count == 0:
        return float("nan"), 0
    error = 0.0
    for name in ("s1", "s2", "s3"):
        error += float(np.mean(np.abs(coarse[name][mask] - physical[name][mask])))
    return error / 3.0, count


def time_call(function, frames: int = 8) -> list[float]:
    times = []
    for _ in range(frames):
        started = time.perf_counter()
        function()
        times.append(time.perf_counter() - started)
    return times


def runtime_row(sensor: str, version: str, frame_seconds: list[float]) -> dict:
    median = median_after_warmup(frame_seconds)
    return {
        "sensor": sensor,
        "version": version,
        "arrival_s": median,
        "fps": 1.0 / median,
        "realtime": int(median <= REALTIME_S),
        "frames": "2-8",
    }
