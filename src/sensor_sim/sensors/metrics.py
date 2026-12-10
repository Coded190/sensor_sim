"""Fidelity, arrival, and FPS for the five place_t sensors.

Quality is image or vector error, not task success. Frame 1 is warmup.
FPS is ``1 / median`` of the remaining frame times. Real-time means that
median is at most ``1/20`` s, the control period."""

from __future__ import annotations

from pathlib import Path

import numpy as np

REALTIME_S = 1.0 / 20.0


DEPTH_NEAR_M = 0.05


DEPTH_FAR_M = 5.0


STOKES_S0 = 1e-4


SENSORS = ("stereo", "polarization", "imu", "itof", "events")


def median_after_warmup(frame_seconds: list[float]) -> float:
    """Median of frames 2 through the end. Frame 1, index 0, is dropped."""
    steady = [float(value) for value in frame_seconds[1:]]
    if not steady:
        raise ValueError("reason=no_steady_frames")
    return float(np.median(steady))


def fps_from_frames(frame_seconds: list[float]) -> float:
    """Reciprocal of the steady median. This is not the mean of per-frame FPS."""
    median = median_after_warmup(frame_seconds)
    if median <= 0.0:
        raise ValueError("reason=nonpositive_frame_time")
    return 1.0 / median


def is_realtime(arrival_s: float) -> int:
    """1 when the median arrival fits in one 20 Hz control step."""
    return int(float(arrival_s) <= REALTIME_S + 1e-12)


def stokes_mae(coarse: np.ndarray, physical: np.ndarray, s0: np.ndarray) -> tuple[float, int]:
    """Mean absolute error on pixels with ``S0 > 1e-4``. Arrays are H×W×C."""
    mask = np.asarray(s0) > STOKES_S0
    if coarse.shape != physical.shape:
        raise ValueError(f"reason=shape coarse={coarse.shape} physical={physical.shape}")
    if mask.shape[:2] != coarse.shape[:2]:
        raise ValueError("reason=s0_shape")
    chosen = mask
    if coarse.ndim == 3:
        chosen = np.broadcast_to(mask[..., None], coarse.shape)
    if not np.any(mask):
        return float("nan"), 0
    error = np.abs(np.asarray(coarse, dtype=np.float64) - np.asarray(physical, dtype=np.float64))
    return float(np.mean(error[chosen])), int(np.count_nonzero(mask))


def depth_mae(estimate: np.ndarray, reference: np.ndarray) -> tuple[float, int]:
    """Mean absolute depth error in meters inside 0.05 m to 5 m."""
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    mask = np.isfinite(estimate) & np.isfinite(reference)
    mask &= (reference >= DEPTH_NEAR_M) & (reference <= DEPTH_FAR_M)
    mask &= (estimate >= DEPTH_NEAR_M) & (estimate <= DEPTH_FAR_M)
    count = int(np.count_nonzero(mask))
    if count == 0:
        return float("nan"), 0
    return float(np.mean(np.abs(estimate[mask] - reference[mask]))), count


def vector_mae(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Mean absolute error of an IMU 6-vector, or any equal-shaped pair."""
    estimate = np.asarray(estimate, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if estimate.shape != reference.shape:
        raise ValueError(f"reason=shape estimate={estimate.shape} reference={reference.shape}")
    return float(np.mean(np.abs(estimate - reference)))


def event_image(positive: np.ndarray, negative: np.ndarray, timestamp: np.ndarray) -> np.ndarray:
    """Three channels in ``[0, 1]``. Each channel is divided by its own maximum."""

    def scale(channel: np.ndarray) -> np.ndarray:
        array = np.asarray(channel, dtype=np.float64)
        peak = float(np.max(array)) if array.size else 0.0
        if peak <= 0.0:
            return np.zeros_like(array)
        return array / peak

    return np.stack([scale(positive), scale(negative), scale(timestamp)], axis=-1)


def depth_to_policy(depth_m: np.ndarray) -> np.ndarray:
    """Metric depth divided by 2 m, clipped to ``[0, 1]``, copied to three channels."""
    scaled = np.clip(np.asarray(depth_m, dtype=np.float64) / 2.0, 0.0, 1.0)
    return np.repeat(scaled[..., None], 3, axis=-1).astype(np.float32)


def kitchen1_blend(root: Path) -> Path:
    return Path(root) / "reports/multimodal_frames/kitchen1/props/scene.blend"


def benchmark_record(sensor: str, version: str, mae: float, arrival_s: float, frame_seconds: list[float]) -> dict:
    median = median_after_warmup(frame_seconds)
    record = {
        "sensor": sensor,
        "version": version,
        "mae": None if mae != mae else float(mae),
        "arrival_s": float(arrival_s),
        "median_frame_s": median,
        "fps": 1.0 / median,
        "realtime": is_realtime(arrival_s),
        "frame_count_steady": len(frame_seconds) - 1,
    }
    print(
        f"event=sensor_benchmark sensor={sensor} version={version} mae={record['mae']} "
        f"arrival_s={record['arrival_s']:.6g} fps={record['fps']:.6g} realtime={record['realtime']}",
        flush=True,
    )
    return record
