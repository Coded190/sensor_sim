"""CPU emulate worker for the policy-arrival clock.

Launched with the visionsim interpreter so the NumPy event, temporal-RGB, IMU,
and iToF implementations run in the environment that provides them. The parent
times the request. This process has no GPU path for those four methods.

Protocol: one JSON object per stdin line, one JSON object per stdout line.
Logs go to stderr.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def _events(job: dict) -> np.ndarray:
    from visionsim.emulate.dvs import EventEmulator
    from visionsim.utils.color import to_grayscale

    emulator = EventEmulator(pos_thres=0.2, neg_thres=0.2, sigma_thres=0.03, cutoff_hz=200.0, seed=2147483647)
    fps = float(job["fps"])
    chunks = []
    for index, path in enumerate(job["frames"]):
        frame = np.load(path)
        events = emulator.generate_events(to_grayscale(frame), index / fps)
        if events is not None and len(events):
            chunks.append(np.asarray(events))
    if not chunks:
        return np.zeros((0, 4), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _temporal_rgb(job: dict) -> np.ndarray:
    from visionsim.emulate.rgb import emulate_rgb_from_sequence

    sequence = [np.load(path) for path in job["frames"]]
    return np.asarray(emulate_rgb_from_sequence(sequence, rng=np.random.default_rng(2147483647)))


def _proper_pose(pose: np.ndarray) -> np.ndarray:
    """Blender camera matrices can carry scale. ``emulate_imu`` requires det(R) == 1."""
    cleaned = np.array(pose, dtype=np.float64, copy=True)
    left, _, right = np.linalg.svd(cleaned[:3, :3])
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1.0
        rotation = left @ right
    cleaned[:3, :3] = rotation
    return cleaned


def _imu(job: dict) -> np.ndarray:
    from visionsim.emulate.imu import emulate_imu

    poses = [_proper_pose(np.asarray(pose, dtype=np.float64)) for pose in job["poses"]]
    rows = []
    for sample in emulate_imu(poses, dt=float(job.get("dt", 1.0 / 30.0)), rng=np.random.default_rng(2147483647)):
        rows.append(np.concatenate([sample["acc_reading"], sample["gyro_reading"]]))
    if not rows:
        return np.zeros((0, 6), dtype=np.float64)
    return np.stack(rows, axis=0)


def _itof(job: dict) -> np.ndarray:
    from visionsim.emulate.itof.coding import make_coding_functions
    from visionsim.emulate.itof.decoding import decode
    from visionsim.emulate.itof.simulation import simulate_measurements

    depth = np.load(job["depth"])
    albedo = np.load(job["albedo"])
    valid = np.isfinite(depth) & (depth > 0) & (depth < 1e10)
    if not np.any(valid):
        raise RuntimeError("event=itof_empty")
    scene_max = float(np.quantile(depth[valid], 0.99))
    range_m = max(scene_max * 1.05, 1.0)
    freq = 299792458.0 / (2.0 * range_m)
    scheme = "convSin"
    modulation, reference = make_coding_functions(scheme, 4, 1001)
    measurements = simulate_measurements(
        depths=depth,
        albedos=albedo,
        modulation_codes=modulation,
        reference_codes=reference,
        period=1.0 / freq,
        exposure_time=1.0,
        ambient_power=0.05,
        light_power=1.0,
    )
    flat = measurements.reshape(measurements.shape[0], -1)
    recovered = decode(scheme, flat, freq).reshape(depth.shape)
    return np.where(valid, recovered, np.nan).astype(np.float32)


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        job = json.loads(line)
        started = time.perf_counter()
        try:
            op = job["op"]
            if op == "events":
                array = _events(job)
            elif op == "temporal_rgb":
                array = _temporal_rgb(job)
            elif op == "imu":
                array = _imu(job)
            elif op == "itof":
                array = _itof(job)
            else:
                raise RuntimeError(f"event=worker_unknown op={op}")
            destination = Path(job["destination"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, array)
            payload = {
                "ok": True,
                "device": "cpu",
                "emulate_seconds": time.perf_counter() - started,
                "measurement": str(destination),
                "shape": list(array.shape),
            }
        except Exception as exc:
            payload = {"ok": False, "device": "cpu", "error": str(exc)}
        sys.stdout.write(json.dumps(payload) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
