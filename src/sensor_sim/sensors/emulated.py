"""Sensor emulators on top of the rendered films: stereo, iToF, events and IMU (VisionSIM)."""

from __future__ import annotations

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.paths import visionsim_root
from sensor_sim.sensors.base import EVENT_PACKET_LENGTH, STEREO_BASELINE_M
from sensor_sim.utils.events import event_line


def stereo_eyes(origin: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left and right camera origins. The baseline is 0.065 m along ``right``."""
    origin = np.asarray(origin, dtype=np.float64)
    axis = np.asarray(right, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * STEREO_BASELINE_M * axis
    return origin - half, origin + half


def itof_taps(depth: np.ndarray, albedo: np.ndarray, simulate, ambient_power: float = 0.05) -> np.ndarray:
    """VisionSIM correlation taps. ``simulate`` is ``simulate_measurements``."""
    depth = np.asarray(depth, dtype=np.float64)
    albedo = np.asarray(albedo, dtype=np.float64)
    modulation = np.ones((4, 8), dtype=np.float64)
    reference = np.eye(4, 8, dtype=np.float64)
    period = 1.0 / 20e6
    event_line(
        "itof_taps",
        function="visionsim.emulate.itof.simulation.simulate_measurements",
        ambient_power=ambient_power,
        period_s=period,
        captures=4,
    )
    taps = np.asarray(
        simulate(
            depths=depth,
            albedos=albedo,
            modulation_codes=modulation,
            reference_codes=reference,
            period=period,
            ambient_power=float(ambient_power),
        )
    )
    if taps.ndim < 1 or taps.shape[0] != 4:
        raise ClosedLoopError(f"reason=itof_taps shape={taps.shape}")
    return taps


def fast_depth(depth: np.ndarray) -> dict:
    """Idealized range. No correlation taps."""
    return {"depth_m": np.asarray(depth, dtype=np.float64), "taps": None}


def imu_signal(
    poses: np.ndarray, dt: float, *, physical: bool, emulate, expert: np.ndarray | None = None
) -> np.ndarray:
    """Specific force and angular velocity from live poses. ``expert`` is ignored."""
    del expert
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or poses.shape[0] < 3:
        raise ClosedLoopError(f"reason=imu_poses shape={poses.shape}")
    if physical:
        readings = list(emulate(poses, dt=dt))
        last = readings[-1]
        acc = np.asarray(last["acc_reading"], dtype=np.float64).reshape(3)
        gyro = np.asarray(last["gyro_reading"], dtype=np.float64).reshape(3)
        return np.concatenate([acc, gyro]).astype(np.float32)
    positions = poses[:, :3, 3]
    velocity = (positions[1:] - positions[:-1]) / dt
    acceleration = (velocity[1:] - velocity[:-1]) / dt
    angular = np.zeros(3, dtype=np.float64)
    return np.concatenate([acceleration[-1], angular]).astype(np.float32)


def event_records(frames: list[np.ndarray], times: list[float], generate) -> np.ndarray:
    """``(x, y, t, p)`` rows. ``generate(frame, t)`` is one ``EventEmulator.generate_events`` call."""
    rows = []
    for frame, stamp in zip(frames, times, strict=True):
        produced = generate(np.asarray(frame), float(stamp))
        if produced is None or len(produced) == 0:
            continue
        native = np.asarray(produced, dtype=np.float64)
        # VisionSIM writes [t, x, y, p]. The packet stores [x, y, t, p].
        if native.shape[1] != 4:
            raise ClosedLoopError(f"reason=event_width shape={native.shape}")
        rows.append(np.stack([native[:, 1], native[:, 2], native[:, 0], native[:, 3]], axis=1))
    if not rows:
        return np.zeros((0, 4), dtype=np.float64)
    return np.concatenate(rows, axis=0)


def fast_events(first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """One threshold on the two endpoint frames. Not an event list."""
    delta = np.asarray(last, dtype=np.float64) - np.asarray(first, dtype=np.float64)
    positive = (delta > 0.05).astype(np.float64)
    negative = (delta < -0.05).astype(np.float64)
    return np.stack([positive, negative], axis=0)


def pad_event_packet(packet: np.ndarray, length: int = EVENT_PACKET_LENGTH) -> np.ndarray:
    """Fixed-length ``[x, y, t, p]`` packet. Extra events are clipped."""
    rows = np.asarray(packet, dtype=np.float32).reshape(-1, 4)
    out = np.zeros((length, 4), dtype=np.float32)
    count = min(int(rows.shape[0]), int(length))
    if count:
        out[:count] = rows[:count]
    return out


def bin_event_packet(packet: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positive count, negative count, and last timestamp on the event camera grid."""
    positive = np.zeros((height, width), dtype=np.float64)
    negative = np.zeros((height, width), dtype=np.float64)
    timestamp = np.zeros((height, width), dtype=np.float64)
    rows = np.asarray(packet, dtype=np.float64).reshape(-1, 4)
    for x_coord, y_coord, stamp, polarity in rows:
        column = int(np.clip(x_coord, 0, width - 1))
        row = int(np.clip(y_coord, 0, height - 1))
        if polarity >= 0.0:
            positive[row, column] += 1.0
        else:
            negative[row, column] += 1.0
        timestamp[row, column] = stamp
    return positive, negative, timestamp


def phase_from_taps(taps: np.ndarray) -> np.ndarray:
    """Phase in [0, 1) decoded from four correlation taps. This is a logged gap, not the policy tensor."""
    stacked = np.asarray(taps, dtype=np.float64)
    angle = np.arctan2(stacked[3] - stacked[1], stacked[0] - stacked[2])
    return np.mod(angle / (2.0 * np.pi), 1.0)


def _visionsim():
    import sys

    root = str(visionsim_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def visionsim_imu(poses: np.ndarray, dt: float):
    """VisionSIM inertial readings, including gravity, from the live pose history."""
    _visionsim()
    from visionsim.emulate.imu import emulate_imu

    return emulate_imu(poses, dt=dt)


def visionsim_events(frames: list[np.ndarray], times: list[float]) -> np.ndarray:
    """VisionSIM v2e events as ``(x, y, t, p)``."""
    _visionsim()
    from visionsim.emulate.dvs.v2e.emulator import EventEmulator

    emulator = EventEmulator()
    return event_records(frames, times, emulator.generate_events)


def visionsim_itof(depth: np.ndarray, albedo: np.ndarray) -> np.ndarray:
    """Call the VisionSIM iToF emulator. A missing import is a hard failure."""
    _visionsim()
    from visionsim.emulate.itof.simulation import simulate_measurements

    return itof_taps(depth, albedo, simulate_measurements)
