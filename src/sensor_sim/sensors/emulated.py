"""Sensor emulators on top of the rendered films: stereo, iToF, events and IMU (VisionSIM)."""

from __future__ import annotations

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.paths import visionsim_root
from sensor_sim.sensors.base import EVENT_PACKET_LENGTH, STEREO_BASELINE_M, STEREO_FORWARD_M
from sensor_sim.utils.events import event_line


def stereo_offsets(hand_pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World shift of the left and right eye from the RGB lens.

    The baseline runs along the image's right axis, hand -Y (``wrist_axes``), so a
    point has the same row in both eyes and is further right in the left eye. Until
    2026-12-12 it ran along hand X, the image's vertical: the right eye then looked
    through the gripper.
    """
    rotation = np.asarray(hand_pose, dtype=np.float64)[:3, :3]
    rotation = rotation / np.linalg.norm(rotation, axis=0)
    centre = -STEREO_FORWARD_M * rotation[:, 0]
    half = -0.5 * STEREO_BASELINE_M * rotation[:, 1]
    return centre - half, centre + half


ITOF_BINS = 64
"""Time bins per code period. 8 bins bias depth by up to 51 mm through the interpolated correlation; 64 bins by 0.06 mm."""


def itof_codes(captures: int = 4, bins: int = ITOF_BINS) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-wave sinusoidal modulation and four reference codes shifted by 0, 90, 180, 270 degrees.

    Same waveforms as VisionSIM ``make_conv_sinusoidal_codes``. The earlier codes
    (constant modulation, one-hot references) gave four identical taps at every
    depth, so the decoded phase was 0 everywhere.
    """
    samples = np.arange(bins, dtype=np.float64)
    phases = 2.0 * np.pi * np.arange(captures)[:, None] / captures
    modulation = 0.5 + 0.5 * np.cos(2.0 * np.pi * samples / bins)
    modulation_codes = np.broadcast_to(modulation / modulation.sum(), (captures, bins)).copy()
    reference_codes = 0.5 + 0.5 * np.cos(2.0 * np.pi * samples / bins - phases)
    return modulation_codes, reference_codes


def itof_taps(depth: np.ndarray, albedo: np.ndarray, simulate, ambient_power: float = 0.05) -> np.ndarray:
    """VisionSIM correlation taps. ``simulate`` is ``simulate_measurements``.

    A depth of 0 or less is a ray that hit nothing. It becomes NaN, which
    VisionSIM treats as no return (ambient light only), instead of 1/0**2.
    """
    depth = np.asarray(depth, dtype=np.float64)
    depth = np.where(depth > 0.0, depth, np.nan)
    albedo = np.asarray(albedo, dtype=np.float64)
    modulation, reference = itof_codes()
    period = 1.0 / 20e6
    event_line(
        "itof_taps",
        function="visionsim.emulate.itof.simulation.simulate_measurements",
        codes="conv_sinusoid",
        bins=ITOF_BINS,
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


def box_mean(array: np.ndarray, factor: int) -> np.ndarray:
    """Average ``factor`` × ``factor`` blocks of the last two axes (sub-pixels into pixels)."""
    values = np.asarray(array, dtype=np.float64)
    if factor == 1:
        return values
    *lead, height, width = values.shape
    if height % factor or width % factor:
        raise ClosedLoopError(f"reason=subpixel_grid shape={values.shape} factor={factor}")
    blocks = values.reshape(*lead, height // factor, factor, width // factor, factor)
    return blocks.mean(axis=(-3, -1))


def itof_subpixel_taps(samples: dict, wrist: dict, itof) -> np.ndarray:
    """Taps of each wrist pixel from its sub-pixel first-hit samples (``render_itof_samples``).

    Each sample is one return: VisionSIM's direct model gives its taps from its distance and its albedo
    times the cosine to the lens (the light source sits at the lens). The taps are linear in each
    return, so their box average is the taps of a pixel that sees all of them. At an edge the pixel
    holds two phasors and decodes to a depth between or beyond them, as a real sensor's flying pixels do.
    ``itof(depth, albedo)`` is the session's tap model (``visionsim_itof``).
    """
    from sensor_sim.sensors.polarization import view_cosine

    factor = int(samples["factor"])
    distance = np.asarray(samples["distance_m"], dtype=np.float64)
    cosine = view_cosine(samples["normals"], wrist)
    taps = np.asarray(itof(distance, np.asarray(samples["albedo"], dtype=np.float64) * cosine), dtype=np.float64)
    return box_mean(taps, factor)


def approximate_depth(depth: np.ndarray) -> dict:
    """Idealized range. No correlation taps."""
    return {"depth_m": np.asarray(depth, dtype=np.float64), "taps": None}


def imu_signal(
    poses: np.ndarray, dt: float, *, physical: bool, emulate, expert: np.ndarray | None = None
) -> np.ndarray:
    """Specific force and angular velocity from live poses. ``expert`` is ignored.

    Physical: ``emulate`` (VisionSIM noise and bias) then the IMU's ADC. Otherwise the ideal kinematics,
    unrounded. Until 2026-12-18 the rounding (0.05) sat in the approximate stack and physical had none.
    """
    del expert
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or poses.shape[0] < 3:
        raise ClosedLoopError(f"reason=imu_poses shape={poses.shape}")
    if physical:
        from sensor_sim.sensors.methods import imu_adc

        readings = list(emulate(poses, dt=dt))
        last = readings[-1]
        acc = np.asarray(last["acc_reading"], dtype=np.float64).reshape(3)
        gyro = np.asarray(last["gyro_reading"], dtype=np.float64).reshape(3)
        # The part's ADC: saturation and one-LSB rounding (BMI088, sensors/hardware.py).
        return imu_adc(np.concatenate([acc, gyro]))
    from sensor_sim.sensors.methods import ideal_imu

    return ideal_imu(poses, dt)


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


def approximate_events(
    reference: np.ndarray | None, frame: np.ndarray, response: str = "linlog", subframes=(), floor: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Ideal event camera: ON and OFF counts per pixel (not an event list), and the next reference.

    ``subframes`` are the frames between the last snapshot and ``frame``, oldest first. Each one moves the
    reference, so an edge that passes and leaves fires both ways, as the physical stack sees it. Without a
    ``reference`` this is the first frame: it sets the reference and fires nothing. ``floor`` is the log
    response's darkest radiance (``methods.event_floor``).
    """
    from sensor_sim.sensors.methods import event_log_level, ideal_event_counts

    if reference is None:
        reference = event_log_level(frame, response, floor)
    positive = np.zeros(np.shape(frame), dtype=np.float64)
    negative = np.zeros(np.shape(frame), dtype=np.float64)
    for image in (*subframes, frame):
        on, off, reference = ideal_event_counts(reference, image, response=response, floor=floor)
        positive += on
        negative += off
    return np.stack([positive, negative], axis=0), reference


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
    if rows.shape[0] == 0:
        return positive, negative, timestamp
    column = np.clip(rows[:, 0], 0, width - 1).astype(np.int64)
    row = np.clip(rows[:, 1], 0, height - 1).astype(np.int64)
    on = rows[:, 3] >= 0.0
    np.add.at(positive, (row[on], column[on]), 1.0)
    np.add.at(negative, (row[~on], column[~on]), 1.0)
    # Timestamps only grow, so the latest event of a pixel is its maximum.
    np.maximum.at(timestamp, (row, column), rows[:, 2])
    return positive, negative, timestamp


def phase_from_taps(taps: np.ndarray) -> np.ndarray:
    """Phase in [0, 1) of the four sinusoidal taps (VisionSIM ``decode_sinusoid``).

    Least-squares fit of the taps onto ``[1, cos(phi_k), sin(phi_k)]``. Depth is
    ``phase * c / (2 f)``; at 20 MHz one cycle is 7.49 m.
    """
    stacked = np.asarray(taps, dtype=np.float64)
    captures = stacked.shape[0]
    angles = 2.0 * np.pi * np.arange(captures) / captures
    design = np.column_stack([np.ones(captures), np.cos(angles), np.sin(angles)])
    coefficients = np.linalg.lstsq(design, stacked.reshape(captures, -1), rcond=None)[0]
    angle = np.arctan2(coefficients[2], coefficients[1]).reshape(stacked.shape[1:])
    return np.mod(angle / (2.0 * np.pi), 1.0)


def _visionsim():
    import sys

    root = str(visionsim_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def visionsim_imu(poses: np.ndarray, dt: float, rng: np.random.Generator | None = None):
    """VisionSIM inertial readings, including gravity, from the live pose history. ``rng`` seeds the noise."""
    _visionsim()
    from visionsim.emulate.imu import emulate_imu

    from sensor_sim.sensors.methods import imu_settings

    return emulate_imu(poses, dt=dt, **imu_settings(), rng=rng)


def visionsim_events(frames: list[np.ndarray], times: list[float]) -> np.ndarray:
    """VisionSIM v2e events as ``(x, y, t, p)``."""
    _visionsim()
    from visionsim.emulate.dvs.v2e.emulator import EventEmulator

    from sensor_sim.sensors.methods import event_emulator_settings

    emulator = EventEmulator(**event_emulator_settings(None))
    return event_records(frames, times, emulator.generate_events)


def visionsim_itof(depth: np.ndarray, albedo: np.ndarray) -> np.ndarray:
    """Call the VisionSIM iToF emulator. A missing import is a hard failure."""
    _visionsim()
    from visionsim.emulate.itof.simulation import simulate_measurements

    return itof_taps(depth, albedo, simulate_measurements)
