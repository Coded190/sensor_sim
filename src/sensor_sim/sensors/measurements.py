"""Turn rendered films into per-sensor measurements (physical and approximate) and policy tensors.

Both stacks are measured from the same Isaac snapshot and the same wrist view."""

from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np

from sensor_sim.envs.timing import CONTROL_TICKS, PHYSICS_DT
from sensor_sim.errors import ClosedLoopError
from sensor_sim.sensors.base import ALL_SENSORS, POLICY_IMAGE, POLICY_SENSORS, SENSOR_NAMES
from sensor_sim.sensors.emulated import (
    approximate_events,
    bin_event_packet,
    box_mean,
    event_records,
    imu_signal,
    itof_subpixel_taps,
    pad_event_packet,
    phase_from_taps,
    stereo_offsets,
)
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES
from sensor_sim.sensors.polarization import linear_polarization, linear_stokes, stokes_from_film, view_cosine
from sensor_sim.utils.events import event_line
from sensor_sim.utils.profiler import span

ITOF_RANGE_M = 299_792_458.0 / (2.0 * 20e6)
"""Unambiguous range of the 20 MHz iToF: 7.49 m."""

if TYPE_CHECKING:
    from sensor_sim.sensors.stream import SensorSession

# Sensor conditions a policy can be trained on: (image sensors, adds the 6-vector IMU).
SENSOR_CONDITIONS = {
    "s0_rgb": ((), False),
    "polarization": (("polarization",), False),
    "stokes": (("polarization",), False),
    "stereo": (("stereo",), False),
    "itof": (("itof",), False),
    "events": (("events",), False),
    "imu": ((), True),
    "stereo_imu": (("stereo",), True),
    "all": (POLICY_SENSORS, True),
}


def release_sensors(
    measurements: dict, *, t_start: float, t_end: float, required: tuple[str, ...] = SENSOR_NAMES
) -> dict:
    """One observation when every required sensor shares the snapshot and the control interval."""
    if not measurements:
        event_line("sync_incomplete", missing="all")
        return {"observation": None, "reason": "sync_incomplete", "missing": "all"}
    snapshot = None
    missing = []
    for name in required:
        item = measurements.get(name)
        if not item:
            missing.append(name)
            continue
        if snapshot is None:
            snapshot = item.get("snapshot_id")
        if item.get("snapshot_id") != snapshot:
            missing.append(name)
            continue
        start = float(item.get("t_start", -1.0))
        end = float(item.get("t_end", -1.0))
        if start < t_start - 1e-9 or end > t_end + 1e-9:
            missing.append(name)
    if missing or snapshot is None:
        event_line("sync_incomplete", missing=",".join(missing) or "snapshot")
        return {"observation": None, "reason": "sync_incomplete", "missing": ",".join(missing), "snapshot_id": snapshot}
    return {
        "observation": {"snapshot_id": snapshot, "sensors": measurements},
        "reason": "ok",
        "missing": "",
        "snapshot_id": snapshot,
    }


def require_policy_rgb(rgb: np.ndarray, *, allow_dark: bool = False) -> None:
    """A control step stops when the image is missing or non-finite.

    A physical film that is all zeros is a failed render. An approximate render
    at 1 spp (smoke) can be zero when its one sample misses the lights; that measurement
    is kept and logged.
    """
    array = np.asarray(rgb)
    if array.size == 0 or not np.isfinite(array).all():
        event_line("zero_image", max="nonfinite")
        raise ClosedLoopError("reason=zero_image")
    peak = float(np.max(np.abs(array)))
    if peak <= 1e-8:
        event_line("zero_image", max=peak, kept=int(allow_dark))
        if not allow_dark:
            raise ClosedLoopError("reason=zero_image")


def _resize_chw(array: np.ndarray, size: int) -> np.ndarray:
    """C×H×W to C×size×size. An integer multiple is box-averaged; anything else is nearest-index.

    Nearest-index on a 512 film kept 1 pixel in 16, which aliases edges and
    keeps the full per-pixel render noise. Box averaging uses every pixel.
    """
    channels, height, width = array.shape
    if height % size == 0 and width % size == 0:
        fy, fx = height // size, width // size
        return array.reshape(channels, size, fy, size, fx).mean(axis=(2, 4))
    rows = np.linspace(0, height - 1, size).astype(np.int64)
    cols = np.linspace(0, width - 1, size).astype(np.int64)
    return array[:, rows][:, :, cols]


def _fit_chw(image: np.ndarray, size: int = POLICY_IMAGE) -> np.ndarray:
    """Resize H×W×C or H×W to C×size×size float32."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=-1)
    fitted = _resize_chw(np.transpose(array, (2, 0, 1)), size)
    return np.ascontiguousarray(fitted).astype(np.float32)


def _fit_map(image: np.ndarray, size: int = POLICY_IMAGE) -> np.ndarray:
    """Resize C×H×W or H×W×C to C×size×size. A 4-channel iToF tap stack stays 4 channels."""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        array = array[None, ...]
    elif array.shape[-1] in (1, 3, 4) and array.shape[0] not in (1, 3, 4):
        array = np.transpose(array, (2, 0, 1))
    return np.ascontiguousarray(_resize_chw(array, size)).astype(np.float32)


def _stamp_policy(measurements: dict, rgb: np.ndarray | None, *, allow_dark: bool = False) -> None:
    """Write the policy tensors of the sensors in ``measurements``. Approximate and physical share each layout.

    A dark or non-finite RGB film stops the step (see ``policy_inputs`` for the layouts).
    """
    from sensor_sim.sensors.policy_inputs import (
        events_input,
        itof_input_from_phase,
        itof_input_from_taps,
        polarization_input,
    )

    images = {}
    if rgb is not None:
        require_policy_rgb(rgb, allow_dark=allow_dark)
        images["rgb"] = _fit_chw(rgb)
        require_policy_rgb(images["rgb"], allow_dark=allow_dark)
    policy: dict = {"images": images}
    if "polarization" in measurements:
        stokes = measurements["polarization"]["stokes"]
        # Average Stokes over each policy pixel before the ratios, so DoLP is not biased by noise.
        images["polarization"] = polarization_input(_fit_map(np.stack([stokes[name] for name in ("s0", "s1", "s2")])))
    if "stereo" in measurements:
        images["stereo"] = _fit_chw(np.asarray(measurements["stereo"]["left_rgb"], dtype=np.float64))
        policy["stereo_right"] = _fit_chw(np.asarray(measurements["stereo"]["right_rgb"], dtype=np.float64))
    if "itof" in measurements:
        taps = measurements["itof"].get("policy_taps", measurements["itof"].get("taps"))
        if taps is not None:
            images["itof"] = itof_input_from_taps(_fit_map(taps))
        else:
            item = measurements["itof"]
            images["itof"] = itof_input_from_phase(_fit_map(item["phase"])[0], _fit_map(item["amplitude"])[0])
    if "events" in measurements:
        item = measurements["events"]
        images["events"] = events_input(_fit_map(item["positive"])[0], _fit_map(item["negative"])[0])
        policy["event_packet"] = pad_event_packet(item.get("packet", np.zeros((0, 4))))
    if "imu" in measurements:
        policy["imu"] = np.asarray(measurements["imu"]["imu"], dtype=np.float32).reshape(6)
    snapshot = next(iter(measurements.values()))["snapshot_id"]
    measurements["policy"] = policy
    event_line(
        "policy_observation",
        snapshot_id=snapshot,
        sensors=",".join(images),
        **({"rgb_max": float(np.max(images["rgb"]))} if "rgb" in images else {}),
        **({"imu_norm": float(np.linalg.norm(policy["imu"]))} if "imu" in policy else {}),
    )


def _product(products: dict, key: str) -> np.ndarray:
    value = products.get(key)
    if value is None:
        event_line("sensor_missing", key=key)
        raise ClosedLoopError(f"reason={key}_missing")
    return np.asarray(value)


def _interval(packet: dict) -> tuple[float, float, dict]:
    t_end = float(packet["time_s"])
    t_start = t_end - CONTROL_TICKS * PHYSICS_DT
    common = {"snapshot_id": packet["snapshot_id"], "t_start": t_start, "t_end": t_end}
    return t_start, t_end, common


def _pose_dt(packet: dict) -> float:
    """Seconds between the poses of ``pose_history``. Every simulator must set it.

    Until 2026-12-18 a missing value defaulted to 2 ms in the physical stack and 50 ms in the approximate one, so
    the fake simulator's approximate IMU read an acceleration 625 times too small.
    """
    if "pose_dt" not in packet:
        event_line("sensor_missing", key="pose_dt")
        raise ClosedLoopError("reason=pose_dt_missing")
    dt = float(packet["pose_dt"])
    if not dt > 0.0:
        raise ClosedLoopError(f"reason=pose_dt dt={dt}")
    return dt


def _eye_offsets(packet):
    if "stereo_axis" in packet:
        from sensor_sim.sensors.base import STEREO_BASELINE_M

        half = packet["stereo_axis"] * STEREO_BASELINE_M / 2
        return -half, half
    return stereo_offsets(packet["hand_pose"])


def _stereo_origins(packet: dict) -> tuple[np.ndarray, np.ndarray]:
    """World position of each eye: the RGB lens plus the shift ``grab_jobs`` renders with."""
    lens = np.asarray(packet["mitsuba_snapshot"]["wrist_camera"]["origin_m"], dtype=np.float64)
    left, right = _eye_offsets(packet)
    return lens + left, lens + right


@contextmanager
def _stage(clock: dict | None, version: str, sensor: str, part: str = "encode"):
    """Time one encode stage of one sensor. ``clock`` sums seconds per ``<sensor>``."""
    started = time.perf_counter()
    with span(version, sensor, part):
        yield
    if clock is not None:
        clock[sensor] = clock.get(sensor, 0.0) + (time.perf_counter() - started)


def job_frames(name: str) -> tuple[str, str, str]:
    """``grab_jobs`` name -> (version, sensor, render part). ``approximate_stereo_left`` -> approximate, stereo, render_left."""
    version = "approximate" if name.startswith("approximate_") else "physical"
    base = name[len("approximate_") :] if version == "approximate" else name
    if base.startswith("stereo_"):
        return version, "stereo", f"render_{base.split('_', 1)[1]}"
    return version, base, "render"


def _disparity_summary(packet: dict, products: dict, key: str, left: np.ndarray, right: np.ndarray) -> dict:
    """SGM disparity error of one stack's pair against the left eye's true disparity (``disparity.py``).

    Empty when the left eye's distance render is missing (tests that pass bare products).
    """
    if products.get(key) is None:
        return {}
    from sensor_sim.sensors.disparity import stereo_disparity_check

    check = stereo_disparity_check(left, right, products[key], packet["mitsuba_snapshot"]["wrist_camera"])
    return {name: check[name] for name in ("disparity_epe_px", "disparity_matched", "disparity_bad_1px")}


def _phasor_itof(render: dict, camera, step: int) -> tuple[dict, dict]:
    """Physical iToF from the phasor render: taps per frequency, their noise, decode and dual-frequency unwrap.

    Each frequency is its own sub-frame through ``camera.itof`` (shot and read noise, saturation). A pixel is valid
    where it hit something lit by the illuminator, no frequency saturated and, with two frequencies, where the two phases agree on one
    distance (``itof_phasor.unwrap_two``). ``phase`` is the distance over the unambiguous range of the common
    divisor, 20 MHz for 100 and 120 MHz, the quantity the approximate stack sends. ``policy_taps`` carry that phase
    and the amplitude of the first frequency, in the layout ``itof_input_from_taps`` reads.
    """
    from sensor_sim.sensors.itof_phasor import (
        base_frequency,
        base_taps,
        phasor_from_taps,
        taps_from_phasor,
        unambiguous_range,
        unwrap_two,
    )

    frequencies = tuple(float(f) for f in render["frequencies_hz"])
    taps, phases = [], []
    # A pixel needs a hit and a return from the illuminator: a shadowed pixel holds only ambient light, whose phase
    # is noise (before 2026-12-18 such pixels could pass the two-frequency agreement by chance).
    valid = (np.asarray(render["distance_m"]) > 0.0) & (np.asarray(render["power"]) > 0.0)
    for index in range(len(frequencies)):
        clean = taps_from_phasor(render["power"], render["real"][index], render["imag"][index], render["albedo"])
        read = clean if camera is None else camera.itof(clean, step, index)
        valid &= np.any(read != 0.0, axis=0)
        taps.append(read)
        phases.append(phasor_from_taps(read)[0])
    amplitude = phasor_from_taps(taps[0])[1]
    base = base_frequency(frequencies)
    report: dict[str, str | float] = {"itof_frequencies_mhz": ",".join(f"{f / 1e6:g}" for f in frequencies)}
    saturated_or_empty = 1.0 - float(valid.mean())
    if len(frequencies) == 2:
        distance, _residual, agreed = unwrap_two(phases[0], phases[1], frequencies[0], frequencies[1])
        report["itof_unwrap_failed"] = round(float((valid & ~agreed).mean()), 4)
        valid &= agreed
    else:
        distance = phases[0] * unambiguous_range(frequencies[0])
    distance = np.where(valid, distance, 0.0)
    report["itof_invalid"] = round(float(1.0 - valid.mean()), 4)
    report["itof_saturated_or_empty"] = round(saturated_or_empty, 4)
    report["tap_shape"] = ",".join(str(value) for value in np.shape(taps))
    return {
        "taps": taps[0],
        "taps_per_frequency": np.stack(taps),
        "policy_taps": base_taps(distance, amplitude, base, valid),
        "depth_m": np.asarray(render["distance_m"], dtype=np.float64),
        "phase": distance / unambiguous_range(base),
        "decoded_depth_m": distance,
        "amplitude": amplitude,
        "valid": valid,
    }, report


def measurements_from_products(
    packet: dict,
    products: dict,
    *,
    itof,
    events,
    imu_emulate,
    luma_history: list,
    clock: dict | None = None,
    camera=None,
    sensors: tuple[str, ...] = ALL_SENSORS,
) -> dict:
    """Physical sensors. RGB is a render read through ``camera``; polarization is the Stokes
    render; iToF reads depth, albedo and normals from the RGB render; stereo has its own renders,
    read through ``camera``; events have their own render.

    ``camera(image, physics_step, eye)`` is the camera noise model (``CameraNoise``).
    Without it RGB and stereo stay clean renders and their definitions drop ``_noisy``.
    ``clock``, when given, receives the encode seconds of each sensor (and ``pack``,
    the resize into policy tensors). ``sensors`` limits the work to those sensors: nothing else is
    read from ``products``, and the result holds no entry for the rest.
    """
    del luma_history
    from sensor_sim.sensors.methods import (
        IDEAL_PHYSICAL_POLARIZATION,
        LEGACY_EVENTS,
        LEGACY_PHYSICAL_IMU,
        LEGACY_PHYSICAL_ITOF,
        PHYSICAL,
        SAMPLED_PHYSICAL_ITOF,
        camera_definition,
        event_floor,
        event_input,
    )

    _t_start, t_end, common = _interval(packet)
    if itof is None or events is None or imu_emulate is None:
        raise ClosedLoopError("reason=visionsim_missing")
    noisy = camera is not None
    step = int(packet["physics_step"])
    measurements = {}
    report = {}

    subpixel = "itof_samples" in products
    phasor = "itof_phasor" in products
    if phasor:
        names = dict(PHYSICAL)
        if len(products["itof_phasor"]["frequencies_hz"]) == 1:
            names["itof"] = "mitsuba_phasor_itof_noisy"
    else:
        names = {**PHYSICAL, "itof": SAMPLED_PHYSICAL_ITOF if subpixel else LEGACY_PHYSICAL_ITOF}
    dofp = products.get("polarization_sensor", "dofp") == "dofp"
    if not dofp:
        names["polarization"] = IDEAL_PHYSICAL_POLARIZATION
    response = products.get("event_response", "linlog")
    floor = event_floor(float(products.get("event_light_scale", 1.0)))
    if response != "log":
        names["events"] = LEGACY_EVENTS["physical"]
    if products.get("imu_model", "visionsim") != "bmi088":
        names["imu"] = LEGACY_PHYSICAL_IMU
    sensor_pixels = camera is not None and getattr(camera, "rgb_sensor_width_px", None) is not None
    exposed = float(products.get("rgb_exposure_ms", 0.0)) > 0.0
    for name, base in (("rgb", "mitsuba_path_rgb"), ("stereo", "mitsuba_stereo_pair")):
        names[name] = camera_definition(base, sensor_pixels=sensor_pixels, exposed=exposed) + "_noisy"
    if dofp and (camera is None or getattr(camera, "polarization_sensor_width_px", None) is None):
        names["polarization"] = "mitsuba_stokes_dofp_noisy"

    def definition(name: str) -> str:
        return names[name] if noisy else names[name].removesuffix("_noisy")

    rgb = None
    if "rgb" in sensors:
        rgb = np.asarray(_product(products, "rgb"), dtype=np.float64)
        if camera is not None:
            with _stage(clock, "physical", "camera_noise"):
                rgb = np.asarray(camera(rgb, step, "rgb"), dtype=np.float64)
        report["rgb"] = definition("rgb")
        report["camera_pixels"] = (
            "film" if camera is None or getattr(camera, "rgb_sensor_width_px", None) is None else "sensor"
        )
        report["rgb_exposure_ms"] = float(products.get("rgb_exposure_ms", 0.0))
    if "polarization" in sensors:
        film = _product(products, "stokes")
        with _stage(clock, "physical", "polarization"):
            # S0-S2 only: a division-of-focal-plane camera has no circular analyzer (polarization.LINEAR_STOKES).
            stokes = linear_stokes(stokes_from_film(film, CHANNEL_NAMES))
            if dofp:
                # Sony IMX250MZR: extinction ratio, 2 x 2 analyzer mosaic, sensor noise, bilinear demosaicking.
                from sensor_sim.sensors.dofp import dofp_measure

                noise = None if camera is None else (lambda raw, pixels: camera.polarization(raw, step, pixels))
                pixels = (
                    1.0
                    if camera is None
                    else camera.sensor_pixels(int(np.shape(stokes["s0"])[1]), camera.polarization_sensor_width_px)
                )
                stokes = dofp_measure(stokes, noise, sensor_pixels=pixels)
            dolp, aolp = linear_polarization(stokes)
        report["polarization_sensor"] = "dofp" if dofp else "ideal"
        measurements["polarization"] = {"stokes": stokes, "dolp": dolp, "aolp": aolp}
    if "stereo" in sensors:
        left_rgb, right_rgb = _product(products, "stereo_left"), _product(products, "stereo_right")
        if camera is not None:
            with _stage(clock, "physical", "camera_noise"):
                left_rgb, right_rgb = camera(left_rgb, step, "left"), camera(right_rgb, step, "right")
        with _stage(clock, "physical", "stereo"):
            left_origin, right_origin = _stereo_origins(packet)
            disparity = _disparity_summary(packet, products, "stereo_left_distance", left_rgb, right_rgb)
        measurements["stereo"] = {
            "left_rgb": left_rgb,
            "right_rgb": right_rgb,
            "left_origin": left_origin,
            "right_origin": right_origin,
            **disparity,
        }
    if "itof" in sensors and phasor:
        with _stage(clock, "physical", "itof"):
            measurements["itof"], itof_report = _phasor_itof(products["itof_phasor"], camera, step)
        report.update(itof_report)
    elif "itof" in sensors:
        wrist = packet["mitsuba_snapshot"]["wrist_camera"]
        with _stage(clock, "physical", "itof"):
            if subpixel:
                # One VisionSIM return per first-hit sample, mixed per pixel (render_itof_samples).
                samples = products["itof_samples"]
                taps = itof_subpixel_taps(samples, wrist, itof)
                factor = int(samples["factor"])
                # Mean distance over the sub-samples that hit something (diagnostic and indirect heuristic only).
                distance = np.asarray(samples["distance_m"], dtype=np.float64)
                hits = box_mean(distance > 0.0, factor)
                depth = np.where(hits > 0.0, box_mean(distance, factor) / np.maximum(hits, 1e-12), 0.0)
                normals = np.moveaxis(box_mean(np.moveaxis(samples["normals"], -1, 0), factor), 0, -1)
                albedo = box_mean(samples["albedo"], factor)
            else:
                # Legacy: VisionSIM divides albedo by d²; a matte surface returns less light at a grazing angle.
                depth = _product(products, "itof_depth")
                normals, albedo = _product(products, "itof_normals"), _product(products, "itof_albedo")
                taps = itof(depth, albedo * view_cosine(normals, wrist))
            if products.get("indirect_itof"):
                from sensor_sim.sensors.emulated import _visionsim, itof_taps
                from sensor_sim.sensors.temporal import indirect

                _visionsim()
                from visionsim.emulate.itof.simulation import simulate_measurements

                paths = indirect(depth, normals, albedo, wrist)
                for distance, weight in paths[1:]:
                    taps = taps + itof_taps(distance, weight, simulate_measurements, ambient_power=0)
            if camera is not None:
                taps = camera.itof(taps, step)
        # A saturated pixel reads four zero taps (CameraNoise.itof): no phase, no amplitude, depth 0.
        valid = np.any(np.asarray(taps) != 0.0, axis=0)
        phase = np.where(valid, phase_from_taps(taps), 0.0)
        measurements["itof"] = {
            "taps": taps,
            "depth_m": depth,
            "phase": phase,
            "decoded_depth_m": phase * ITOF_RANGE_M,
            "valid": valid,
        }
        report["itof_invalid"] = round(float(1.0 - valid.mean()), 4)
        report["tap_shape"] = ",".join(str(value) for value in taps.shape)
        report["itof_subpixels"] = int(products["itof_samples"]["factor"]) if subpixel else 0
    if "events" in sensors:
        frame = _product(products, "event_frame")
        with _stage(clock, "physical", "events"):
            # v2e reads ln(255 I) in HDR mode, or 255 I through its video curve (methods.event_input).
            sequence = products.get("subframes", []) + [(frame, t_end)]
            packet_rows = event_records(
                [event_input(image, response, floor) for image, _ in sequence], [t for _, t in sequence], events
            )
            positive, negative, timestamp = bin_event_packet(packet_rows, int(frame.shape[0]), int(frame.shape[1]))
        measurements["events"] = {
            "packet": packet_rows,
            "events_xy_tp": np.stack([positive, negative], axis=0),
            "positive": positive,
            "negative": negative,
            "timestamp": timestamp,
        }
        report["event_rows"] = int(packet_rows.shape[0])
        report["event_subframes"] = len(sequence)
        report["event_response"] = response
        report["event_floor"] = floor
    if "imu" in sensors:
        with _stage(clock, "physical", "imu"):
            dt = _pose_dt(packet)
            measurements["imu"] = {"imu": imu_signal(packet["pose_history"], dt, physical=True, emulate=imu_emulate)}
    measurements = {
        name: {**common, **measurements[name], "definition": definition(name)}
        for name in SENSOR_NAMES
        if name in measurements
    }
    if rgb is not None:
        measurements["rgb"] = {**common, "definition": definition("rgb")}
    with _stage(clock, "physical", "pack", "resize"):
        _stamp_policy(measurements, rgb)
    event_line(
        "sensor_measure",
        source="independent",
        snapshot_id=packet["snapshot_id"],
        sensors=",".join(sensors),
        **report,
    )
    return measurements


def wrist_view(packet: dict) -> dict:
    """The wrist camera of this physics step. Approximate and physical must share it."""
    camera = packet["mitsuba_snapshot"]["wrist_camera"]
    return {
        "snapshot_id": str(packet["snapshot_id"]),
        "physics_step": int(packet["physics_step"]),
        "camera_origin_m": [float(value) for value in camera["origin_m"]],
        "camera_target_m": [float(value) for value in camera["target_m"]],
    }


def require_same_view(approximate: dict, physical: dict) -> None:
    """Refuse a pair whose cameras or physics steps differ."""
    left, right = approximate["view"], physical["view"]
    if left["snapshot_id"] != right["snapshot_id"] or int(left["physics_step"]) != int(right["physics_step"]):
        event_line("view_mismatch", snapshot_id=left["snapshot_id"], other=right["snapshot_id"])
        raise ClosedLoopError("reason=view_mismatch")
    if not np.allclose(left["camera_origin_m"], right["camera_origin_m"], atol=1e-9):
        event_line("view_mismatch", detail="origin")
        raise ClosedLoopError("reason=view_mismatch")
    if not np.allclose(left["camera_target_m"], right["camera_target_m"], atol=1e-9):
        event_line("view_mismatch", detail="target")
        raise ClosedLoopError("reason=view_mismatch")
    event_line(
        "same_view",
        snapshot_id=left["snapshot_id"],
        physics_step=left["physics_step"],
        origin_m=left["camera_origin_m"],
    )


def approximate_from_products(
    packet: dict,
    products: dict,
    luma_history: list,
    clock: dict | None = None,
    sensors: tuple[str, ...] = ALL_SENSORS,
) -> dict:
    """Approximate simulator of each sensor. One centre render serves RGB, polarization, and iToF.

    Each sensor gives the same quantities as its physical version from an analytic function of renderer
    ground truth, without detector effects: iToF phase and 1/d² amplitude from the pixel's depth, the IMU's
    ideal kinematics without noise or rounding.
    """
    del luma_history
    from sensor_sim.sensors.methods import (
        APPROXIMATE,
        CHEAP_SUFFIX,
        LEGACY_EVENTS,
        event_floor,
        homodyne_phase,
        ideal_itof_amplitude,
    )
    from sensor_sim.sensors.polarization import fresnel_diffuse_stokes

    _t_start, _t_end, common = _interval(packet)
    measurements = {}
    rgb = _product(products, "approximate_rgb") if "rgb" in sensors else None
    if "polarization" in sensors:
        center, normals = _product(products, "approximate_rgb"), _product(products, "approximate_normals")
        with _stage(clock, "approximate", "polarization"):
            coarse = fresnel_diffuse_stokes(center, normals, packet["mitsuba_snapshot"]["wrist_camera"])
            dolp, aolp = linear_polarization(coarse)
        measurements["polarization"] = {"stokes": coarse, "dolp": dolp, "aolp": aolp}
    if "stereo" in sensors:
        left_rgb, right_rgb = (
            _product(products, "approximate_stereo_left"),
            _product(products, "approximate_stereo_right"),
        )
        with _stage(clock, "approximate", "stereo"):
            left_origin, right_origin = _stereo_origins(packet)
            disparity = _disparity_summary(packet, products, "approximate_stereo_left_distance", left_rgb, right_rgb)
        measurements["stereo"] = {
            "left_rgb": left_rgb,
            "right_rgb": right_rgb,
            "left_origin": left_origin,
            "right_origin": right_origin,
            **disparity,
        }
    if "itof" in sensors:
        depth = _product(products, "approximate_depth")
        normals, albedo = _product(products, "approximate_normals"), _product(products, "approximate_albedo")
        with _stage(clock, "approximate", "itof"):
            phase = homodyne_phase(depth)
            cosine = view_cosine(normals, packet["mitsuba_snapshot"]["wrist_camera"])
            amplitude = ideal_itof_amplitude(depth, albedo, cosine)
        measurements["itof"] = {"taps": None, "depth_m": depth, "phase": phase, "amplitude": amplitude}
    if "events" in sensors:
        current = _product(products, "approximate_event_frame")
        response = products.get("event_response", "linlog")
        with _stage(clock, "approximate", "events"):
            # The physical stack's sub-frames: the same renders, read by the ideal pixel.
            counts, reference = approximate_events(
                products.get("approximate_event_reference"),
                current,
                response,
                # The sub-frames are physical-tier renders; mixed with cheap frames their render difference
                # would fire as events, so the cheap tier reads one frame per snapshot.
                []
                if products.get("approximate_render", "matched") == "cheap"
                else [image for image, _ in products.get("subframes", [])],
                floor=event_floor(float(products.get("event_light_scale", 1.0))),
            )
        measurements["events"] = {
            "packet": np.zeros((0, 4), dtype=np.float64),
            "events_xy_tp": counts,
            "positive": counts[0],
            "negative": counts[1],
            "timestamp": np.zeros_like(counts[0]),
            "reference": reference,
        }
    if "imu" in sensors:
        with _stage(clock, "approximate", "imu"):
            signal = imu_signal(packet["pose_history"], _pose_dt(packet), physical=False, emulate=None)
        measurements["imu"] = {"imu": signal}
    names = dict(APPROXIMATE)
    if products.get("event_response", "linlog") != "log":
        names["events"] = LEGACY_EVENTS["approximate"]
    if products.get("approximate_render", "matched") == "cheap":
        for name in ("rgb", "stereo", "polarization", "itof", "events"):
            names[name] += CHEAP_SUFFIX
    measurements = {
        name: {**common, **measurements[name], "definition": names[name]}
        for name in SENSOR_NAMES
        if name in measurements
    }
    if rgb is not None:
        measurements["rgb"] = {**common, "definition": names["rgb"]}
    with _stage(clock, "approximate", "pack", "resize"):
        _stamp_policy(measurements, rgb, allow_dark=True)
    return measurements


def _phase_mae(difference: np.ndarray, valid: np.ndarray | None) -> float | None:
    wrapped = np.abs((np.asarray(difference, dtype=np.float64) + 0.5) % 1.0 - 0.5)
    if valid is not None:
        wrapped = wrapped[np.asarray(valid, dtype=bool)]
    return float(np.mean(wrapped)) if wrapped.size else None


def measurement_gaps(approximate: dict, physical: dict) -> dict:
    """Same-view gaps. These numbers are not a sim-to-real score."""
    from sensor_sim.sensors.polarization import polarization_mae

    stokes_mae, stokes_count = polarization_mae(
        approximate["polarization"]["stokes"], physical["polarization"]["stokes"]
    )
    physical_pair = np.abs(
        np.asarray(physical["stereo"]["left_rgb"], dtype=np.float64)
        - np.asarray(physical["stereo"]["right_rgb"], dtype=np.float64)
    )
    approximate_pair = np.abs(
        np.asarray(approximate["stereo"]["left_rgb"], dtype=np.float64)
        - np.asarray(approximate["stereo"]["right_rgb"], dtype=np.float64)
    )
    phase = np.asarray(physical["itof"]["phase"], dtype=np.float64) - np.asarray(
        approximate["itof"]["phase"], dtype=np.float64
    )
    event_count = np.abs(np.asarray(physical["events"]["positive"]) - np.asarray(approximate["events"]["positive"]))
    event_count = event_count + np.abs(
        np.asarray(physical["events"]["negative"]) - np.asarray(approximate["events"]["negative"])
    )
    imu = np.asarray(physical["imu"]["imu"], dtype=np.float64) - np.asarray(approximate["imu"]["imu"], dtype=np.float64)
    return {
        "stokes_mae": None if stokes_count == 0 else float(stokes_mae),
        # Mean gap between the two stacks' |left - right| images. Not a disparity: no matcher runs.
        "pair_difference_mae": float(np.mean(np.abs(physical_pair - approximate_pair))),
        # SGM end-point error of each stack's pair against the true disparity (None without a distance render).
        "disparity_epe_physical_px": physical["stereo"].get("disparity_epe_px"),
        "disparity_epe_approximate_px": approximate["stereo"].get("disparity_epe_px"),
        # Circular difference in cycles over the pixels the physical sensor reads (saturated pixels excluded).
        # Until 2026-12-18 the plain difference counted a wrap across 0 as almost a full cycle.
        "phase_mae": _phase_mae(phase, physical["itof"].get("valid")),
        "event_count_l1": float(np.sum(event_count)),
        "event_packet_l1": float(
            abs(
                int(np.asarray(physical["events"]["packet"]).shape[0])
                - int(np.asarray(approximate["events"]["packet"]).shape[0])
            )
        ),
        "imu_l2": float(np.linalg.norm(imu)),
    }


def paired_from_products(
    packet: dict,
    products: dict,
    *,
    itof,
    events,
    imu_emulate,
    luma_history: list,
    versions: tuple[str, ...] = ("approximate", "physical"),
    camera=None,
    sensors: tuple[str, ...] = ALL_SENSORS,
) -> dict:
    """One Isaac state. Approximate and physical are separate simulator calls of that state."""
    view = wrist_view(packet)
    left_origin, right_origin = _stereo_origins(packet)
    view["stereo_left_origin_m"] = [float(value) for value in left_origin]
    view["stereo_right_origin_m"] = [float(value) for value in right_origin]
    view["stereo_baseline_m"] = float(np.linalg.norm(right_origin - left_origin))
    physical = None
    approximate = None
    physical_encode_s = 0.0
    approximate_encode_s = 0.0
    physical_clock: dict[str, float] = {}
    approximate_clock: dict[str, float] = {}
    if "physical" in versions:
        started = time.perf_counter()
        physical = measurements_from_products(
            packet,
            products,
            itof=itof,
            events=events,
            imu_emulate=imu_emulate,
            luma_history=luma_history,
            clock=physical_clock,
            camera=camera,
            sensors=sensors,
        )
        physical_encode_s = time.perf_counter() - started
        physical["view"] = view
    if "approximate" in versions:
        started = time.perf_counter()
        approximate = approximate_from_products(
            packet, products, luma_history, clock=approximate_clock, sensors=sensors
        )
        approximate_encode_s = time.perf_counter() - started
        approximate["view"] = view
    gaps = None
    if approximate is not None and physical is not None:
        require_same_view(approximate, physical)
        if set(sensors) == set(ALL_SENSORS):
            with span("compare", "gaps"):
                gaps = measurement_gaps(approximate, physical)
    return {
        "approximate": approximate,
        "physical": physical,
        "view": view,
        "gaps": gaps,
        "approximate_encode_s": approximate_encode_s,
        "physical_encode_s": physical_encode_s,
        "encode_seconds": {"physical": physical_clock, "approximate": approximate_clock},
    }


def condition_spec(name: str) -> tuple[tuple[str, ...], bool]:
    """Image sensors and whether the 6-vector IMU is added for one sensor condition.

    ``stokes`` is the polarization image. ``s0_rgb`` is the wrist RGB alone.
    ``all`` is the four images plus the IMU.
    """
    if name not in SENSOR_CONDITIONS:
        raise ClosedLoopError(f"reason=unknown_condition condition={name}")
    sensors, use_imu = SENSOR_CONDITIONS[name]
    return sensors, bool(use_imu)


def sensor_report(measurements: dict) -> dict:
    """Finite check and the definition string for each sensor the policy can read."""
    policy = measurements["policy"]
    report = {}
    for name in SENSOR_NAMES:
        item = measurements[name]
        array = np.asarray(policy["imu"] if name == "imu" else policy["images"][name])
        report[name] = {
            "definition": str(item["definition"]),
            "shape": list(array.shape),
            "finite": bool(array.size and np.isfinite(array).all()),
            "max_abs": float(np.max(np.abs(array))) if array.size else 0.0,
        }
    packet = np.asarray(measurements["events"].get("packet", np.zeros((0, 4))))
    taps = measurements["itof"].get("taps")
    event_line(
        "sensor_report",
        sensors=",".join(SENSOR_NAMES),
        definitions=",".join(report[name]["definition"] for name in SENSOR_NAMES),
        finite=",".join(f"{name}:{int(report[name]['finite'])}" for name in SENSOR_NAMES),
        max_abs=",".join(f"{name}:{report[name]['max_abs']:.6g}" for name in SENSOR_NAMES),
        itof_taps=0 if taps is None else int(np.asarray(taps).shape[0]),
        event_columns=int(packet.shape[-1]) if packet.size else 4,
        imu_function=report["imu"]["definition"],
    )
    return report


def freeze_packet(packet: dict) -> dict:
    """Deep-copy an Isaac/Fake packet so later env.step cannot mutate an in-flight snapshot."""
    return copy.deepcopy(packet)


# The renders each sensor reads. An approximate sensor reads the same ones with a ``approximate_`` prefix, except that
# approximate polarization needs only the centre view. The IMU reads poses.
SENSOR_FILMS = {
    "physical": {
        "rgb": ("rgb",),
        "polarization": ("polarization",),
        "stereo": ("stereo_left", "stereo_right"),
        "itof": ("itof",),
        "events": ("events",),
        "imu": (),
    },
    "approximate": {
        "rgb": ("approximate_rgb",),
        "polarization": ("approximate_rgb",),
        "stereo": ("approximate_stereo_left", "approximate_stereo_right"),
        "itof": ("approximate_rgb",),
        "events": ("approximate_events",),
        "imu": (),
    },
}


def sensor_films(version: str, sensor: str, itof_subpixels: int) -> tuple[str, ...]:
    """The renders one sensor of one stack reads. Physical iToF reads ``rgb`` when it has no render of its own."""
    films = SENSOR_FILMS[version][sensor]
    if version == "physical" and sensor == "itof" and int(itof_subpixels) < 1:
        return ("rgb",)
    return films


def grab_jobs(
    packet: dict,
    *,
    spp: int,
    versions: tuple[str, ...],
    sensors: tuple[str, ...] = ALL_SENSORS,
    itof_subpixels: int = 0,
) -> list[tuple[str, str, int, np.ndarray | None]]:
    """Ordered Mitsuba grabs for one frozen snapshot: the films that ``sensors`` read. Physical then approximate.

    Both versions render at ``spp``, so they differ in the sensor model and not in render noise.
    Until 2026-12-13 the approximate renders had 1 spp.

    Approximate cameras carry a ``approximate_`` prefix so the renderer uses its approximate scene
    (with the normals AOV) by name: choosing by spp sent approximate renders to the
    physical scene whenever the physical spp was 1, as in the smoke config.

    Each render is made once. ``rgb`` is the centre view's plain render: RGB reads
    its colour and iToF its depth, albedo and normals. ``approximate_rgb`` also feeds approximate
    polarization (normals) and approximate iToF (depth). Events keep their own render
    because its seed is fixed: new Monte Carlo noise per frame would fire as events.

    With ``itof_subpixels`` > 0 physical iToF has its own first-hit render (``itof``, one sample per
    sub-pixel); with 0 it reads the AOVs of ``rgb``, the model before 2026-12-18.
    """
    left, right = _eye_offsets(packet)
    jobs: list[tuple[str, str, int, np.ndarray | None]] = []
    if "physical" in versions:
        jobs.extend(
            [
                ("polarization", "polarization", int(spp), None),
                ("rgb", "rgb", int(spp), None),
                ("itof", "itof", 1, None),
                ("stereo_left", "rgb", int(spp), left),
                ("stereo_right", "rgb", int(spp), right),
                ("events", "intensity", int(spp), None),
            ]
        )
    if "approximate" in versions:
        jobs.extend(
            [
                ("approximate_rgb", "approximate_rgb", int(spp), None),
                ("approximate_stereo_left", "approximate_rgb", int(spp), left),
                ("approximate_stereo_right", "approximate_rgb", int(spp), right),
                ("approximate_events", "approximate_intensity", int(spp), None),
            ]
        )
    films = {
        film for version in versions for sensor in sensors for film in sensor_films(version, sensor, itof_subpixels)
    }
    return [job for job in jobs if job[0] in films]


def products_from_rendered(
    rendered: dict,
    *,
    versions: tuple[str, ...],
    event_reference: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Map named Mitsuba films into the product dict ``paired_from_products`` expects."""
    products: dict[str, np.ndarray] = {}

    def center(name: str) -> dict:
        if rendered[name].get("distance_m") is None:
            raise ClosedLoopError("reason=distance_missing")
        return rendered[name]

    if "physical" in versions:
        if "polarization" in rendered:
            products["stokes"] = rendered["polarization"]["stokes"]
        if "rgb" in rendered:
            view = center("rgb")
            products.update(rgb=view["rgb"], itof_depth=view["distance_m"], itof_albedo=view["albedo"])
            if view.get("normals") is not None:
                products["itof_normals"] = view["normals"]
        if "itof" in rendered:
            key = "itof_phasor" if "power" in rendered["itof"] else "itof_samples"
            products[key] = rendered["itof"]
        if "stereo_left" in rendered:
            products["stereo_left"] = rendered["stereo_left"]["rgb"]
            products["stereo_right"] = rendered["stereo_right"]["rgb"]
            products["stereo_left_distance"] = rendered["stereo_left"].get("distance_m")
        if "events" in rendered:
            products["event_frame"] = rendered["events"]["intensity"]
    if "approximate" in versions:
        if "approximate_rgb" in rendered:
            view = center("approximate_rgb")
            products.update(
                approximate_rgb=view["rgb"], approximate_depth=view["distance_m"], approximate_albedo=view["albedo"]
            )
            if view.get("normals") is not None:
                products["approximate_normals"] = view["normals"]
        if "approximate_stereo_left" in rendered:
            products["approximate_stereo_left"] = rendered["approximate_stereo_left"]["rgb"]
            products["approximate_stereo_right"] = rendered["approximate_stereo_right"]["rgb"]
            products["approximate_stereo_left_distance"] = rendered["approximate_stereo_left"].get("distance_m")
        if "approximate_events" in rendered:
            products["approximate_event_frame"] = rendered["approximate_events"]["intensity"]
            if event_reference is not None:
                products["approximate_event_reference"] = event_reference
    return products


def _expose_rgb(session: SensorSession, packet: dict, products: dict, seconds: dict[str, float]) -> None:
    """Average the physical RGB and stereo frames over the exposure that ends at this snapshot (motion blur).

    Each earlier frame is a render of the interpolated pose at the session's spp, on the camera's own scene: a
    recorded Mitsuba graph replays one spp only, and a second spp on the same scene aborted Dr.Jit (2026-12-18).
    The blur therefore costs count - 1 renders per camera; the snapshot's own render is the exposure's last
    frame, and averaging count frames also lowers the render noise.
    """
    exposure_s = float(getattr(session, "rgb_exposure_s", 0.0))
    keys = [key for key in ("rgb", "stereo_left", "stereo_right") if key in products]
    if exposure_s <= 0.0 or not keys:
        return
    from sensor_sim.sensors.temporal import exposure_fractions, interpolate

    a = session._previous_exposure_packet
    session._previous_exposure_packet = freeze_packet(packet)
    if a is None:
        return
    fractions = exposure_fractions(packet["time_s"] - a["time_s"], exposure_s, session.rgb_exposure_subframes)
    if not fractions:
        return
    for key in keys:
        start = time.perf_counter()
        frames = [np.asarray(products[key], dtype=np.float64)]
        for fraction in fractions:
            p = interpolate(a, packet, fraction)
            offset = None
            if key != "rgb":
                left, right = _eye_offsets(p)
                offset = left if key == "stereo_left" else right
            frames.append(
                np.asarray(session.render(p, camera="rgb", spp=session.spp, offset=offset)["rgb"], dtype=np.float64)
            )
        products[key] = np.mean(frames, axis=0).astype(np.asarray(products[key]).dtype)
        seconds[key] = seconds.get(key, 0.0) + time.perf_counter() - start


def finalize_pair(
    session: SensorSession,
    packet: dict,
    rendered: dict,
    seconds: dict[str, float],
    *,
    versions: tuple[str, ...],
    sensors: tuple[str, ...] = ALL_SENSORS,
) -> dict:
    """Encode VisionSIM products and attach per-sensor clocks for one snapshot."""
    products: dict = products_from_rendered(rendered, versions=versions, event_reference=session._event_reference)
    products["indirect_itof"] = session.indirect_itof
    products["polarization_sensor"] = session.polarization_sensor
    products["event_response"] = session.event_response
    products["event_light_scale"] = float(getattr(session, "event_light_scale", 1.0))
    products["imu_model"] = getattr(session, "imu_model", "visionsim")
    products["approximate_render"] = getattr(session.render, "approximate_render", "matched")
    if "event_frame" in products and session.event_subframes != 1:
        from sensor_sim.sensors.methods import EVENT_MAX_LOG_STEP, EVENT_SUBFRAME_FLOOR, event_floor, event_log_level
        from sensor_sim.sensors.temporal import esim_subframes, interpolate

        start = time.perf_counter()
        a = session._previous_event_packet
        dt = 0.0 if a is None else packet["time_s"] - a["time_s"]
        if dt < 0:
            raise ValueError("non-increasing event clock")
        if a is not None and dt > 0 and session._previous_event_frame is not None:
            # The same snapshot measured again (dt 0) has nothing between its frames.

            def render(fraction: float) -> np.ndarray:
                p = interpolate(a, packet, fraction)
                return session.render(p, camera="intensity", spp=session.spp, offset=None)["intensity"]

            light = float(products["event_light_scale"])
            floor = event_floor(light)
            if session.event_subframes == 0:
                # Adaptive: halve the interval until no lit pixel's log level moves by half a threshold between frames.
                chosen, remaining = esim_subframes(
                    render,
                    lambda image: event_log_level(image, session.event_response, floor),
                    session._previous_event_frame,
                    products["event_frame"],
                    max_renders=session.event_subframes_max,
                    max_step=EVENT_MAX_LOG_STEP,
                    ignore_below=float(
                        np.asarray(
                            event_log_level(
                                np.full((1, 1), EVENT_SUBFRAME_FLOOR * light), session.event_response, floor
                            )
                        ).ravel()[0]
                    ),
                )
                event_line(
                    "event_subframes",
                    snapshot_id=packet["snapshot_id"],
                    rendered=len(chosen),
                    max_log_step=round(remaining, 4),
                    capped=int(remaining > EVENT_MAX_LOG_STEP),
                )
            else:
                fractions = [i / session.event_subframes for i in range(1, session.event_subframes)]
                chosen = [(fraction, render(fraction)) for fraction in fractions]
            products["subframes"] = [(image, a["time_s"] + dt * fraction) for fraction, image in chosen]
        session._previous_event_packet = freeze_packet(packet)
        session._previous_event_frame = products["event_frame"]
        seconds["events"] += time.perf_counter() - start
    products["rgb_exposure_ms"] = float(getattr(session, "rgb_exposure_s", 0.0)) * 1000.0
    _expose_rgb(session, packet, products, seconds)
    pair = paired_from_products(
        packet,
        products,
        itof=session.itof,
        events=session.events,
        imu_emulate=session.imu,
        luma_history=session.luma,
        versions=versions,
        camera=session.camera,
        sensors=sensors,
    )
    if pair["approximate"] is not None and "events" in pair["approximate"]:
        # Session state, not a measurement: each pixel's log level at its last event.
        session._event_reference = pair["approximate"]["events"].pop("reference")
    # Film grabs only — encode (IMU/taps/events) is added after these sums.
    render_s = sum(value for name, value in seconds.items() if not str(name).startswith("approximate_"))
    approximate_render_s = sum(value for name, value in seconds.items() if str(name).startswith("approximate_"))
    if "physical" in versions:
        seconds["imu"] = float(pair.get("physical_encode_s", 0.0))
    if "approximate" in versions:
        seconds["approximate_imu"] = float(pair.get("approximate_encode_s", 0.0))
    for version in versions:
        if session.extra_sensors:
            pair[version]["policy"]["extra"] = {
                name: sensor.measure(packet, version=version) for name, sensor in session.extra_sensors.items()
            }
    pair["sensor_seconds"] = seconds
    # Per-sensor encode seconds, kept apart from ``sensor_seconds`` so its sums stay film grabs.
    pair["encode_seconds"] = pair.get("encode_seconds", {"physical": {}, "approximate": {}})
    pair["render_seconds"] = render_s
    pair["approximate_seconds"] = approximate_render_s + pair.get("approximate_encode_s", 0.0)
    pair["physical_seconds"] = render_s + pair.get("physical_encode_s", 0.0)
    pair["shares_render"] = 0
    event_line(
        "sensor_clock",
        snapshot_id=packet["snapshot_id"],
        render_s=render_s,
        approximate_s=pair["approximate_seconds"],
        physical_s=pair["physical_seconds"],
        policy_in_clock=0,
        shares_render=0,
    )
    return pair
