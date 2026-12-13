"""Turn rendered films into per-sensor measurements (physical and fast) and policy tensors.

Both stacks are measured from the same Isaac snapshot and the same wrist view."""

from __future__ import annotations

import copy
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np

from sensor_sim.envs.timing import CONTROL_TICKS, PHYSICS_DT
from sensor_sim.errors import ClosedLoopError
from sensor_sim.sensors.base import POLICY_IMAGE, POLICY_SENSORS, SENSOR_NAMES
from sensor_sim.sensors.emulated import (
    bin_event_packet,
    event_records,
    fast_events,
    imu_signal,
    pad_event_packet,
    phase_from_taps,
    stereo_offsets,
)
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES
from sensor_sim.sensors.polarization import linear_polarization, stokes_from_film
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


def release_sensors(measurements: dict, *, t_start: float, t_end: float) -> dict:
    """One observation when every required sensor shares the snapshot and the control interval."""
    if not measurements:
        event_line("sync_incomplete", missing="all")
        return {"observation": None, "reason": "sync_incomplete", "missing": "all"}
    snapshot = None
    missing = []
    for name in SENSOR_NAMES:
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

    A physical film that is all zeros is a failed render. A fast render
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


def _stamp_policy(measurements: dict, rgb: np.ndarray, *, allow_dark: bool = False) -> None:
    """Write the policy tensors. Fast and physical share each layout (see ``policy_inputs``).

    A missing RGB film stops the step.
    """
    from sensor_sim.sensors.policy_inputs import (
        events_input,
        itof_input_from_phase,
        itof_input_from_taps,
        polarization_input,
    )

    require_policy_rgb(rgb, allow_dark=allow_dark)
    stokes = measurements["polarization"]["stokes"]
    # Average Stokes over each policy pixel before the ratios, so DoLP is not biased by noise.
    polarization = polarization_input(_fit_map(np.stack([stokes[name] for name in ("s0", "s1", "s2")])))
    left = np.asarray(measurements["stereo"]["left_rgb"], dtype=np.float64)
    right = np.asarray(measurements["stereo"]["right_rgb"], dtype=np.float64)
    taps = measurements["itof"].get("taps")
    if taps is not None:
        itof = itof_input_from_taps(_fit_map(taps))
    else:
        itof = itof_input_from_phase(_fit_map(measurements["itof"]["phase"])[0])
    positive = measurements["events"].get("positive")
    negative = measurements["events"].get("negative")
    if positive is not None and negative is not None:
        event = events_input(_fit_map(positive)[0], _fit_map(negative)[0])
    else:
        event = np.zeros((2, POLICY_IMAGE, POLICY_IMAGE), dtype=np.float32)
    packet = pad_event_packet(measurements["events"].get("packet", np.zeros((0, 4))))
    images = {
        "rgb": _fit_chw(rgb),
        "polarization": polarization,
        "stereo": _fit_chw(left),
        "itof": itof,
        "events": event,
    }
    require_policy_rgb(images["rgb"], allow_dark=allow_dark)
    measurements["policy"] = {
        "images": images,
        "stereo_right": _fit_chw(right),
        "event_packet": packet,
        "imu": np.asarray(measurements["imu"]["imu"], dtype=np.float32).reshape(6),
    }
    event_line(
        "policy_observation",
        snapshot_id=measurements["polarization"]["snapshot_id"],
        rgb_max=float(np.max(images["rgb"])),
        sensors=",".join(POLICY_SENSORS),
        imu_norm=float(np.linalg.norm(measurements["policy"]["imu"])),
        itof_channels=int(itof.shape[0]),
        event_packet=int(packet.shape[1]),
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


def _stereo_origins(packet: dict) -> tuple[np.ndarray, np.ndarray]:
    """World position of each eye: the RGB lens plus the shift ``grab_jobs`` renders with."""
    lens = np.asarray(packet["mitsuba_snapshot"]["wrist_camera"]["origin_m"], dtype=np.float64)
    left, right = stereo_offsets(packet["hand_pose"])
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
    """``grab_jobs`` name -> (version, sensor, render part). ``fast_stereo_left`` -> fast, stereo, render_left."""
    version = "fast" if name.startswith("fast_") else "physical"
    base = name[len("fast_") :] if version == "fast" else name
    if base.startswith("stereo_"):
        return version, "stereo", f"render_{base.split('_', 1)[1]}"
    return version, base, "render"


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
) -> dict:
    """Physical sensors. RGB is a render read through ``camera``; polarization is the Stokes
    render; iToF reads depth and albedo from the RGB render; stereo has its own renders,
    read through ``camera``; events have their own render.

    ``camera(image, physics_step, eye)`` is the camera noise model (``CameraNoise``).
    Without it RGB and stereo stay clean renders and their definitions drop ``_noisy``.
    ``clock``, when given, receives the encode seconds of each sensor (and ``pack``,
    the resize into policy tensors).
    """
    del luma_history
    from sensor_sim.sensors.methods import EVENT_DN_PER_RADIANCE, PHYSICAL

    film = _product(products, "stokes")
    rgb = np.asarray(_product(products, "rgb"), dtype=np.float64)
    left_rgb = _product(products, "stereo_left")
    right_rgb = _product(products, "stereo_right")
    depth = _product(products, "itof_depth")
    albedo = _product(products, "itof_albedo")
    frame = _product(products, "event_frame")
    _t_start, t_end, common = _interval(packet)
    if itof is None or events is None or imu_emulate is None:
        raise ClosedLoopError("reason=visionsim_missing")
    rgb_definition, stereo_definition, itof_definition = PHYSICAL["rgb"], PHYSICAL["stereo"], PHYSICAL["itof"]
    if camera is not None:
        with _stage(clock, "physical", "camera_noise"):
            step = int(packet["physics_step"])
            rgb = np.asarray(camera(rgb, step, "rgb"), dtype=np.float64)
            left_rgb = camera(left_rgb, step, "left")
            right_rgb = camera(right_rgb, step, "right")
    else:
        rgb_definition = rgb_definition.removesuffix("_noisy")
        stereo_definition = stereo_definition.removesuffix("_noisy")
        itof_definition = itof_definition.removesuffix("_noisy")
    with _stage(clock, "physical", "polarization"):
        stokes = stokes_from_film(film, CHANNEL_NAMES)
        dolp, aolp = linear_polarization(stokes)
    with _stage(clock, "physical", "itof"):
        taps = itof(depth, albedo)
        if camera is not None:
            taps = camera.itof(taps, int(packet["physics_step"]))
    with _stage(clock, "physical", "events"):
        # v2e reads intensity on a 0-255 scale; see EVENT_DN_PER_RADIANCE.
        packet_rows = event_records([np.asarray(frame) * EVENT_DN_PER_RADIANCE], [t_end], events)
        positive, negative, timestamp = bin_event_packet(packet_rows, int(frame.shape[0]), int(frame.shape[1]))
    with _stage(clock, "physical", "imu"):
        dt = float(packet.get("pose_dt", PHYSICS_DT))
        imu = imu_signal(packet["pose_history"], dt, physical=True, emulate=imu_emulate)
    with _stage(clock, "physical", "stereo"):
        left_origin, right_origin = _stereo_origins(packet)

    def item(payload: dict) -> dict:
        return {**common, **payload}

    phase = phase_from_taps(taps)
    measurements = {
        "polarization": item({"stokes": stokes, "dolp": dolp, "aolp": aolp, "definition": PHYSICAL["polarization"]}),
        "stereo": item(
            {
                "left_rgb": left_rgb,
                "right_rgb": right_rgb,
                "left_origin": left_origin,
                "right_origin": right_origin,
                "definition": stereo_definition,
            }
        ),
        "itof": item(
            {
                "taps": taps,
                "depth_m": depth,
                "phase": phase,
                "decoded_depth_m": phase * ITOF_RANGE_M,
                "definition": itof_definition,
            }
        ),
        "events": item(
            {
                "packet": packet_rows,
                "events_xy_tp": np.stack([positive, negative], axis=0),
                "positive": positive,
                "negative": negative,
                "timestamp": timestamp,
                "definition": PHYSICAL["events"],
            }
        ),
        "imu": item({"imu": imu, "definition": PHYSICAL["imu"]}),
    }
    with _stage(clock, "physical", "pack", "resize"):
        _stamp_policy(measurements, rgb)
    event_line(
        "sensor_measure",
        source="independent",
        snapshot_id=packet["snapshot_id"],
        rgb=rgb_definition,
        polarization="mitsuba_stokes",
        stereo=stereo_definition,
        itof="visionsim.emulate.itof.simulation.simulate_measurements",
        events="visionsim.emulate.dvs.v2e.emulator.EventEmulator.generate_events",
        imu="visionsim.emulate.imu.emulate_imu",
        event_rows=int(packet_rows.shape[0]),
        tap_shape=",".join(str(value) for value in taps.shape),
    )
    return measurements


def wrist_view(packet: dict) -> dict:
    """The wrist camera of this physics step. Fast and physical must share it."""
    camera = packet["mitsuba_snapshot"]["wrist_camera"]
    return {
        "snapshot_id": str(packet["snapshot_id"]),
        "physics_step": int(packet["physics_step"]),
        "camera_origin_m": [float(value) for value in camera["origin_m"]],
        "camera_target_m": [float(value) for value in camera["target_m"]],
    }


def require_same_view(fast: dict, physical: dict) -> None:
    """Refuse a pair whose cameras or physics steps differ."""
    left, right = fast["view"], physical["view"]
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


def fast_from_products(packet: dict, products: dict, luma_history: list, clock: dict | None = None) -> dict:
    """Cheaper simulator of each sensor. One centre render serves RGB, polarization, and iToF."""
    del luma_history
    from sensor_sim.sensors.methods import FAST, homodyne_phase, quantize
    from sensor_sim.sensors.polarization import fresnel_diffuse_stokes

    rgb = _product(products, "fast_rgb")
    normals = _product(products, "fast_normals")
    left_rgb = _product(products, "fast_stereo_left")
    right_rgb = _product(products, "fast_stereo_right")
    depth = _product(products, "fast_depth")
    current = _product(products, "fast_event_frame")
    previous = products.get("fast_event_prev")
    if previous is None:
        previous = current
    with _stage(clock, "fast", "polarization"):
        coarse = fresnel_diffuse_stokes(rgb, normals, packet["mitsuba_snapshot"]["wrist_camera"])
        dolp, aolp = linear_polarization(coarse)
    with _stage(clock, "fast", "events"):
        counts = fast_events(previous, current)
    with _stage(clock, "fast", "imu"):
        dt = float(packet.get("pose_dt", CONTROL_TICKS * PHYSICS_DT))
        signal = quantize(imu_signal(packet["pose_history"], dt, physical=False, emulate=None))
    with _stage(clock, "fast", "itof"):
        phase = homodyne_phase(depth)
    _t_start, _t_end, common = _interval(packet)
    with _stage(clock, "fast", "stereo"):
        left_origin, right_origin = _stereo_origins(packet)

    def item(payload: dict) -> dict:
        return {**common, **payload}

    measurements = {
        "polarization": item({"stokes": coarse, "dolp": dolp, "aolp": aolp, "definition": FAST["polarization"]}),
        "stereo": item(
            {
                "left_rgb": left_rgb,
                "right_rgb": right_rgb,
                "left_origin": left_origin,
                "right_origin": right_origin,
                "definition": FAST["stereo"],
            }
        ),
        "itof": item({"taps": None, "depth_m": depth, "phase": phase, "definition": FAST["itof"]}),
        "events": item(
            {
                "packet": np.zeros((0, 4), dtype=np.float64),
                "events_xy_tp": counts,
                "positive": counts[0],
                "negative": counts[1],
                "timestamp": np.zeros_like(counts[0]),
                "definition": FAST["events"],
            }
        ),
        "imu": item({"imu": signal, "definition": FAST["imu"]}),
    }
    with _stage(clock, "fast", "pack", "resize"):
        _stamp_policy(measurements, rgb, allow_dark=True)
    return measurements


def measurement_gaps(fast: dict, physical: dict) -> dict:
    """Same-view gaps. These numbers are not a sim-to-real score."""
    from sensor_sim.sensors.polarization import polarization_mae

    stokes_mae, stokes_count = polarization_mae(fast["polarization"]["stokes"], physical["polarization"]["stokes"])
    physical_pair = np.abs(
        np.asarray(physical["stereo"]["left_rgb"], dtype=np.float64)
        - np.asarray(physical["stereo"]["right_rgb"], dtype=np.float64)
    )
    fast_pair = np.abs(
        np.asarray(fast["stereo"]["left_rgb"], dtype=np.float64)
        - np.asarray(fast["stereo"]["right_rgb"], dtype=np.float64)
    )
    phase = np.asarray(physical["itof"]["phase"], dtype=np.float64) - np.asarray(
        fast["itof"]["phase"], dtype=np.float64
    )
    event_count = np.abs(np.asarray(physical["events"]["positive"]) - np.asarray(fast["events"]["positive"]))
    event_count = event_count + np.abs(
        np.asarray(physical["events"]["negative"]) - np.asarray(fast["events"]["negative"])
    )
    imu = np.asarray(physical["imu"]["imu"], dtype=np.float64) - np.asarray(fast["imu"]["imu"], dtype=np.float64)
    return {
        "stokes_mae": None if stokes_count == 0 else float(stokes_mae),
        "disparity_mae": float(np.mean(np.abs(physical_pair - fast_pair))),
        "phase_mae": float(np.mean(np.abs(phase))),
        "event_count_l1": float(np.sum(event_count)),
        "event_packet_l1": float(
            abs(
                int(np.asarray(physical["events"]["packet"]).shape[0])
                - int(np.asarray(fast["events"]["packet"]).shape[0])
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
    versions: tuple[str, ...] = ("fast", "physical"),
    camera=None,
) -> dict:
    """One Isaac state. Fast and physical are separate simulator calls of that state."""
    view = wrist_view(packet)
    left_origin, right_origin = _stereo_origins(packet)
    view["stereo_left_origin_m"] = [float(value) for value in left_origin]
    view["stereo_right_origin_m"] = [float(value) for value in right_origin]
    view["stereo_baseline_m"] = float(np.linalg.norm(right_origin - left_origin))
    physical = None
    fast = None
    physical_encode_s = 0.0
    fast_encode_s = 0.0
    physical_clock: dict[str, float] = {}
    fast_clock: dict[str, float] = {}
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
        )
        physical_encode_s = time.perf_counter() - started
        physical["view"] = view
    if "fast" in versions:
        started = time.perf_counter()
        fast = fast_from_products(packet, products, luma_history, clock=fast_clock)
        fast_encode_s = time.perf_counter() - started
        fast["view"] = view
    gaps = None
    if fast is not None and physical is not None:
        require_same_view(fast, physical)
        with span("compare", "gaps"):
            gaps = measurement_gaps(fast, physical)
    return {
        "fast": fast,
        "physical": physical,
        "view": view,
        "gaps": gaps,
        "fast_encode_s": fast_encode_s,
        "physical_encode_s": physical_encode_s,
        "encode_seconds": {"physical": physical_clock, "fast": fast_clock},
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


def grab_jobs(packet: dict, *, spp: int, versions: tuple[str, ...]) -> list[tuple[str, str, int, np.ndarray | None]]:
    """Ordered Mitsuba grabs for one frozen snapshot. Physical then fast.

    Both versions render at ``spp``, so they differ in the sensor model and not in render noise.
    Until 2026-12-13 the fast renders had 1 spp.

    Fast cameras carry a ``fast_`` prefix so the renderer uses its fast scene
    (with the normals AOV) by name: choosing by spp sent fast renders to the
    physical scene whenever the physical spp was 1, as in the smoke config.

    Each render is made once. ``rgb`` is the centre view's plain render: RGB reads
    its colour and iToF its depth and albedo. ``fast_rgb`` also feeds fast
    polarization (normals) and fast iToF (depth). Events keep their own render
    because its seed is fixed: new Monte Carlo noise per frame would fire as events.
    """
    left, right = stereo_offsets(packet["hand_pose"])
    jobs: list[tuple[str, str, int, np.ndarray | None]] = []
    if "physical" in versions:
        jobs.extend(
            [
                ("polarization", "polarization", int(spp), None),
                ("rgb", "rgb", int(spp), None),
                ("stereo_left", "rgb", int(spp), left),
                ("stereo_right", "rgb", int(spp), right),
                ("events", "intensity", int(spp), None),
            ]
        )
    if "fast" in versions:
        jobs.extend(
            [
                ("fast_rgb", "fast_rgb", int(spp), None),
                ("fast_stereo_left", "fast_rgb", int(spp), left),
                ("fast_stereo_right", "fast_rgb", int(spp), right),
                ("fast_events", "fast_intensity", int(spp), None),
            ]
        )
    return jobs


def products_from_rendered(
    rendered: dict,
    *,
    versions: tuple[str, ...],
    event_prev: np.ndarray | None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Map named Mitsuba films into the product dict ``paired_from_products`` expects."""
    products: dict[str, np.ndarray] = {}
    next_prev = event_prev
    if "physical" in versions:
        products["stokes"] = rendered["polarization"]["stokes"]
        products["rgb"] = rendered["rgb"]["rgb"]
        products["stereo_left"] = rendered["stereo_left"]["rgb"]
        products["stereo_right"] = rendered["stereo_right"]["rgb"]
        if rendered["rgb"].get("distance_m") is None:
            raise ClosedLoopError("reason=distance_missing")
        products["itof_depth"] = rendered["rgb"]["distance_m"]
        products["itof_albedo"] = rendered["rgb"]["albedo"]
        products["event_frame"] = rendered["events"]["intensity"]
    if "fast" in versions:
        products["fast_rgb"] = rendered["fast_rgb"]["rgb"]
        products["fast_normals"] = rendered["fast_rgb"].get("normals")
        products["fast_stereo_left"] = rendered["fast_stereo_left"]["rgb"]
        products["fast_stereo_right"] = rendered["fast_stereo_right"]["rgb"]
        if rendered["fast_rgb"].get("distance_m") is None:
            raise ClosedLoopError("reason=distance_missing")
        products["fast_depth"] = rendered["fast_rgb"]["distance_m"]
        products["fast_event_frame"] = rendered["fast_events"]["intensity"]
        products["fast_event_prev"] = event_prev if event_prev is not None else products["fast_event_frame"]
        next_prev = np.asarray(products["fast_event_frame"])
    return products, next_prev


def finalize_pair(
    session: SensorSession,
    packet: dict,
    rendered: dict,
    seconds: dict[str, float],
    *,
    versions: tuple[str, ...],
) -> dict:
    """Encode VisionSIM products and attach per-sensor clocks for one snapshot."""
    products, session._event_prev = products_from_rendered(rendered, versions=versions, event_prev=session._event_prev)
    pair = paired_from_products(
        packet,
        products,
        itof=session.itof,
        events=session.events,
        imu_emulate=session.imu,
        luma_history=session.luma,
        versions=versions,
        camera=session.camera,
    )
    # Film grabs only — encode (IMU/taps/events) is added after these sums.
    render_s = sum(value for name, value in seconds.items() if not str(name).startswith("fast_"))
    fast_render_s = sum(value for name, value in seconds.items() if str(name).startswith("fast_"))
    if "physical" in versions:
        seconds["imu"] = float(pair.get("physical_encode_s", 0.0))
    if "fast" in versions:
        seconds["fast_imu"] = float(pair.get("fast_encode_s", 0.0))
    for version in versions:
        if session.extra_sensors:
            pair[version]["policy"]["extra"] = {
                name: sensor.measure(packet, version=version) for name, sensor in session.extra_sensors.items()
            }
    pair["sensor_seconds"] = seconds
    # Per-sensor encode seconds, kept apart from ``sensor_seconds`` so its sums stay film grabs.
    pair["encode_seconds"] = pair.get("encode_seconds", {"physical": {}, "fast": {}})
    pair["render_seconds"] = render_s
    pair["fast_seconds"] = fast_render_s + pair.get("fast_encode_s", 0.0)
    pair["physical_seconds"] = render_s + pair.get("physical_encode_s", 0.0)
    pair["shares_render"] = 0
    event_line(
        "sensor_clock",
        snapshot_id=packet["snapshot_id"],
        render_s=render_s,
        fast_s=pair["fast_seconds"],
        physical_s=pair["physical_seconds"],
        policy_in_clock=0,
        shares_render=0,
    )
    return pair
