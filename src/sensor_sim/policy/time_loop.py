"""Eight sensor frames. Each step is logged and its file is written before the next step.

``observation_seconds`` starts when the physics step has finished and stops
when the joint observation is returned. The median uses frames 2 through 8.
Frame 1 is startup.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sensor_sim.policy.mitsuba_step import MitsubaStepError, apply_snapshot, render_wrist
from sensor_sim.policy.observation_sync import release
from sensor_sim.policy.polarization_image import EXPOSURE_STOPS, LINEAR_SCALE, polarization_panels
from sensor_sim.policy.polarization_video import PolarizationVideoError, composite_frame
from sensor_sim.policy.pose_snapshot import FRAME_COUNT, build_snapshot, write_snapshot
from sensor_sim.policy.step_log import REASONS, StepLog
from sensor_sim.scene_gen.robot_kinematics import RobotModel

BUDGET_S = 50.0 / 30.0
SPP_LADDER = (16, 4, 1)


def gpu_used_mib() -> int:
    """Memory used on GPU 0, from ``nvidia-smi``. ``-1`` when the query fails."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return -1
    if completed.returncode != 0 or not completed.stdout.strip():
        return -1
    return int(float(completed.stdout.strip().splitlines()[0].split()[0]))


def run_frames(
    *,
    log: StepLog,
    model: RobotModel,
    scene: dict,
    spp: int,
    seed: int,
    room_rgb,
    physics_step,
    link_names: list[str],
) -> dict:
    """Run frames 1 through 8 at one sample count. Stop on the first failed step.

    ``room_rgb(frame_index, snapshot)`` returns the Isaac RGB array.
    ``physics_step(frame_index)`` advances Isaac and returns the step index.
    """
    from sensor_sim.policy.mitsuba_step import ensure_dynamic

    composites = []
    records = []
    loaded = False
    for frame_index in range(1, FRAME_COUNT + 1):
        frame_dir = log.run_dir / "frames" / str(frame_index)
        frame_dir.mkdir(parents=True, exist_ok=True)
        step_index = _physics(log, physics_step, frame_index)
        if step_index is None:
            break
        started = time.perf_counter()
        room = _room(log, room_rgb, frame_index, frame_dir)
        if room is None:
            break
        rgb, room_rgb_seconds = room
        snapshot = _snapshot(log, model, frame_index, physics_step_index=step_index, frame_dir=frame_dir)
        if snapshot is None:
            break
        if not _reload(log, scene, snapshot, frame_index):
            break
        if not loaded:
            if not _load(log, scene, link_names, ensure_dynamic):
                break
            loaded = True
        wrist = _wrist(log, scene, frame_dir / "wrist_stokes.exr", spp, seed + frame_index, frame_index)
        if wrist is None:
            break
        stokes, mitsuba_step_seconds = wrist
        panels = _panels(log, stokes, frame_dir, frame_index)
        if panels is None:
            break
        wrist_ready = time.perf_counter()
        room_ready = started
        result = _sync(
            log,
            snapshot,
            rgb,
            panels,
            room_ready,
            wrist_ready,
            frame_index,
            started,
            room_rgb_seconds,
            mitsuba_step_seconds,
        )
        if result is None:
            break
        composite = _video_frame(log, rgb, panels, frame_dir / "composite.png", frame_index)
        if composite is None:
            break
        composites.append(composite)
        records.append(
            {
                "frame_index": frame_index,
                "observation_seconds": result["observation_seconds"],
                "room_rgb_seconds": room_rgb_seconds,
                "mitsuba_step_seconds": mitsuba_step_seconds,
                "capture_gap_s": result["capture_gap_s"],
                "release_skew_s": result["release_skew_s"],
                "snapshot_id": snapshot["snapshot_id"],
            }
        )
    else:
        _finish_video(log, composites, records, spp)
    return _timing(records, spp, log.run_dir)


def median_observation_seconds(records: list[dict]) -> float | None:
    """Median of frames 2 through 8. Frame 1 is excluded."""
    values = [float(row["observation_seconds"]) for row in records if int(row["frame_index"]) >= 2]
    if len(values) != FRAME_COUNT - 1:
        return None
    return float(np.median(values))


def _timing(records: list[dict], spp: int, run_dir: Path) -> dict:
    median = median_observation_seconds(records)
    report = {
        "spp": int(spp),
        "budget_s": BUDGET_S,
        "budget_definition": "50 actions per synchronous SmolVLA call divided by 30 control commands per second",
        "median_definition": "median of observation_seconds over frame_index 2 through 8. Frame 1 is startup and is excluded.",
        "observation_seconds_definition": "wall clock from the end of the physics step to the joint observation return",
        "median_observation_seconds": median,
        "within_budget": bool(median is not None and median <= BUDGET_S),
        "frames": records,
        "playback_fps": 2,
        "playback_fps_definition": "video playback rate, not the capture rate",
    }
    (run_dir / "timing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _physics(log: StepLog, physics_step, frame_index: int) -> int | None:
    log.start("isaac_physics", frame_index=frame_index)
    clock = time.perf_counter()
    try:
        step_index = int(physics_step(frame_index))
    except Exception as exc:
        log.end("isaac_physics", status="failed", reason="room_rgb_timeout", duration_ms=_ms(clock), frame_index=frame_index, path=str(exc))
        return None
    log.end("isaac_physics", status="succeeded", reason="ok", duration_ms=_ms(clock), frame_index=frame_index)
    return step_index


def _room(log: StepLog, room_rgb, frame_index: int, frame_dir: Path):
    log.start("isaac_room_rgb", frame_index=frame_index)
    clock = time.perf_counter()
    try:
        image = np.asarray(room_rgb(frame_index))
    except TimeoutError as exc:
        log.end("isaac_room_rgb", status="timed_out", reason="room_rgb_timeout", duration_ms=_ms(clock), frame_index=frame_index, path=str(exc))
        return None
    except Exception as exc:
        log.end("isaac_room_rgb", status="failed", reason="room_rgb_shape", duration_ms=_ms(clock), frame_index=frame_index, path=str(exc))
        return None
    if image.ndim != 3 or image.shape[-1] < 3:
        log.end("isaac_room_rgb", status="failed", reason="room_rgb_shape", duration_ms=_ms(clock), frame_index=frame_index, path=str(image.shape))
        return None
    rgb = image[:, :, :3]
    path = frame_dir / "room_rgb.png"
    _save_color(path, rgb)
    meta = {
        "shape": list(rgb.shape),
        "dtype": str(rgb.dtype),
        "mean_rgb": [float(value) for value in np.mean(rgb.astype(np.float64), axis=(0, 1))],
        "mean_rgb_definition": "arithmetic mean of each channel over every pixel",
    }
    (frame_dir / "room_rgb.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    duration_s = (time.perf_counter() - clock)
    log.end("isaac_room_rgb", status="succeeded", reason="ok", duration_ms=duration_s * 1000.0, frame_index=frame_index, path=str(path))
    return rgb, duration_s


def _snapshot(log: StepLog, model: RobotModel, frame_index: int, *, physics_step_index: int, frame_dir: Path):
    log.start("pose_snapshot", frame_index=frame_index)
    clock = time.perf_counter()
    try:
        snapshot = build_snapshot(model, frame_index, physics_step=physics_step_index)
    except Exception as exc:
        log.end("pose_snapshot", status="failed", reason="snapshot_missing_field", duration_ms=_ms(clock), frame_index=frame_index, path=str(exc))
        return None
    path = frame_dir / "snapshot.json"
    write_snapshot(path, snapshot)
    log.end("pose_snapshot", status="succeeded", reason="ok", duration_ms=_ms(clock), frame_index=frame_index, path=str(path))
    return snapshot


def _load(log: StepLog, scene: dict, link_names: list[str], ensure_dynamic) -> bool:
    log.start("mitsuba_load", gpu_used_mib=gpu_used_mib())
    clock = time.perf_counter()
    try:
        ensure_dynamic(scene, link_names)
        if scene.get("type") == "scene":
            from sensor_sim.policy.mitsuba_step import load_bound_scene

            load_bound_scene(scene)
    except Exception as exc:
        reason = _reason(exc, "mitsuba_load_failed")
        log.end("mitsuba_load", status="failed", reason=reason, duration_ms=_ms(clock), gpu_used_mib=gpu_used_mib(), path=str(exc))
        return False
    log.end(
        "mitsuba_load",
        status="succeeded",
        reason="ok",
        duration_ms=_ms(clock),
        gpu_used_mib=gpu_used_mib(),
        usd_reread=False,
        ply_rewritten=False,
    )
    return True


def _reload(log: StepLog, scene: dict, snapshot: dict, frame_index: int) -> bool:
    log.start("mitsuba_reload", frame_index=frame_index, gpu_used_mib=gpu_used_mib())
    clock = time.perf_counter()
    try:
        flags = apply_snapshot(scene, snapshot)
    except Exception as exc:
        log.end(
            "mitsuba_reload",
            status="failed",
            reason=_reason(exc, "mitsuba_reload_failed"),
            duration_ms=_ms(clock),
            frame_index=frame_index,
            gpu_used_mib=gpu_used_mib(),
            path=str(exc),
        )
        return False
    log.end(
        "mitsuba_reload",
        status="succeeded",
        reason="ok",
        duration_ms=_ms(clock),
        frame_index=frame_index,
        gpu_used_mib=gpu_used_mib(),
        usd_reread=flags["usd_reread"],
        ply_rewritten=flags["ply_rewritten"],
        scene_reloaded=flags.get("scene_reloaded", False),
    )
    return True


def _wrist(log: StepLog, scene: dict, exr_path: Path, spp: int, seed: int, frame_index: int):
    log.start("mitsuba_wrist", frame_index=frame_index, spp=spp, gpu_used_mib=gpu_used_mib())
    clock = time.perf_counter()
    try:
        image = render_wrist(scene, exr_path, spp, seed)
    except Exception as exc:
        log.end(
            "mitsuba_wrist",
            status="failed",
            reason=_reason(exc, "mitsuba_reload_failed"),
            duration_ms=_ms(clock),
            frame_index=frame_index,
            spp=spp,
            gpu_used_mib=gpu_used_mib(),
            path=str(exc),
        )
        return None
    log.end(
        "mitsuba_wrist",
        status="succeeded",
        reason="ok",
        duration_ms=_ms(clock),
        frame_index=frame_index,
        spp=spp,
        gpu_used_mib=gpu_used_mib(),
        path=str(exr_path),
        usd_reread=False,
        ply_rewritten=False,
    )
    return image, (time.perf_counter() - clock)


def _panels(log: StepLog, stokes: np.ndarray, frame_dir: Path, frame_index: int):
    log.start("polarization_panels", frame_index=frame_index)
    clock = time.perf_counter()
    try:
        panels = polarization_panels(stokes)
        _write_panels(frame_dir, panels)
    except Exception as exc:
        log.end(
            "polarization_panels",
            status="failed",
            reason=_reason(exc, "panel_shape"),
            duration_ms=_ms(clock),
            frame_index=frame_index,
            path=str(exc),
        )
        return None
    meta = {
        "dolp_min": panels["dolp_min"],
        "dolp_max": panels["dolp_max"],
        "dolp_definition": "sqrt(S1^2 + S2^2) / S0 when S0 > 1e-4, else 0. S0, S1, S2 are the mean of the R, G, and B copies.",
        "aolp_gated_count": panels["aolp_gated_count"],
        "aolp_definition": "0.5 * atan2(S2, S1), stored as 0 when DoLP < 0.05 or S0 <= 1e-4",
        "s_scale": panels["s_scale"],
        "s_scale_definition": "99th percentile of |S1|, |S2|, and |S3| on this frame, floored at 1e-4",
        "review_p99": panels["review_p99"],
        "review_scale": panels["review_scale"],
        "review_definition": "review_p99 is the 99th percentile of the per-pixel mean of S0.R, S0.G, and S0.B. review_scale is 1/review_p99 when that value is positive, else 1. The wrist PNG is the IEC sRGB transfer of S0 times review_scale. The EXR is not scaled.",
        "exposure_stops": EXPOSURE_STOPS,
        "linear_scale": LINEAR_SCALE,
        "stokes_frame": panels["stokes_frame"],
    }
    (frame_dir / "panels.json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    log.end("polarization_panels", status="succeeded", reason="ok", duration_ms=_ms(clock), frame_index=frame_index, path=str(frame_dir / "panels.json"))
    return panels


def _sync(log, snapshot, rgb, panels, room_ready, wrist_ready, frame_index, observation_start, room_rgb_seconds, mitsuba_step_seconds):
    log.start("observation_sync", frame_index=frame_index)
    clock = time.perf_counter()
    result = release(
        snapshot_id=snapshot["snapshot_id"],
        physics_step=snapshot["physics_step"],
        time_s=snapshot["time_s"],
        room_rgb=rgb,
        panels=panels,
        room_ready_s=room_ready,
        wrist_ready_s=wrist_ready,
    )
    if result["observation"] is None:
        log.end(
            "observation_sync",
            status="failed",
            reason="sync_incomplete",
            duration_ms=_ms(clock),
            frame_index=frame_index,
            missing=result["missing"],
        )
        return None
    observation_seconds = time.perf_counter() - observation_start
    result["observation_seconds"] = observation_seconds
    result["room_rgb_seconds"] = room_rgb_seconds
    result["mitsuba_step_seconds"] = mitsuba_step_seconds
    log.end(
        "observation_sync",
        status="succeeded",
        reason="ok",
        duration_ms=_ms(clock),
        frame_index=frame_index,
        capture_gap_s=round(result["capture_gap_s"], 6),
        release_skew_s=result["release_skew_s"],
    )
    return result


def _video_frame(log, rgb, panels, path: Path, frame_index: int):
    log.start("video_frame", frame_index=frame_index)
    clock = time.perf_counter()
    try:
        image = composite_frame(rgb, panels, s_scale=float(panels["s_scale"]))
        Image.fromarray(image, mode="RGB").save(path)
    except Exception as exc:
        log.end("video_frame", status="failed", reason="video_encode_failed", duration_ms=_ms(clock), frame_index=frame_index, path=str(exc))
        return None
    log.end("video_frame", status="succeeded", reason="ok", duration_ms=_ms(clock), frame_index=frame_index, path=str(path))
    return image


def _finish_video(log: StepLog, composites: list[np.ndarray], records: list[dict], spp: int) -> None:
    from sensor_sim.policy.polarization_video import write_mp4

    log.start("run_end", spp=spp)
    clock = time.perf_counter()
    path = log.run_dir / "wrist_room_polarization.mp4"
    try:
        write_mp4(composites, path, fps=2)
    except PolarizationVideoError as exc:
        log.end("run_end", status="failed", reason="video_encode_failed", duration_ms=_ms(clock), spp=spp, path=str(exc))
        return
    median = median_observation_seconds(records)
    log.end("run_end", status="succeeded", reason="ok", duration_ms=_ms(clock), spp=spp, path=str(path), capture_gap_s=median)


def _write_panels(frame_dir: Path, panels: dict) -> None:
    _save_color(frame_dir / "wrist_rgb.png", panels["wrist"])
    keep = panels["wrist_aolp_keep"]
    scale = float(panels["s_scale"])
    for name, filename in (
        ("wrist_dolp", "dolp.png"),
        ("wrist_aolp", "aolp.png"),
        ("wrist_s1", "s1.png"),
        ("wrist_s2", "s2.png"),
        ("wrist_s3", "s3.png"),
    ):
        gray = display_u8(name, panels[name], s_scale=scale, aolp_keep=keep)
        Image.fromarray(gray, mode="L").save(frame_dir / filename)


def display_u8(panel: str, values: np.ndarray, *, s_scale: float, aolp_keep: np.ndarray) -> np.ndarray:
    from sensor_sim.policy.polarization_image import display_gray

    gray = display_gray(panel, values, s_scale=s_scale, aolp_keep=aolp_keep)
    return (np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8)


def _save_color(path: Path, image: np.ndarray) -> None:
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = (np.clip(array.astype(np.float64), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(array[:, :, :3], mode="RGB").save(path)


def _reason(exc: Exception, default: str) -> str:
    text = str(exc)
    for code in REASONS:
        if f"reason={code}" in text:
            return code
    if isinstance(exc, MitsubaStepError):
        return default
    return default


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0
