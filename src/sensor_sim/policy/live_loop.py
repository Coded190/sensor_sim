"""SmolVLA commands Isaac. Mitsuba follows the arm. Polarization is not consumed.

Call chain for one control step:

    IsaacRoom.step
    pose_snapshot.build_snapshot_from_links
    mitsuba_step.apply_snapshot
    mitsuba_step.render_wrist
    polarization_image.polarization_panels
    smolvla_batch.build_batch
    PolicyProcess.infer          # predict_action_chunk, index 0
    IsaacRoom joint target

The warmup records the Mitsuba graph and loads the policy before this loop.
``observation_seconds`` starts when the physics step returns and stops when
the action returns. The 1.667 s figure is a reference, not a stop.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from sensor_sim.policy.polarization_video import policy_sheet
from sensor_sim.policy.scene_artifacts import CONTROL_CEILING_S, CONTROL_TICKS, CONTROL_WINDOW_S, GPU_LIMIT_MIB, REFERENCE_BUDGET_S
from sensor_sim.policy.smolvla_batch import build_batch
from sensor_sim.policy.step_log import StepLog
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, RobotModel

PHYSICS_DT = 1.0 / 120.0
CONTROL_DT = CONTROL_TICKS * PHYSICS_DT


def clip_joints(model: RobotModel, action: np.ndarray) -> np.ndarray:
    """Clip an unnormalized 6-vector into the URDF limits."""
    values = np.asarray(action, dtype=np.float64).reshape(-1)
    if values.shape != (len(CONTROLLED_JOINTS),):
        raise ValueError(f"reason=joint_width got={values.shape}")
    clipped = []
    for name, value in zip(CONTROLLED_JOINTS, values, strict=True):
        joint = model.joint(name)
        lower = value if joint.lower is None else joint.lower
        upper = value if joint.upper is None else joint.upper
        clipped.append(float(np.clip(value, lower, upper)))
    return np.asarray(clipped, dtype=np.float64)


def run_live(
    *,
    log: StepLog,
    model: RobotModel,
    spp: int,
    advance,
    grab,
    render,
    policy,
    command,
    gpu_used,
    sheet_dir: Path,
    control_window_s: float = CONTROL_WINDOW_S,
    control_ceiling_s: float = CONTROL_CEILING_S,
) -> dict:
    """Run until 30 s of control time, or the 45 s ceiling, or the first failed frame.

    ``advance(frame_index, command_or_None)`` steps Isaac and returns the
    measured joints, link matrices, T pose, and T delta. Frame 1 is called
    with ``command=None`` and must write the initial joints.

    ``grab(advanced)`` reads the two Isaac RGB frames and builds the snapshot.
    It runs inside ``observation_seconds``.

    ``render(snapshot, frame_index)`` returns ``stokes``, ``graph``, ``render_seconds``.
    ``policy(batch, polarization)`` returns the worker payload.
    ``command(clipped_joints)`` stores the target for the next ``read_frame``.
    """
    control_s = 0.0
    records = []
    reason = "control_window"
    frame_index = 0
    pending = None
    sheet_thread = None
    try:
        while control_s < control_window_s:
            if control_s >= control_ceiling_s:
                reason = "duration_ceiling"
                break
            frame_index += 1
            frame_dir = Path(sheet_dir) / "frames" / str(frame_index)
            frame_dir.mkdir(parents=True, exist_ok=True)
            physics_started = time.perf_counter()
            advanced = advance(frame_index, pending)
            physics_done = time.perf_counter()
            observation_started = physics_done
            observed = grab(advanced)
            snapshot = observed["snapshot"]
            stokes, graph, render_seconds = render(snapshot, frame_index, frame_dir)
            from sensor_sim.policy.polarization_image import polarization_panels

            panels = polarization_panels(stokes)
            # Wrist RGB is the Mitsuba review image: S0, scaled so its 99th
            # percentile is 1, then the sRGB transfer. The Isaac wrist frame
            # stays on the sheet and is not the model input.
            built = build_batch(
                room_rgb=observed["room_rgb"],
                wrist_rgb=panels["wrist"],
                joints=np.asarray([observed["joints"][name] for name in CONTROLLED_JOINTS], dtype=np.float32),
                panels=panels,
            )
            if built["polarization_in_batch"]:
                raise RuntimeError("reason=polarization_in_batch")
            sheet_thread = threading.Thread(
                target=_write_sheet,
                args=(frame_dir / "sheet.png", observed["room_rgb"], observed["wrist_rgb"], panels),
                daemon=True,
            )
            sheet_thread.start()
            policy_started = time.perf_counter()
            payload = policy(built["batch"], built["polarization"])
            policy_seconds = time.perf_counter() - policy_started
            if str(payload.get("policy_device", "")).lower().startswith("cpu"):
                raise RuntimeError("reason=policy_device")
            chunk = np.asarray(payload["action_chunk"], dtype=np.float64)
            if chunk.ndim != 2 or chunk.shape[0] != 50:
                raise RuntimeError(f"reason=policy_failed detail=chunk_shape {chunk.shape}")
            normalized = np.asarray(payload["action_normalized0"], dtype=np.float64).reshape(-1)
            unnormalized = np.asarray(payload["action_unnormalized0"], dtype=np.float64).reshape(-1)
            clipped = clip_joints(model, unnormalized[: len(CONTROLLED_JOINTS)])
            pending = {name: float(value) for name, value in zip(CONTROLLED_JOINTS, clipped, strict=True)}
            command(pending)
            observation_seconds = time.perf_counter() - observation_started
            if sheet_thread is not None:
                sheet_thread.join()
            control_s += CONTROL_DT
            t_xyz = [float(value) for value in np.asarray(snapshot["t_matrix"], dtype=np.float64)[:3, 3]]
            row = {
                "frame_index": frame_index,
                "control_seconds": control_s,
                "physics_ticks": CONTROL_TICKS,
                "physics_seconds": physics_done - physics_started,
                "joints_raw": [float(value) for value in normalized[: len(CONTROLLED_JOINTS)]],
                "joints_unnormalized": [float(value) for value in unnormalized[: len(CONTROLLED_JOINTS)]],
                "joints_clipped": [float(value) for value in clipped],
                "n_links_updated": int(observed["n_links_updated"]),
                "t_xyz": t_xyz,
                "t_delta_m": float(observed["t_delta_m"]),
                "graph": graph,
                "spp": int(spp),
                "render_seconds": float(render_seconds),
                "policy_seconds": float(policy_seconds),
                "observation_seconds": float(observation_seconds),
                "dolp_max": float(panels["dolp_max"]),
                "gpu_mem_mib": int(gpu_used()),
                "batch_keys": ",".join(built["batch_keys"]),
                "wrist_rgb_source": "mitsuba_review_s0",
                "polarization_in_batch": False,
                "policy_device": payload.get("policy_device"),
                "chunk_shape": list(chunk.shape),
            }
            records.append(row)
            logged = dict(row)
            index = logged.pop("frame_index")
            log.end("control_step", status="succeeded", reason="ok", duration_ms=observation_seconds * 1000.0, frame_index=index, **logged)
            print(
                f"event=control_step_reference frame_index={frame_index} "
                f"observation_seconds={observation_seconds:.4f} reference_s={REFERENCE_BUDGET_S:.4f}",
                flush=True,
            )
        else:
            reason = "control_window"
    except Exception as exc:
        reason = _failure_reason(exc)
        trace = traceback.format_exc()
        trace_path = Path(sheet_dir) / "frames" / str(max(frame_index, 1)) / "traceback.txt"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(trace, encoding="utf-8")
        log.end(
            "control_step",
            status="failed",
            reason=reason if reason in _KNOWN else "policy_failed",
            duration_ms=0.0,
            frame_index=frame_index,
            path=str(trace_path),
        )
        print(trace, flush=True)
    summary = _summary(records, reason, control_s)
    log.end(
        "run_stop",
        status="succeeded" if reason in {"control_window", "duration_ceiling"} else "failed",
        reason=_stop_reason(reason),
        duration_ms=0.0,
        n_frames=summary["n_frames"],
        control_seconds=summary["control_seconds"],
        median_observation_seconds=summary["median_observation_seconds"],
        p99_observation_seconds=summary["p99_observation_seconds"],
    )
    (Path(sheet_dir) / "timing.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


_KNOWN = {
    "gpu_mem",
    "policy_device",
    "policy_failed",
    "link_missing",
    "sheet_failed",
    "mitsuba_oom",
    "mitsuba_reload_failed",
    "stokes_nonfinite",
    "stokes_channel_count",
}


def _failure_reason(exc: Exception) -> str:
    text = str(exc)
    for code in _KNOWN:
        if f"reason={code}" in text:
            return code
    return "policy_failed"


def _stop_reason(reason: str) -> str:
    if reason in {"control_window", "duration_ceiling", "gpu_mem"}:
        return reason
    if reason in _KNOWN:
        return reason
    return "policy_failed"


def _summary(records: list[dict], reason: str, control_s: float) -> dict:
    values = [float(row["observation_seconds"]) for row in records]
    median = float(np.median(values)) if values else None
    p99 = float(np.percentile(values, 99)) if values else None
    return {
        "reason": reason,
        "n_frames": len(records),
        "control_seconds": control_s,
        "median_observation_seconds": median,
        "p50_observation_seconds": median,
        "p99_observation_seconds": p99,
        "reference_budget_s": REFERENCE_BUDGET_S,
        "reference_definition": "50 actions divided by 30 commands per second. A slow frame does not end the run.",
        "median_definition": "median of observation_seconds over every timed frame. The warmup is excluded.",
        "frames": records,
    }


def _write_sheet(path: Path, room_rgb, wrist_rgb, panels) -> None:
    from PIL import Image

    image = policy_sheet(room_rgb, wrist_rgb, panels, s_scale=float(panels["s_scale"]))
    Image.fromarray(image, mode="RGB").save(path)
