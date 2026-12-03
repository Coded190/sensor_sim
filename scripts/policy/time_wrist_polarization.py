"""Time the room RGB grab and the wrist Stokes render, then write the video.

Call chain: this script, Isaac room RGB and ``pose_snapshot``, ``mitsuba_step``,
``polarization_image``, ``observation_sync``, ``polarization_video``.

``--isaac`` is the live loop. SmolVLA is told ``Move the T.`` and the run
lasts 30 seconds of control time at 16 samples. The eight-frame ladder remains
the path without ``--isaac``.

``--fixture`` renders a small dielectric sphere instead of the kitchen, so the
logging and the video can be checked without the 249 kitchen meshes. The
default is the kitchen bundle.
"""

from __future__ import annotations

import argparse
import os
import time
import uuid
from pathlib import Path

import numpy as np

from sensor_sim.policy.mitsuba_step import load_kitchen_scene
from sensor_sim.policy.pose_snapshot import FRAME_COUNT
from sensor_sim.policy.step_log import StepLog
from sensor_sim.policy.time_loop import BUDGET_S, SPP_LADDER, run_frames
from sensor_sim.scene_gen.robot_kinematics import load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH

ROOT = Path("/home/cmoore/sensor_sim")
RUNS = ROOT / "reports/policy/runs"
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", action="store_true", help="small Mitsuba sphere instead of the kitchen")
    parser.add_argument("--isaac", action="store_true", help="grab room RGB from a live Isaac camera")
    parser.add_argument("--spp", type=int, default=0, help="run one sample count instead of the ladder")
    args = parser.parse_args()
    model = load_urdf(URDF_PATH)
    if args.isaac and not args.fixture:
        try:
            _run_live(model)
        finally:
            os._exit(0)
    physics_step, room_rgb = _sources(False)
    ladder = (args.spp,) if args.spp else SPP_LADDER
    for spp in ladder:
        run_id = f"wrist-{spp}spp-{uuid.uuid4().hex[:8]}"
        run_dir = RUNS / run_id
        log = StepLog(run_dir, run_id)
        log.start("run_start", spp=spp)
        log.end("run_start", status="succeeded", reason="ok", duration_ms=0.0, spp=spp, path=str(run_dir))
        scene = _scene(model, fixture=args.fixture)
        print(f"event=policy_loop_scene run_id={run_id} fixture={args.fixture} spp={spp}", flush=True)
        report = run_frames(
            log=log,
            model=model,
            scene=scene,
            spp=spp,
            seed=7,
            room_rgb=room_rgb,
            physics_step=physics_step,
            link_names=list(model.links),
        )
        print(
            f"event=policy_loop_timing run_id={run_id} spp={spp} "
            f"median_observation_seconds={report['median_observation_seconds']} "
            f"budget_s={BUDGET_S} within_budget={report['within_budget']}",
            flush=True,
        )
        if report["within_budget"] or len(report["frames"]) != FRAME_COUNT:
            break


def _scene(model, *, fixture: bool) -> dict:
    if fixture:
        from sensor_sim.policy.mitsuba_step import ensure_dynamic
        from sensor_sim.scene_gen.indoor_mitsuba import stokes_scene

        scene = stokes_scene((64, 64))
        ensure_dynamic(scene, list(model.links))
        return scene
    if not (BUNDLE / "room_scene_manifest.json").is_file():
        raise SystemExit(f"reason=mitsuba_load_failed path={BUNDLE}")
    return load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))


def _run_live(model) -> None:
    """Isaac, then the Mitsuba warmup, then SmolVLA for the control window.

    Entry: ``scripts/policy/time_wrist_polarization.py --isaac``.
    """
    import uuid

    from sensor_sim.policy.live_loop import run_live
    from sensor_sim.policy.mitsuba_process import MitsubaProcess
    from sensor_sim.policy.policy_process import PolicyProcess
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot_from_links
    from sensor_sim.policy.scene_artifacts import GPU_LIMIT_MIB, LIVE_SPP, TASK
    from sensor_sim.policy.time_loop import gpu_used_mib
    from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS

    from isaac_room_session import IsaacRoom, launch

    launch()
    room = IsaacRoom()
    run_id = f"live-{uuid.uuid4().hex[:8]}"
    run_dir = RUNS / run_id
    log = StepLog(run_dir, run_id)
    mitsuba = MitsubaProcess(run_dir / "mitsuba")
    mitsuba.start()
    state = {"command": None}

    def advance(frame_index, pending):
        joints = dict(INITIAL_JOINTS) if pending is None else pending
        step_index = room.hold(joints, teleport=pending is None)
        measured = room.measured_joints()
        links = room.link_matrices(model)
        pose, delta = room.t_pose()
        return {
            "frame_index": int(frame_index),
            "physics_step": step_index,
            "joints": measured,
            "link_matrices": links,
            "t_pose": pose,
            "t_delta_m": delta,
            "n_links_updated": len(links),
        }

    def grab(advanced):
        snapshot = build_snapshot_from_links(
            model,
            advanced["link_matrices"],
            advanced["t_pose"],
            frame_index=advanced["frame_index"],
            physics_step=advanced["physics_step"],
            joints=advanced["joints"],
        )
        room.set_wrist(snapshot["wrist_camera"])
        room._sim.render()
        observed = dict(advanced)
        observed["snapshot"] = snapshot
        observed["room_rgb"] = room.rgb(advanced["frame_index"])
        observed["wrist_rgb"] = room.wrist_rgb()
        return observed

    def render(snapshot, frame_index, frame_dir):
        return mitsuba.render(snapshot, frame_dir / "wrist_stokes.exr", LIVE_SPP, 7 + int(frame_index))

    print(f"event=live_warmup_start run_id={run_id} spp={LIVE_SPP} task={TASK}", flush=True)
    warmup_clock = time.perf_counter()
    initial = advance(0, None)
    warmed = grab(initial)
    record_clock = time.perf_counter()
    _stokes, graph, _render_s = render(warmed["snapshot"], 0, run_dir / "warmup")
    graph_record_seconds = time.perf_counter() - record_clock
    if graph != "record":
        raise SystemExit(f"reason=missing_graph_record graph={graph}")
    policy = PolicyProcess(run_dir / "policy")
    ready = policy.start()
    from sensor_sim.policy.smolvla_batch import build_batch
    from sensor_sim.policy.polarization_image import polarization_panels

    panels = polarization_panels(_stokes)
    built = build_batch(
        room_rgb=warmed["room_rgb"],
        wrist_rgb=panels["wrist"],
        joints=np.asarray([warmed["joints"][name] for name in CONTROLLED_JOINTS], dtype=np.float32),
        panels=panels,
    )
    probe = policy.infer(built["batch"], built["polarization"])
    gpu = gpu_used_mib()
    warmup_seconds = time.perf_counter() - warmup_clock
    fields = {
        "graph_record_seconds": round(graph_record_seconds, 4),
        "policy_load_seconds": ready.get("policy_load_seconds"),
        "policy_device": probe.get("policy_device"),
        "gpu_mem_mib": gpu,
        "gpu_limit_mib": GPU_LIMIT_MIB,
        "spp": LIVE_SPP,
        "task": TASK,
        "warmup_seconds": round(warmup_seconds, 4),
    }
    if gpu > GPU_LIMIT_MIB:
        log.end("warmup", status="failed", reason="gpu_mem", duration_ms=warmup_seconds * 1000.0, **fields)
        log.end("run_stop", status="failed", reason="gpu_mem", duration_ms=0.0, n_frames=0, control_seconds=0.0, median_observation_seconds=None, p99_observation_seconds=None)
        policy.close()
        mitsuba.close()
        raise SystemExit(f"reason=gpu_mem gpu_mem_mib={gpu} limit={GPU_LIMIT_MIB}")
    log.end("warmup", status="succeeded", reason="ok", duration_ms=warmup_seconds * 1000.0, **fields)
    summary = run_live(
        log=log,
        model=model,
        spp=LIVE_SPP,
        advance=advance,
        grab=grab,
        render=render,
        policy=policy.infer,
        command=lambda joints: state.__setitem__("command", joints),
        gpu_used=gpu_used_mib,
        sheet_dir=run_dir,
    )
    # The next advance reads ``pending`` from run_live, not ``state``.
    del state
    _encode(run_dir, summary["n_frames"])
    policy.close()
    mitsuba.close()
    print(
        f"event=run_stop reason={summary['reason']} n_frames={summary['n_frames']} "
        f"median_observation_seconds={summary['median_observation_seconds']} "
        f"p99_observation_seconds={summary['p99_observation_seconds']}",
        flush=True,
    )


def _attach(path: Path) -> None:
    import mitsuba as mi

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    mi.set_log_level(mi.LogLevel.Info)
    mi.logger().add_appender(mi.StreamAppender(str(path)))


def _encode(run_dir: Path, n_frames: int) -> None:
    import subprocess

    if n_frames <= 0:
        return
    video = run_dir / "sheet.mp4"
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "30",
            "-start_number",
            "1",
            "-i",
            str(run_dir / "frames" / "%d" / "sheet.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        print(f"event=video_encode_failed detail={completed.stderr.decode('utf-8', errors='replace')[:400]}", flush=True)
    else:
        print(f"event=sheet_video path={video} playback_fps=30 n_frames={n_frames}", flush=True)


def _sources(use_isaac: bool):
    if not use_isaac:
        print("event=room_rgb_source source=stand_in", flush=True)
        return _physics_step, _room_rgb
    from isaac_room_session import IsaacRoom, launch

    launch()
    room = IsaacRoom()
    print(f"event=room_rgb_source source=isaac spp={1}", flush=True)
    return room.step, room.rgb


def _physics_step(frame_index: int) -> int:
    """One recorded step index. A live Isaac ``sim.step`` replaces this hook."""
    return frame_index


def _room_rgb(frame_index: int) -> np.ndarray:
    """Stand-in room RGB until the Isaac camera grab is attached in-process.

    The array is the room slot in the joint observation. It is not a Mitsuba
    render. The wrist products still come from Mitsuba.
    """
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :, 1] = 40 + frame_index
    return image


if __name__ == "__main__":
    main()
