"""Time the room RGB grab and the wrist Stokes render, then write the video.

Call chain: this script, Isaac room RGB and ``pose_snapshot``, ``mitsuba_step``,
``polarization_image``, ``observation_sync``, ``polarization_video``.

The sample ladder is 16, then 4, then 1. It stops at the first setting whose
frames-2–8 median ``observation_seconds`` is at or under 1.67 s. Frame 1 is
startup. SmolVLA is not loaded.

``--fixture`` renders a small dielectric sphere instead of the kitchen, so the
logging and the video can be checked without the 249 kitchen meshes. The
default is the kitchen bundle.
"""

from __future__ import annotations

import argparse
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
    physics_step, room_rgb = _sources(args.isaac and not args.fixture)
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
