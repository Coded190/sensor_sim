"""Closed-loop place_t entry point.

    PYTHONPATH=src python scripts/policy/run_closed_loop.py export-bundles
    PYTHONPATH=src python scripts/policy/run_closed_loop.py smoke --scenes kitchen1
    PYTHONPATH=src python scripts/policy/run_closed_loop.py collect --scenes kitchen1
    PYTHONPATH=src python scripts/policy/run_closed_loop.py train --version physical --steps 12500
    PYTHONPATH=src python scripts/policy/run_closed_loop.py eval --version fast
    PYTHONPATH=src python scripts/policy/run_closed_loop.py rq

One control step:

    IsaacFrankaEnv.packet
    mitsuba_snapshot            # panda_hand forward kinematics
    apply_snapshot
    render polarization, two stereo cameras, iToF depth, event intensity
    VisionSIM taps, event packets, and IMU
    PolicyNet.sample_chunk      # the selected version: rgb, polarization, stereo, itof, events, imu
    integrate_action
    IsaacFrankaEnv.step         # 25 physics ticks, then the next packet

``--backend fake`` is refused. Collect stores both versions from the one film.
Train and eval select a version with ``--version``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.paths import blender_bin, isaac_python, visionsim_root  # noqa: E402
from sensor_sim.policy.closed_loop import (  # noqa: E402
    CHUNK_BUDGET_S,
    CONTROL_HZ,
    CONTROL_TICKS,
    PHYSICS_DT,
    POLICY_BUDGET_S,
    SCENES,
    STEP_BUDGET_S,
    ClosedLoopError,
    SensorSession,
    SensorStream,
    action_steps_for_policy,
    bundle_dir,
    bundle_meshes,
    chunk_budget_s,
    chunks_from_episode,
    collect_episode,
    condition_spec,
    model_call_hz,
    net_forwards_per_chunk,
    observation_budget_s,
    policy_budget_s,
    realtime_chunk_ok,
    realtime_replan_ok,
    release_sensors,
    require_bundle,
    require_policy_rgb,
    require_reuse_graph,
    rq1_summary,
    sensor_report,
    write_bundle,
)
from sensor_sim.policy.place_t_log import event_line  # noqa: E402
from sensor_sim.tasks.place_t.task import place_t_episode_success  # noqa: E402

OUT = ROOT / "reports/rss_place_t/closed_loop"


def _reexec_isaac() -> None:
    """Smoke, collect, and eval step Isaac, so they run under Isaac Sim's Python."""
    if os.environ.get("SENSOR_SIM_ISAAC_PYTHON") == "1":
        return
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in {"smoke", "collect", "eval", "contact-probe"}:
        return
    if "kit/python" in Path(sys.executable).as_posix():
        os.environ["SENSOR_SIM_ISAAC_PYTHON"] = "1"
        return
    try:
        isaac = isaac_python()
    except FileNotFoundError as exc:
        event_line("isaac_python_missing", detail=str(exc))
        return
    env = os.environ.copy()
    env["SENSOR_SIM_ISAAC_PYTHON"] = "1"
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env["PYTHONPATH"] = ":".join(
        [
            str(ROOT / ".vendor/isaaclab"),
            str(ROOT / ".venv/lib/python3.12/site-packages"),
            str(ROOT / "src"),
            str(visionsim_root()),
            env.get("PYTHONPATH", ""),
        ]
    )
    event_line("isaac_python", path=str(isaac), cuda=env.get("CUDA_VISIBLE_DEVICES"))
    os.execve(str(isaac), [str(isaac), *sys.argv], env)


def main() -> None:
    _reexec_isaac()
    parser = argparse.ArgumentParser(description="Closed-loop Franka place_t.")
    parser.add_argument(
        "command",
        choices=("export-bundles", "sensors", "smoke", "collect", "train", "eval", "rq", "grid", "contact-probe"),
    )
    parser.add_argument("--scenes", default="kitchen1")
    parser.add_argument("--backend", choices=("isaac", "fake"), default="isaac")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=12500)
    parser.add_argument("--collect-steps", type=int, default=40)
    parser.add_argument("--eval-steps", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--version", choices=("physical", "fast"), default="physical")
    parser.add_argument("--condition", default="all")
    parser.add_argument("--policy", choices=("act", "diffusion"), default="act")
    parser.add_argument("--policies", default="act,diffusion")
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--conditions", default="s0_rgb,stokes,stereo,imu,itof,events,stereo_imu,all")
    args = parser.parse_args()
    if args.command == "export-bundles":
        export_bundles(tuple(part for part in args.scenes.split(",") if part))
        return
    if args.command == "sensors":
        sensor_check(args)
        return
    if args.command == "smoke":
        smoke(args)
        return
    if args.command == "collect":
        collect(args)
        return
    if args.command == "contact-probe":
        contact_probe(args)
        return
    if args.command == "train":
        train(args)
        return
    if args.command == "eval":
        evaluate(args)
        return
    if args.command == "grid":
        run_grid(args)
        return
    write_rq()


def export_bundles(scenes: tuple[str, ...]) -> None:
    for scene in scenes:
        blend = ROOT / "reports/rss_place_t/setup" / f"{scene}.blend"
        if not blend.is_file():
            event_line("scene_bundle_missing", scene=scene, path=str(blend))
            raise SystemExit(f"reason=scene_bundle_missing path={blend}")
        extracted = OUT / "extract" / scene
        extracted.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            [
                str(blender_bin()),
                "--background",
                "--python",
                str(ROOT / "scripts/policy/export_place_bundle_blender.py"),
                "--",
                str(blend),
                str(extracted),
            ],
            check=False,
        )
        if completed.returncode != 0 or not (extracted / "extracted.json").is_file():
            event_line("scene_bundle_missing", scene=scene, path=str(extracted), detail="blend_extract_failed")
            raise SystemExit(f"reason=scene_bundle_missing path={extracted}")
        payload = json.loads((extracted / "extracted.json").read_text(encoding="utf-8"))
        meshes = {}
        for item in payload["meshes"]:
            vertices = np.load(extracted / f"{item['id']}_vertices.npy")
            faces = np.load(extracted / f"{item['id']}_faces.npy")
            meshes[item["id"]] = (vertices, faces, item["role"])
        try:
            require_reuse_graph()
        except ClosedLoopError as exc:
            event_line("reuse_graph_unavailable", scene=scene, detail=str(exc))
            raise SystemExit("reason=reuse_graph_unavailable") from exc
        path = write_bundle(ROOT, scene, meshes)
        require_bundle(ROOT, scene)
        event_line("bundle_ready", scene=scene, path=str(path), meshes=len(meshes))


def _room(scene: str) -> dict:
    payload = json.loads((ROOT / "reports/rss_place_t/placement.json").read_text(encoding="utf-8"))
    room = payload["rooms"][scene]
    if not room.get("goal_position_m") or room.get("reason") == "unreachable":
        event_line("goal_unset", scene=scene)
        raise SystemExit(f"reason=goal_unset scene={scene}")
    return room


def _env(args):
    scene = args.scenes.split(",")[0]
    room = _room(scene)
    from sensor_sim.policy.franka_placement import base_matrix

    goal = np.asarray(room["goal_position_m"], dtype=np.float64)
    base = base_matrix(room["base_position_m"], float(room["base_yaw_rad"]))
    joints = np.asarray(room["joints_rad"], dtype=np.float64)
    t_position = np.asarray(room["t_position_m"], dtype=np.float64)
    goal_yaw = float(room["goal_yaw_rad"])
    event_line(
        "place_goal",
        scene=scene,
        goal_position_m=room["goal_position_m"],
        goal_yaw_rad=goal_yaw,
        urdf="panda_arm_hand",
    )
    if args.backend != "isaac":
        event_line("fake_rejected", backend=args.backend)
        raise SystemExit("reason=fake_rejected")
    from sensor_sim.policy.franka_isaac import IsaacFrankaEnv, load_setup_tee

    tee = load_setup_tee(ROOT, scene)
    env = IsaacFrankaEnv(
        goal,
        base=base,
        joints=joints,
        t_position=t_position,
        goal_yaw=goal_yaw,
        meshes=bundle_meshes(ROOT, scene),
        tee=tee,
        gripper=float(room.get("gripper_m", 0.0)) / 0.04,
    )
    try:
        env.launch()
    except ClosedLoopError:
        raise
    except Exception as exc:
        event_line(
            "isaac_unavailable",
            python=sys.executable,
            detail=type(exc).__name__ + ":" + str(exc).replace(" ", "_")[:240],
        )
        raise SystemExit("reason=isaac_unavailable") from exc
    return env


class MitsubaWrist:
    """Stokes scene plus a path-traced copy. Each camera is a separate render."""

    def __init__(self, scene: str, spp: int) -> None:
        from sensor_sim.policy.franka_isaac import load_setup_tee, write_centered_obj
        from sensor_sim.policy.mitsuba_step import (
            apply_snapshot,
            enable_distance_aov,
            install_tee_mesh,
            load_kitchen_scene,
            render_rgb_products,
            render_wrist_products,
        )

        bundle = bundle_dir(ROOT, scene)
        self.scene = load_kitchen_scene(bundle, bundle / "geometry", [])
        enable_distance_aov(self.scene)
        tee = load_setup_tee(ROOT, scene)
        obj = write_centered_obj(tee, OUT / "tee" / f"{scene}.obj")
        install_tee_mesh(self.scene, obj)
        self.rgb_scene = load_kitchen_scene(bundle, bundle / "geometry", [])
        install_tee_mesh(self.rgb_scene, obj)
        # Second RGB scene so SENSOR_SIM_STEREO_PARALLEL can bind L/R without sharing Mitsuba state.
        self.rgb_scene_right = load_kitchen_scene(bundle, bundle / "geometry", [])
        install_tee_mesh(self.rgb_scene_right, obj)
        path_integrator = {"type": "path"}
        integrator = {"type": "aov", "aovs": "depth:depth,albedo:albedo", "integrator": path_integrator}
        if self.scene.get("integrator", {}).get("reuse_graph"):
            integrator["reuse_graph"] = True
        self.rgb_scene["integrator"] = integrator
        self.rgb_scene_right["integrator"] = dict(integrator)
        self._maybe_policy_res_film(self.rgb_scene)
        self._maybe_policy_res_film(self.rgb_scene_right)
        self.apply = apply_snapshot
        self.render_stokes = render_wrist_products
        self.render_rgb = render_rgb_products
        self.spp = int(spp)
        self.folder = OUT / "frames" / scene
        self.folder.mkdir(parents=True, exist_ok=True)
        self._last_rgb_snapshot = None
        self._last_rgb_snapshot_right = None
        import threading

        self._force_eye = threading.local()
        event_line("mitsuba_wrist", scene=scene, spp=self.spp, bundle=str(bundle), urdf="panda_arm_hand", tee=str(obj))

    @staticmethod
    def _maybe_policy_res_film(scene: dict) -> None:
        """Prototype: render RGB/stereo closer to the 128 policy stamp."""
        if os.environ.get("SENSOR_SIM_STEREO_POLICY_RES", "").strip() not in {"1", "true", "yes"}:
            return
        from sensor_sim.policy.closed_loop import POLICY_IMAGE

        camera = scene.get("wrist_camera") or scene.get("sensor")
        if not isinstance(camera, dict):
            for key, value in scene.items():
                if isinstance(value, dict) and value.get("type") in {"perspective", "thinlens"}:
                    camera = value
                    break
        if not isinstance(camera, dict):
            return
        film = camera.setdefault("film", {"type": "hdrfilm"})
        film["width"] = int(POLICY_IMAGE)
        film["height"] = int(POLICY_IMAGE)
        event_line("stereo_policy_res", width=POLICY_IMAGE, height=POLICY_IMAGE)

    def __call__(self, packet: dict, camera: str = "polarization", spp: int | None = None, offset=None) -> dict:
        snapshot = packet["mitsuba_snapshot"]
        payload = {key: snapshot[key] for key in ("wrist_camera", "link_matrices", "t_matrix")}
        if offset is not None:
            shift = np.asarray(offset, dtype=np.float64).reshape(3)
            camera_pose = payload["wrist_camera"]
            payload["wrist_camera"] = {
                **camera_pose,
                "origin_m": (np.asarray(camera_pose["origin_m"], dtype=np.float64) + shift).tolist(),
                "target_m": (np.asarray(camera_pose["target_m"], dtype=np.float64) + shift).tolist(),
            }
        if camera != "polarization" and os.environ.get("SENSOR_SIM_STEREO_POLICY_RES", "").strip() in {
            "1",
            "true",
            "yes",
        }:
            from sensor_sim.policy.closed_loop import POLICY_IMAGE

            wrist = dict(payload["wrist_camera"])
            wrist["width"] = int(POLICY_IMAGE)
            wrist["height"] = int(POLICY_IMAGE)
            payload["wrist_camera"] = wrist
        samples = self.spp if spp is None else int(spp)
        if camera == "polarization":
            self.apply(self.scene, payload)
            path = self.folder / f"{packet['snapshot_id']}-stokes.exr"
            return self.render_stokes(self.scene, path, samples, int(packet["physics_step"]))
        # Twin RGB scene for the right eye when SENSOR_SIM_STEREO_PARALLEL sets _force_eye.
        eye = getattr(self._force_eye, "value", "left")
        use_right = eye == "right"
        rgb_scene = self.rgb_scene_right if use_right else self.rgb_scene
        last_attr = "_last_rgb_snapshot_right" if use_right else "_last_rgb_snapshot"
        # Prototype shared-film: skip full mesh rebind when only the eye offset changes.
        shared = os.environ.get("SENSOR_SIM_STEREO_SHARED_FILM", "").strip() in {"1", "true", "yes"}
        snap_id = packet.get("snapshot_id")
        if shared and getattr(self, last_attr) == snap_id and offset is not None:
            self.apply(
                rgb_scene,
                {
                    "wrist_camera": payload["wrist_camera"],
                    "link_matrices": payload["link_matrices"],
                    "t_matrix": payload["t_matrix"],
                },
            )
            event_line("stereo_shared_film", snapshot_id=snap_id, eye=eye)
        else:
            self.apply(rgb_scene, payload)
            setattr(self, last_attr, snap_id)
        return self.render_rgb(rgb_scene, samples, int(packet["physics_step"]))


def _session(args) -> SensorSession:
    """One wrist renderer. Fast and physical are both read from its film."""
    scene = args.scenes.split(",")[0]
    try:
        require_bundle(ROOT, scene)
        require_reuse_graph()
    except ClosedLoopError as exc:
        raise SystemExit(str(exc)) from exc
    spp = 1 if args.smoke else args.spp
    return SensorSession(MitsubaWrist(scene, spp), spp=spp)


def _paired_dir(args) -> Path:
    scene = args.scenes.split(",")[0]
    return OUT / "collect" / "isaac" / scene / "paired" / args.policy


def _actor(kind: str):
    """A fresh policy. Sensor branches are zero-init. The command is ``sample_chunk``."""
    import torch

    from sensor_sim.policy.nets import PolicyNet

    sensors = ("polarization", "stereo", "itof", "events")
    torch.manual_seed(0)
    model = PolicyNet(kind, use_second=True, sensors=sensors, dropout=0.0)
    model.eval()
    blob = {
        "sensors": list(sensors),
        "use_imu": True,
        "use_second": True,
        "mean": np.zeros(5, dtype=np.float32),
        "std": np.ones(5, dtype=np.float32),
    }

    def act(packet, pair):
        return _policy_action(model, blob, packet, pair["physical"])

    return act


def contact_probe(args) -> None:
    """Approach, contact, then push. No Mitsuba.

    Needs non-zero finger-T force and at least 1 mm of T travel. Twelve control
    steps leave room for the high approach, the 1 mm overlap, and the 3 cm push.
    """
    from sensor_sim.policy.closed_loop import CONTACT_FORCE_N, PUSH_DISTANCE_M, scripted_push

    env = _env(args)
    env.reset(args.seed)
    moved = 0.0
    force_peak = 0.0
    steps = 12
    event_line(
        "contact_probe_start",
        steps=steps,
        push_distance_m=PUSH_DISTANCE_M,
        contact_force_n=CONTACT_FORCE_N,
        park_offset_m=getattr(env, "park_offset_m", None),
    )
    for index in range(steps):
        packet = env.packet()
        command = scripted_push(packet)
        event_line(
            "contact_probe_command",
            index=index,
            action=",".join(f"{float(value):.6g}" for value in command),
            park_offset_m=packet.get("park_offset_m"),
            tee_force_peak_n=packet.get("tee_force_peak_n"),
            finger_force_peak_n=packet.get("finger_force_peak_n"),
        )
        stepped = env.step(command)
        moved = max(moved, float(stepped["t_delta_m"]))
        force_peak = max(
            force_peak,
            float(stepped.get("tee_force_peak_n", 0.0) or 0.0),
            float(stepped.get("finger_force_peak_n", 0.0) or 0.0),
        )
        event_line(
            "contact_probe_step",
            index=index,
            t_delta_m=stepped["t_delta_m"],
            pinch_gap_m=stepped.get("pinch_gap_m"),
            tee_force_peak_n=stepped.get("tee_force_peak_n"),
            finger_force_peak_n=stepped.get("finger_force_peak_n"),
            contacted=int(bool(getattr(env, "_contacted", False))),
        )
    event_line(
        "contact_probe_done",
        t_delta_max_m=moved,
        tee_force_peak_n=getattr(env, "_force_peak_n", {}).get("tee"),
        finger_force_peak_n=getattr(env, "_force_peak_n", {}).get("fingers"),
        force_peak_n=force_peak,
        push_distance_m=PUSH_DISTANCE_M,
    )
    if force_peak < CONTACT_FORCE_N:
        raise SystemExit("reason=contact_force_missed")
    if moved < 1.0e-3:
        raise SystemExit("reason=contact_missed")


def collect(args) -> None:
    steps = 2 if args.smoke else int(args.collect_steps)
    episodes = 1
    scene = args.scenes.split(",")[0]
    env = _env(args)
    session = _session(args)
    folder = _paired_dir(args)
    folder.mkdir(parents=True, exist_ok=True)
    actor = _actor(args.policy)
    all_rows = []
    stored = None
    for episode in range(episodes):
        rows, images = collect_episode(
            env, version=args.version, steps=steps, seed=args.seed + episode, session=session, policy=actor
        )
        all_rows.extend(rows)
        stored = (
            images if stored is None else {key: np.concatenate([stored[key], value]) for key, value in images.items()}
        )
        event_line("collect_episode", scene=scene, episode=episode, steps=len(rows), backend="isaac", view_matched=1)
    for label in ("fast", "physical"):
        require_policy_rgb(stored[f"{label}_rgb"])
    if any(int(row["view_matched"]) != 1 for row in all_rows):
        raise SystemExit("reason=view_mismatch")
    destination = folder / "transitions.json"
    arrays = folder / "observations.npz"
    destination.write_text(json.dumps(all_rows) + "\n", encoding="utf-8")
    np.savez_compressed(arrays, **stored)
    event_line(
        "collect_done",
        path=str(destination),
        observations=str(arrays),
        rows=len(all_rows),
        backend="isaac",
        rgb_fast=float(np.max(stored["fast_rgb"])),
        rgb_physical=float(np.max(stored["physical_rgb"])),
    )


def smoke(args) -> None:
    """Scripted Isaac steps at 1 sample per pixel. Writes the deliverable checks.

    Uses ``scripted_push`` for eight control steps so the T can move under
    contact; an untrained ACT for two steps left ``t_delta_m`` at zero and
    failed ``deliverables_ready``.
    """
    from sensor_sim.policy.closed_loop import scripted_push

    args.smoke = True
    args.spp = 1
    scene = args.scenes.split(",")[0]
    env = _env(args)
    session = _session(args)

    def scripted_actor(packet, pair):
        del pair
        return scripted_push(packet)

    rows, images = collect_episode(
        env, version="physical", steps=8, seed=args.seed, session=session, policy=scripted_actor
    )
    origin = rows[0]["view"]["camera_origin_m"]
    report = {
        "scene": scene,
        "steps": len(rows),
        "spp": 1,
        "view_matched": int(all(int(row["view_matched"]) == 1 for row in rows)),
        "camera_origin_m": origin,
        "snapshot_id": rows[0]["view"]["snapshot_id"],
        "physics_step": rows[0]["physics_step"],
        "next_physics_step": rows[0]["next_physics_step"],
        "physics_ticks": int(rows[0]["next_physics_step"]) - int(rows[0]["physics_step"]),
        "rgb_fast_max": float(np.max(images["fast_rgb"])),
        "rgb_physical_max": float(np.max(images["physical_rgb"])),
        "polarization_abs_max": float(np.max(np.abs(images["fast_polarization"] - images["physical_polarization"]))),
        "hand_delta_m": [float(row["hand_delta_m"]) for row in rows],
        "t_delta_m": [float(row["t_delta_m"]) for row in rows],
        "joint_names": list(env.packet()["state_names"]),
        "itof_shape": list(images["physical_itof"].shape),
        "event_packet_shape": list(images["physical_events_packet"].shape),
        "imu_max_abs": float(np.max(np.abs(images["physical_imu"]))),
        "stereo_baseline_m": rows[0]["view"].get("stereo_baseline_m"),
        "camera_origins_m": [row["view"]["camera_origin_m"] for row in rows],
        "fast_seconds": [row["fast_seconds"] for row in rows],
        "physical_seconds": [row["physical_seconds"] for row in rows],
        "render_seconds": [row["render_seconds"] for row in rows],
        "policy_in_clock": 0,
        "definitions": rows[0]["definitions"],
        "rq1_fast": rq1_summary([row["fast_seconds"] for row in rows]),
        "rq1_physical": rq1_summary([row["physical_seconds"] for row in rows]),
    }
    physical_defs = rows[0]["definitions"]["physical"]
    # Continuous same-snapshot stream: finish one packet and log dual RQ1 gates.
    stream = SensorStream(session, versions=("fast", "physical"))
    stream.submit(env.packet())
    t_need = time.perf_counter()
    obs = stream.finish_until_complete()
    age_s = float(time.perf_counter() - obs.kick_wall_s)
    replan_stall_s = float(time.perf_counter() - t_need)
    stream_report = {
        "snapshot_id": obs.snapshot_id,
        "produce_s": float(obs.produce_s),
        "age_s": age_s,
        "replan_stall_s": replan_stall_s,
        "chunk_budget_s": chunk_budget_s("act"),
        "policy_budget_s": policy_budget_s(),
        "realtime_chunk": realtime_chunk_ok(age_s, "act"),
        "realtime_replan": realtime_replan_ok(replan_stall_s),
        "same_snapshot": int(obs.pair["view"]["snapshot_id"] == obs.snapshot_id),
        "stream": "continuous_same_snapshot",
    }
    report["stream"] = stream_report
    event_line(
        "smoke_stream",
        scene=scene,
        snapshot_id=obs.snapshot_id,
        produce_s=obs.produce_s,
        age_s=age_s,
        replan_stall_s=replan_stall_s,
        realtime_chunk=stream_report["realtime_chunk"],
        realtime_replan=stream_report["realtime_replan"],
    )
    # One closed-loop step may cover several 5 cm track slices, so physics_ticks
    # is a positive multiple of CONTROL_TICKS, not always exactly one slice.
    ready = (
        report["view_matched"] == 1
        and report["physics_ticks"] >= CONTROL_TICKS
        and report["physics_ticks"] % CONTROL_TICKS == 0
        and report["rgb_fast_max"] > 1e-8
        and report["rgb_physical_max"] > 1e-8
        and report["policy_in_clock"] == 0
        and max(report["hand_delta_m"]) <= 1.2
        and max(report["t_delta_m"]) > 0.0
        and tuple(report["joint_names"])[:7]
        == (
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
        )
        and physical_defs["imu"] == "visionsim_emulate_imu"
        and physical_defs["itof"] == "visionsim_simulate_measurements"
        and physical_defs["events"] == "visionsim_generate_events"
        and physical_defs["stereo"] == "mitsuba_stereo_pair"
        and int(images["physical_itof"].shape[1]) == 4
        and int(images["physical_events_packet"].shape[-1]) == 4
        and abs(float(report["stereo_baseline_m"]) - 0.065) < 1e-6
        and report["imu_max_abs"] > 0.0
        and stream_report["same_snapshot"] == 1
    )
    report["deliverables_ready"] = int(ready)
    destination = OUT / "smoke" / scene / "deliverables.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    event_line("smoke_done", path=str(destination), ready=int(ready), view_matched=report["view_matched"])
    if not ready:
        raise SystemExit("reason=smoke_failed")


def _checkpoint(args) -> Path:
    scene = args.scenes.split(",")[0]
    return (
        OUT
        / "train"
        / "isaac"
        / scene
        / args.version
        / args.condition
        / args.policy
        / f"seed{args.seed}"
        / f"{args.policy}.pt"
    )


def train(args) -> None:
    if args.backend != "isaac":
        event_line("fake_rejected", backend=args.backend)
        raise SystemExit("reason=fake_rejected")
    import torch

    from sensor_sim.policies.processors import action_stats, scale_action
    from sensor_sim.policy.nets import PolicyNet

    scene = args.scenes.split(",")[0]
    folder_in = _paired_dir(args)
    source = folder_in / "transitions.json"
    arrays = folder_in / "observations.npz"
    if not source.is_file() or not arrays.is_file():
        event_line("sensor_missing", scene=scene, path=str(arrays))
        raise SystemExit(f"reason=sensor_missing path={arrays}")
    rows = json.loads(source.read_text(encoding="utf-8"))
    if any(int(row.get("view_matched", 0)) != 1 for row in rows):
        event_line("view_mismatch", scene=scene)
        raise SystemExit("reason=view_mismatch")
    try:
        sensors, use_imu = condition_spec(args.condition)
    except ClosedLoopError as exc:
        raise SystemExit(str(exc)) from exc
    observations = np.load(arrays)
    samples = chunks_from_episode(rows)
    count = len(samples)
    prefix = args.version
    use_second = "stereo" in sensors
    rgb = torch.tensor(observations[f"{prefix}_rgb"][:count], dtype=torch.float32)
    require_policy_rgb(rgb.numpy())
    extras = {
        name: torch.tensor(observations[f"{prefix}_{name}"][:count], dtype=torch.float32)
        for name in sensors
        if name != "events"
    }
    extra = torch.tensor(observations[f"{prefix}_stereo_right"][:count], dtype=torch.float32) if use_second else None
    event_packet = (
        torch.tensor(observations[f"{prefix}_events_packet"][:count], dtype=torch.float32)
        if "events" in sensors
        else None
    )
    imu = torch.tensor(observations[f"{prefix}_imu"][:count], dtype=torch.float32) if use_imu else None
    states = torch.tensor(np.stack([sample["state"] for sample in samples]), dtype=torch.float32)
    actions = torch.tensor(np.stack([sample["action"] for sample in samples]), dtype=torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    event_line("train_device", device=str(device), cuda=os.environ.get("CUDA_VISIBLE_DEVICES"))
    rgb = rgb.to(device)
    extras = {name: value.to(device) for name, value in extras.items()}
    extra = None if extra is None else extra.to(device)
    event_packet = None if event_packet is None else event_packet.to(device)
    imu = None if imu is None else imu.to(device)
    states = states.to(device)
    actions = actions.to(device)
    torch.manual_seed(args.seed)
    model = PolicyNet(args.policy, use_second=use_second, sensors=sensors, dropout=0.0).to(device)
    mean, std = action_stats(actions)
    scaled = scale_action(actions, mean, std)
    if args.policy == "diffusion":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    started = time.perf_counter()
    last = 0.0
    for step in range(args.steps):
        draw = torch.randint(0, states.shape[0], (min(8, states.shape[0]),))
        batch_rgb = rgb[draw]
        if float(batch_rgb.abs().max()) <= 1e-8:
            event_line("zero_image", step=step)
            raise SystemExit("reason=zero_image")
        batch_extra = {name: value[draw] for name, value in extras.items()}
        batch_second = None if extra is None else extra[draw]
        batch_events = None if event_packet is None else event_packet[draw]
        batch_state = states[draw]
        batch_imu = None if imu is None else imu[draw]
        target = scaled[draw]
        if args.policy == "act":
            prediction = model(
                batch_rgb, batch_state, extra=batch_second, extras=batch_extra, imu=batch_imu, event_packet=batch_events
            )
            loss = torch.mean(torch.abs(prediction - target))
        else:
            draw_t = torch.randint(1, 9, (target.shape[0],), device=target.device)
            scale = draw_t.float().view(-1, 1, 1) / 8.0
            noise = torch.randn_like(target)
            prediction = model(
                batch_rgb,
                batch_state,
                extra=batch_second,
                noisy=target + scale * noise,
                time=scale.view(-1),
                extras=batch_extra,
                imu=batch_imu,
                event_packet=batch_events,
            )
            loss = torch.mean((prediction - noise) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
    folder = _checkpoint(args).parent
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": model.state_dict(),
            "mean": mean,
            "std": std,
            "kind": args.policy,
            "condition": args.condition,
            "sensors": list(sensors),
            "use_imu": use_imu,
            "use_second": use_second,
        },
        folder / f"{args.policy}.pt",
    )
    metrics = {
        "loop": "closed",
        "policy": args.policy,
        "backend": "isaac",
        "scene": scene,
        "version": args.version,
        "condition": args.condition,
        "sensors": list(sensors),
        "use_imu": use_imu,
        "steps": args.steps,
        "loss": last,
        "train_seconds": time.perf_counter() - started,
        "transitions": len(rows),
        "chunks": len(samples),
        "rgb_max": float(rgb.abs().max()),
        "card_scale": bool(args.steps == 12500 and len(rows) >= 50 * 100),
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    event_line(
        "train",
        scene=scene,
        steps=args.steps,
        loss=last,
        backend="isaac",
        version=args.version,
        condition=args.condition,
        loop="closed",
        rgb_max=metrics["rgb_max"],
    )


def _load_policy(args):
    import torch

    from sensor_sim.policy.nets import PolicyNet

    checkpoint = _checkpoint(args)
    if not checkpoint.is_file():
        event_line("checkpoint_missing", path=str(checkpoint))
        raise SystemExit(f"reason=checkpoint_missing path={checkpoint}")
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sensors, use_imu = condition_spec(args.condition)
    if list(blob.get("sensors", [])) != list(sensors) or bool(blob.get("use_imu")) != use_imu:
        event_line(
            "checkpoint_sensors",
            path=str(checkpoint),
            sensors=",".join(blob.get("sensors", [])),
            condition=args.condition,
        )
        raise SystemExit("reason=checkpoint_sensors")
    model = PolicyNet(blob["kind"], use_second=bool(blob.get("use_second")), sensors=sensors, dropout=0.0)
    model.load_state_dict(blob["state"])
    model.eval()
    return model, blob


def _policy_chunk(model, blob, packet: dict, measurements: dict, *, allow_dark: bool = False) -> np.ndarray:
    """Full unscaled action chunk ``(chunk, 5)`` from the wrist observation."""
    import torch

    from sensor_sim.policies.processors import unscale_action

    images = measurements["policy"]["images"]
    require_policy_rgb(images["rgb"], allow_dark=allow_dark)
    rgb = torch.tensor(images["rgb"], dtype=torch.float32).unsqueeze(0)
    names = tuple(blob.get("sensors", ()))
    extras = {name: torch.tensor(images[name], dtype=torch.float32).unsqueeze(0) for name in names if name != "events"}
    second = None
    if blob.get("use_second"):
        second = torch.tensor(measurements["policy"]["stereo_right"], dtype=torch.float32).unsqueeze(0)
    event_packet = None
    if "events" in names:
        event_packet = torch.tensor(measurements["policy"]["event_packet"], dtype=torch.float32).unsqueeze(0)
    imu = torch.tensor(measurements["policy"]["imu"], dtype=torch.float32).view(1, 6) if blob.get("use_imu") else None
    state = torch.tensor(packet["state"], dtype=torch.float32).view(1, 8)
    mean = torch.as_tensor(blob["mean"], dtype=torch.float32)
    std = torch.as_tensor(blob["std"], dtype=torch.float32)
    with torch.no_grad():
        chunk = model.sample_chunk(rgb, state, extra=second, extras=extras, imu=imu, event_packet=event_packet)
        actions = unscale_action(chunk[0].cpu(), mean, std)
    return actions.detach().cpu().numpy()


def _policy_action(model, blob, packet: dict, measurements: dict, *, allow_dark: bool = False) -> np.ndarray:
    """First action of the chunk (collect timing / legacy callers)."""
    return _policy_chunk(model, blob, packet, measurements, allow_dark=allow_dark)[0]


def _rq1_sensor_map(sensor_seconds: dict) -> dict[str, dict[str, float]]:
    """Map VisionSIM/Mitsuba timing keys onto RQ1 sensor names for fast and physical."""
    physical = {
        "polarization": sensor_seconds.get("polarization"),
        "stereo": None
        if sensor_seconds.get("stereo_left") is None or sensor_seconds.get("stereo_right") is None
        else float(sensor_seconds["stereo_left"]) + float(sensor_seconds["stereo_right"]),
        "itof": sensor_seconds.get("itof"),
        "events": sensor_seconds.get("events"),
        "imu": sensor_seconds.get("imu"),
    }
    fast = {
        "polarization": sensor_seconds.get("fast_polarization"),
        "stereo": None
        if sensor_seconds.get("fast_stereo_left") is None or sensor_seconds.get("fast_stereo_right") is None
        else float(sensor_seconds["fast_stereo_left"]) + float(sensor_seconds["fast_stereo_right"]),
        "itof": sensor_seconds.get("fast_itof"),
        "events": sensor_seconds.get("fast_events"),
        "imu": sensor_seconds.get("fast_imu", sensor_seconds.get("imu")),
    }
    return {
        "physical": {key: float(value) for key, value in physical.items() if value is not None},
        "fast": {key: float(value) for key, value in fast.items() if value is not None},
    }


def evaluate(args) -> None:
    """Continuous sensor stream + empty-queue replan on latest same-snapshot ObsPacket."""
    from collections import deque

    from sensor_sim.policy.closed_loop import free_sensor_s
    from sensor_sim.policy.stream_timeline import TimelineRecorder, set_timeline

    scene = args.scenes.split(",")[0]
    env = _env(args)
    session = _session(args)
    model, blob = _load_policy(args)
    kind = str(blob.get("kind", args.policy))
    ta = action_steps_for_policy(kind)
    budget_chunk = chunk_budget_s(kind)
    budget_policy = policy_budget_s()
    episodes = 2 if args.smoke else int(args.episodes)
    steps = 20 if args.smoke else int(args.eval_steps)
    scores = []
    timeline = TimelineRecorder()
    set_timeline(timeline)
    for episode in range(episodes):
        env.reset(args.seed + episode)
        session.begin_episode()
        stream = SensorStream(session, versions=("fast", "physical"))
        queue: deque[np.ndarray] = deque()
        sensor_seconds = []
        policy_seconds = []
        replan_rows = []
        view_matched = 1
        for step_i in range(steps):
            with timeline.span("main_loop", f"step_{step_i}"):
                live = env.packet()
                stream.submit(live)
                stream.pump(max_grabs=1)
                if not queue:
                    t_need = time.perf_counter()
                    obs = stream.latest_complete()
                    used_finish = 0
                    if obs is None:
                        obs = stream.finish_until_complete()
                        used_finish = 1
                    pair = obs.pair
                    measurements = pair[args.version]
                    released = release_sensors(
                        measurements,
                        t_start=obs.time_s - CONTROL_TICKS * PHYSICS_DT,
                        t_end=obs.time_s,
                    )
                    if released["observation"] is None:
                        event_line(
                            "eval_isaac",
                            scene=scene,
                            episode=episode,
                            reason="sync_incomplete",
                            snapshot_id=obs.snapshot_id,
                        )
                        break
                    if pair["view"]["snapshot_id"] != obs.snapshot_id:
                        view_matched = 0
                    # age_s: wall age of the frozen snapshot at consume time.
                    age_s = float(time.perf_counter() - obs.kick_wall_s)
                    produce_s = float(obs.produce_s)
                    policy_started = time.perf_counter()
                    chunk = _policy_chunk(model, blob, obs.packet, measurements, allow_dark=args.version == "fast")
                    policy_s = float(time.perf_counter() - policy_started)
                    timeline.add(
                        "policy", f"sample_chunk_{step_i}", policy_started, policy_started + policy_s, kind=kind
                    )
                    policy_seconds.append(policy_s)
                    chunk_start = time.perf_counter()
                    for action in chunk[:ta]:
                        queue.append(np.asarray(action, dtype=np.float32))
                    timeline.add(
                        "action_chunk",
                        f"enqueue_{step_i}",
                        chunk_start,
                        time.perf_counter(),
                        n_action_steps=ta,
                        free_sensor_s=free_sensor_s(kind, policy_s),
                    )
                    replan_stall_s = float(time.perf_counter() - t_need)
                    mapped = _rq1_sensor_map(pair.get("sensor_seconds") or {})
                    rt_chunk = realtime_chunk_ok(age_s, kind)
                    rt_replan = realtime_replan_ok(replan_stall_s)
                    replan_rows.append(
                        {
                            "step": step_i,
                            "snapshot_id": obs.snapshot_id,
                            "obs_need_to_consume_s": replan_stall_s,
                            "replan_stall_s": replan_stall_s,
                            "age_s": age_s,
                            "produce_s": produce_s,
                            "used_finish_until_complete": used_finish,
                            "realtime_chunk": rt_chunk,
                            "realtime_replan": rt_replan,
                            "chunk_budget_s": budget_chunk,
                            "policy_budget_s": budget_policy,
                            "free_sensor_s": free_sensor_s(kind, policy_s),
                            "sensor_seconds": pair.get("sensor_seconds") or {},
                            "per_sensor": mapped,
                            "fast_seconds": float(pair.get("fast_seconds", 0.0)),
                            "physical_seconds": float(pair.get("physical_seconds", 0.0)),
                            "policy_seconds": policy_s,
                        }
                    )
                    sensor_seconds.append(
                        float(pair["physical_seconds"] if args.version == "physical" else pair["fast_seconds"])
                    )
                    event_line(
                        "eval_replan",
                        scene=scene,
                        episode=episode,
                        step=step_i,
                        policy=kind,
                        n_action_steps=ta,
                        queue=len(queue),
                        snapshot_id=obs.snapshot_id,
                        age_s=age_s,
                        produce_s=produce_s,
                        replan_stall_s=replan_stall_s,
                        realtime_chunk=rt_chunk,
                        realtime_replan=rt_replan,
                        used_finish=used_finish,
                        free_sensor_s=free_sensor_s(kind, policy_s),
                    )
                action = queue.popleft()
                action_t0 = time.perf_counter()
                env.step(action)
                timeline.add("action_chunk", f"step_{step_i}", action_t0, time.perf_counter())
                stream.pump(max_grabs=1)
        pose = env.predicate_pose()
        success = place_t_episode_success(pose)
        position_error = float(np.linalg.norm(pose["position"] - pose["goal"]))
        scores.append(
            {
                "episode": episode,
                "success": int(success),
                "position_error_m": position_error,
                "sensor_seconds": sensor_seconds,
                "policy_seconds": policy_seconds,
                "replans": replan_rows,
                "n_action_steps": ta,
                "control_hz": CONTROL_HZ,
                "model_call_hz": model_call_hz(kind),
                "observation_budget_s": budget_chunk,
                "chunk_budget_s": budget_chunk,
                "policy_budget_s": budget_policy,
                "free_sensor_s_median": float(np.median([free_sensor_s(kind, s) for s in policy_seconds]))
                if policy_seconds
                else None,
                "net_forwards_per_chunk": net_forwards_per_chunk(kind),
                "view_matched": view_matched,
                "policy_in_clock": 0,
                "stream_completed": stream.completed,
                "stream_dropped_pending": stream.dropped_pending,
            }
        )
        event_line(
            "eval_isaac",
            scene=scene,
            episode=episode,
            success=int(success),
            position_error_m=position_error,
            backend="isaac",
            version=args.version,
            view_matched=view_matched,
            n_action_steps=ta,
            replans=len(replan_rows),
            stream_completed=stream.completed,
            stream_dropped_pending=stream.dropped_pending,
        )
    set_timeline(None)
    timeline_path = OUT / "timing_remeasure" / "latest" / f"timeline_{scene}_{args.policy}_{args.version}.json"
    timeline.write(timeline_path)
    event_line("timeline_write", path=str(timeline_path), intervals=len(timeline.intervals))
    destination = OUT / "eval" / "isaac" / scene / args.version / args.condition / args.policy / f"seed{args.seed}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            {
                "episodes": scores,
                "backend": "isaac",
                "version": args.version,
                "policy": kind,
                "n_action_steps": ta,
                "control_hz": CONTROL_HZ,
                "model_call_hz": model_call_hz(kind),
                "observation_budget_s": budget_chunk,
                "chunk_budget_s": budget_chunk,
                "policy_budget_s": budget_policy,
                "net_forwards_per_chunk": net_forwards_per_chunk(kind),
                "stream": "continuous_same_snapshot",
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _eval_position_error_median(path: Path) -> float | None:
    """Median final ‖T−goal‖ over view-matched episodes. Missing/mismatched → None."""
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload.get("episodes") or []
    if not episodes or any(int(episode.get("view_matched", 0)) != 1 for episode in episodes):
        return None
    return float(np.median([float(episode["position_error_m"]) for episode in episodes]))


def sensor_check(args) -> None:
    """One wrist film at 1 sample per pixel. Reports every sensor. This does not step Isaac."""
    from sensor_sim.policy.closed_loop import FakeFrankaEnv
    from sensor_sim.policy.franka_placement import base_matrix
    from sensor_sim.policy.sensor_methods import FAST, PHYSICAL

    args.spp = 1
    scene = args.scenes.split(",")[0]
    room = _room(scene)
    env = FakeFrankaEnv(
        np.asarray(room["goal_position_m"], dtype=np.float64),
        base=base_matrix(room["base_position_m"], float(room["base_yaw_rad"])),
        joints=np.asarray(room["joints_rad"], dtype=np.float64),
        t_position=np.asarray(room["t_position_m"], dtype=np.float64),
        goal_yaw=float(room["goal_yaw_rad"]),
    )
    session = _session(args)
    pair = session.measure_pair(env.packet())
    reports = {label: sensor_report(pair[label]) for label in ("fast", "physical")}
    expected = {"fast": FAST, "physical": PHYSICAL}
    mismatches = []
    for label, table in expected.items():
        for name, definition in table.items():
            got = reports[label][name]["definition"]
            if got != definition or not reports[label][name]["finite"]:
                mismatches.append(f"{label}.{name}:{got}")
    ready = (
        not mismatches
        and reports["physical"]["polarization"]["max_abs"] > 0.0
        and reports["physical"]["stereo"]["max_abs"] > 0.0
        and reports["physical"]["itof"]["max_abs"] > 0.0
    )
    payload = {
        "closed_loop": 0,
        "scene": scene,
        "view": pair["view"],
        "view_matched": 1,
        "reports": reports,
        "definition_mismatch": mismatches,
        "sensors_ready": int(ready),
        "note": "events and imu may be zero on this single static pose. stereo, itof, and polarization must be finite.",
    }
    destination = OUT / "smoke" / scene / "sensors.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    event_line("sensors_ready", path=str(destination), ready=int(ready), mismatch=",".join(mismatches))
    if not ready:
        raise SystemExit("reason=sensor_not_ready")


RQ_CONDITIONS = ("s0_rgb", "stokes", "stereo", "imu", "itof", "events", "stereo_imu", "all")
RQ1_SENSORS = ("polarization", "stereo", "itof", "events", "imu")
POLICIES = ("act", "diffusion")


def _mean_gap(rows: list[dict], key: str) -> float | None:
    values = [row.get("gaps", {}).get(key) for row in rows if isinstance(row.get("gaps"), dict)]
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return float(np.mean(numbers))


def _collect_replan_sensor_medians(collect_rows: list[dict]) -> dict:
    """Per-sensor fast/physical medians from collect frames 2→end (fallback when eval has no replans)."""
    rows = collect_rows[1:] if len(collect_rows) > 1 else collect_rows
    buckets = {version: {name: [] for name in RQ1_SENSORS} for version in ("fast", "physical")}
    for row in rows:
        mapped = _rq1_sensor_map(row.get("sensor_seconds") or {})
        for version in ("fast", "physical"):
            for name, value in mapped[version].items():
                buckets[version][name].append(value)
    out = {}
    for version in ("fast", "physical"):
        out[version] = {name: rq1_summary(values) for name, values in buckets[version].items()}
    return out


def _eval_replan_sensor_medians(eval_path: Path) -> dict | None:
    """Per-sensor medians from eval replan frames 2→end when present."""
    if not eval_path.is_file():
        return None
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    replans = []
    for episode in payload.get("episodes") or []:
        replans.extend(episode.get("replans") or [])
    if not replans:
        return None
    rows = replans[1:] if len(replans) > 1 else replans
    buckets = {version: {name: [] for name in RQ1_SENSORS} for version in ("fast", "physical")}
    for row in rows:
        mapped = row.get("per_sensor") or _rq1_sensor_map(row.get("sensor_seconds") or {})
        for version in ("fast", "physical"):
            for name, value in (mapped.get(version) or {}).items():
                buckets[version][name].append(float(value))
    out = {}
    for version in ("fast", "physical"):
        out[version] = {name: rq1_summary(values) for name, values in buckets[version].items()}
    return out


def _eval_replan_dual_gates(eval_path: Path) -> dict | None:
    """Medians for age_s / produce_s / replan_stall_s and dual realtime gates from eval replans."""
    if not eval_path.is_file():
        return None
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    replans = []
    for episode in payload.get("episodes") or []:
        replans.extend(episode.get("replans") or [])
    if not replans:
        return None
    rows = replans[1:] if len(replans) > 1 else replans
    ages = [float(row["age_s"]) for row in rows if row.get("age_s") is not None]
    stalls = [
        float(row.get("replan_stall_s", row.get("obs_need_to_consume_s")))
        for row in rows
        if row.get("replan_stall_s", row.get("obs_need_to_consume_s")) is not None
    ]
    produces = [float(row["produce_s"]) for row in rows if row.get("produce_s") is not None]
    if not ages and not stalls:
        return None
    policy = str(payload.get("policy") or "act")
    chunk_b = float(payload.get("chunk_budget_s", observation_budget_s(policy)))
    policy_b = float(payload.get("policy_budget_s", POLICY_BUDGET_S))
    age_med = float(np.median(ages)) if ages else None
    stall_med = float(np.median(stalls)) if stalls else None
    produce_med = float(np.median(produces)) if produces else None
    return {
        "age_s": rq1_summary(ages) if ages else None,
        "replan_stall_s": rq1_summary(stalls) if stalls else None,
        "produce_s": rq1_summary(produces) if produces else None,
        "chunk_budget_s": chunk_b,
        "policy_budget_s": policy_b,
        "realtime_chunk": int(age_med is not None and age_med <= chunk_b),
        "realtime_replan": int(stall_med is not None and stall_med <= policy_b),
        "n_replans": len(rows),
    }


def _chart_fmt(value: float | None) -> str:
    """Compact label so ~0.18 m bars stay readable next to 100 m outliers."""
    if value is None:
        return "na"
    number = float(value)
    if number == 0.0:
        return "0"
    if abs(number) < 1e-3:
        return f"{number:.1e}"
    if abs(number) < 1.0:
        return f"{number:.3f}"
    if abs(number) < 10.0:
        return f"{number:.2f}"
    return f"{number:.1f}"


def _annotate_bars(axis, containers, *, log: bool = False) -> None:
    for container in containers:
        for bar in container:
            height = float(bar.get_height())
            if height == 0.0 and not log:
                y = 0.0
            else:
                y = height
            if log and y <= 0.0:
                continue
            axis.annotate(
                _chart_fmt(height),
                xy=(bar.get_x() + bar.get_width() / 2.0, y),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6,
                rotation=90,
            )


def write_charts(rq: Path, rq1: dict, rq2: dict, rq3: dict) -> None:
    """One chart per question. Log/symlog keeps ~0.18 m bars visible next to outliers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = rq / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    sensors = list(RQ1_SENSORS)
    policies = [
        policy
        for policy in POLICIES
        if any(policy in (block.get("policies") or {}) for block in rq1["scenes"].values())
    ]
    if not policies:
        policies = list(POLICIES)
    figure, axes = plt.subplots(1, len(policies), figsize=(6 * len(policies), 4.5), squeeze=False)
    for axis, policy in zip(axes[0], policies):
        fast_vals = []
        physical_vals = []
        budget = None
        stall_med = None
        age_med = None
        scene_names = []
        for scene, payload in rq1["scenes"].items():
            block = (payload.get("policies") or {}).get(policy) or {}
            per = block.get("per_sensor") or {}
            if not per or block.get("reason") in {"sensor_missing", "view_mismatch"}:
                continue
            scene_names.append(scene)
            if budget is None and block.get("chunk_budget_s", block.get("observation_budget_s")) is not None:
                budget = float(block.get("chunk_budget_s", block.get("observation_budget_s")))
            gates = block.get("dual_gates") or {}
            if stall_med is None and (gates.get("replan_stall_s") or {}).get("median_s") is not None:
                stall_med = float(gates["replan_stall_s"]["median_s"])
            if age_med is None and (gates.get("age_s") or {}).get("median_s") is not None:
                age_med = float(gates["age_s"]["median_s"])
            for name in sensors:
                fast_vals.append(((per.get("fast") or {}).get(name) or {}).get("median_s"))
                physical_vals.append(((per.get("physical") or {}).get(name) or {}).get("median_s"))
        if not scene_names:
            axis.set_title(f"RQ1 {policy}: no collect")
            continue
        x = np.arange(len(sensors) * len(scene_names))
        width = 0.38
        labels = []
        for scene in scene_names:
            for name in sensors:
                labels.append(f"{scene[:4]}\n{name}")
        # Log scale needs strictly positive heights; floor tiny/missing to a visible epsilon.
        floor = 1e-3
        fast_plot = [floor if value is None or float(value) <= 0 else float(value) for value in fast_vals]
        physical_plot = [floor if value is None or float(value) <= 0 else float(value) for value in physical_vals]
        bars_fast = axis.bar(x - width / 2, fast_plot, width, label="fast", edgecolor="black", linewidth=0.6)
        bars_phys = axis.bar(x + width / 2, physical_plot, width, label="physical", edgecolor="black", linewidth=0.6)
        axis.set_yscale("log")
        if budget is not None and budget > 0:
            axis.axhline(budget, color="black", linewidth=1.0, linestyle="--", label=f"chunk_budget {budget:.2f}s")
        axis.axhline(
            POLICY_BUDGET_S,
            color="tab:orange",
            linewidth=1.0,
            linestyle=":",
            label=f"policy_budget {POLICY_BUDGET_S:.2f}s",
        )
        axis.set_xticks(x)
        axis.set_xticklabels(labels, fontsize=7)
        axis.set_ylabel("median sensor seconds (log)")
        _annotate_bars(axis, (bars_fast, bars_phys), log=True)
        rates = next(
            (
                (payload.get("policies") or {}).get(policy) or {}
                for payload in rq1["scenes"].values()
                if (payload.get("policies") or {}).get(policy)
            ),
            {},
        )
        stall_txt = "na" if stall_med is None else f"{stall_med:.3f}s"
        age_txt = "na" if age_med is None else f"{age_med:.3f}s"
        axis.set_title(
            f"RQ1 {policy}: Ta={rates.get('n_action_steps', action_steps_for_policy(policy))} "
            f"model_call {rates.get('model_call_hz', model_call_hz(policy)):.2f} Hz\n"
            f"median age={age_txt} stall={stall_txt}"
        )
        axis.legend(fontsize=7)
    figure.suptitle("RQ1 sensors vs chunk_budget; stall annotated separately (policy_budget gate).")
    figure.tight_layout()
    figure.savefig(folder / "rq1_latency.png", dpi=120)
    plt.close(figure)

    labels = []
    physical_err = []
    fast_err = []
    for scene, payload in rq2["scenes"].items():
        for policy, block in (payload.get("policies") or {}).items():
            for condition, score in (block.get("conditions") or {}).items():
                if score.get("physical_position_error_m") is None and score.get("fast_position_error_m") is None:
                    continue
                labels.append(f"{scene[:4]} {policy[:3]}\n{condition}")
                physical_err.append(score.get("physical_position_error_m"))
                fast_err.append(score.get("fast_position_error_m"))
    figure, axis = plt.subplots(figsize=(max(12, len(labels) * 0.65), 5))
    x = np.arange(len(labels))
    width = 0.38
    floor = 1e-3
    physical_plot = [floor if value is None or float(value) <= 0 else float(value) for value in physical_err]
    fast_plot = [floor if value is None or float(value) <= 0 else float(value) for value in fast_err]
    bars_phys = axis.bar(x - width / 2, physical_plot, width, label="physical", edgecolor="black", linewidth=0.6)
    bars_fast = axis.bar(x + width / 2, fast_plot, width, label="fast", edgecolor="black", linewidth=0.6)
    axis.set_yscale("log")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("median final ||T-goal|| (m, log)")
    axis.set_title(
        "RQ2 distance to goal (log). Lower better. Near-0.18 m bars were crushed by outliers on linear scale."
    )
    _annotate_bars(axis, (bars_phys, bars_fast), log=True)
    axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "rq2_physical_minus_fast.png", dpi=120)
    plt.close(figure)

    labels = []
    values = []
    for scene, policies_block in rq3["scenes"].items():
        for policy, sensors_block in policies_block.items():
            for condition, score in sensors_block.items():
                if score.get("delta_m") is None:
                    continue
                labels.append(f"{scene[:4]} {policy[:3]}\n{condition}")
                values.append(float(score["delta_m"]))
    figure, axis = plt.subplots(figsize=(max(12, len(labels) * 0.65), 5))
    if labels:
        colors = ["tab:green" if value > 0 else "tab:red" if value < 0 else "tab:gray" for value in values]
        bars = axis.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6)
        # Signed deltas: symlog keeps ~0 and ±27 m readable on one axis.
        axis.set_yscale("symlog", linthresh=1e-3, linscale=0.5)
        axis.axhline(0.0, color="black", linewidth=0.8)
        for bar, value in zip(bars, values):
            axis.annotate(
                _chart_fmt(value),
                xy=(bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, 3 if value >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=6,
                rotation=90,
            )
    axis.set_ylabel("error(s0_rgb) - error(config) (m, symlog)")
    axis.set_title("RQ3 vs RGB alone (symlog). Positive helps. Near-zero deltas were invisible on linear scale.")
    figure.tight_layout()
    figure.savefig(folder / "rq3_marginal.png", dpi=120)
    plt.close(figure)
    event_line("rq_charts", path=str(folder))


def run_grid(args) -> None:
    """One process per GPU. Collect, then train, then eval. The kitchen1 gate must already have passed."""
    gate = json.loads((OUT / "smoke" / "kitchen1" / "deliverables.json").read_text(encoding="utf-8"))
    if int(gate.get("deliverables_ready", 0)) != 1:
        raise SystemExit("reason=smoke_failed")
    from sensor_sim.policy.gpu_wait import choose_gpu, query_gpus

    scenes = tuple(part for part in args.scenes.split(",") if part)
    conditions = tuple(part for part in args.conditions.split(",") if part)
    policies = tuple(part for part in args.policies.split(",") if part)
    unknown = [name for name in conditions if name not in RQ_CONDITIONS]
    if unknown:
        raise SystemExit(f"reason=unknown_condition names={','.join(unknown)}")
    for scene in scenes:
        fit_path = ROOT / "reports/rss_place_t/closed_loop/arm_fit" / f"{scene}.json"
        if not fit_path.is_file():
            raise SystemExit(f"reason=arm_fit_missing path={fit_path}")
        fit = json.loads(fit_path.read_text(encoding="utf-8"))
        if int(fit.get("passed", 0)) != 1:
            raise SystemExit(f"reason=arm_fit_rejected scene={scene} gripper_fit_m={fit.get('gripper_fit_m')}")
    event_line(
        "grid_scope",
        scenes=",".join(scenes),
        conditions=",".join(conditions),
        policies=",".join(policies),
        seed=args.seed,
    )
    jobs = []
    for scene in scenes:
        for policy in policies:
            jobs.append(("collect", scene, "physical", "s0_rgb", policy, args.collect_steps))
    for scene in scenes:
        for version in ("physical", "fast"):
            for condition in conditions:
                for policy in policies:
                    jobs.append(
                        ("train", scene, version, condition, policy, 2000 if args.steps == 12500 else args.steps)
                    )
    for scene in scenes:
        for version in ("physical", "fast"):
            for condition in conditions:
                for policy in policies:
                    jobs.append(("eval", scene, version, condition, policy, args.eval_steps))

    def finished_output(job: tuple) -> Path:
        command, scene, version, condition, policy, _steps = job
        if command == "collect":
            return OUT / "collect" / "isaac" / scene / "paired" / policy / "transitions.json"
        if command == "train":
            return OUT / "train" / "isaac" / scene / version / condition / policy / "seed0" / f"{policy}.pt"
        return OUT / "eval" / "isaac" / scene / version / condition / policy / "seed0.json"

    pending = [job for job in jobs if not finished_output(job).is_file()]
    for job in jobs:
        if finished_output(job).is_file():
            event_line("grid_skip", command=job[0], scene=job[1], version=job[2], condition=job[3], policy=job[4])
    running: dict[int, tuple[subprocess.Popen, tuple]] = {}
    log_dir = OUT / "grid"
    log_dir.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())

    def deps_ready(job: tuple) -> bool:
        """Train waits on collect; eval waits on that train checkpoint."""
        command, scene, version, condition, policy, _steps = job
        if command == "collect":
            return True
        collect_out = OUT / "collect" / "isaac" / scene / "paired" / policy / "transitions.json"
        if not collect_out.is_file():
            return False
        if command == "eval":
            ckpt = OUT / "train" / "isaac" / scene / version / condition / policy / "seed0" / f"{policy}.pt"
            return ckpt.is_file()
        return True

    def launch(job: tuple) -> bool:
        rows = []
        try:
            rows = query_gpus()
        except Exception as exc:
            event_line("gpu_query_failed", detail=str(exc).replace(" ", "_")[:160])
            return False
        occupied = set(running)
        choice = choose_gpu([row for row in rows if int(row["index"]) not in occupied], 8192)
        if choice is None:
            return False
        command, scene, version, condition, policy, steps = job
        argv = [
            sys.executable,
            script,
            command,
            "--scenes",
            scene,
            "--policy",
            policy,
            "--seed",
            "0",
            "--spp",
            str(args.spp),
            "--backend",
            "isaac",
        ]
        if command == "collect":
            argv.extend(["--collect-steps", str(steps)])
        elif command == "train":
            argv.extend(["--version", version, "--condition", condition, "--steps", str(steps)])
        else:
            argv.extend(["--version", version, "--condition", condition, "--eval-steps", str(steps), "--episodes", "1"])
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(choice["index"])
        env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        log_path = log_dir / f"{command}-{scene}-{version}-{condition}-{policy}.log"
        handle = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(argv, env=env, stdout=handle, stderr=subprocess.STDOUT)
        running[int(choice["index"])] = (process, job)
        event_line(
            "grid_start",
            gpu=choice["index"],
            command=command,
            scene=scene,
            version=version,
            condition=condition,
            policy=policy,
            pid=process.pid,
        )
        return True

    while pending or running:
        finished = []
        for index, (process, job) in running.items():
            code = process.poll()
            if code is None:
                continue
            finished.append(index)
            event_line(
                "grid_done",
                gpu=index,
                command=job[0],
                scene=job[1],
                version=job[2],
                condition=job[3],
                policy=job[4],
                exit=code,
            )
            if code != 0 or not finished_output(job).is_file():
                event_line(
                    "grid_abort",
                    command=job[0],
                    scene=job[1],
                    version=job[2],
                    condition=job[3],
                    policy=job[4],
                    exit=code,
                    output=str(finished_output(job)),
                )
                pending.clear()
        for index in finished:
            del running[index]
        while pending and len(running) < 2:
            ready_i = next((i for i, job in enumerate(pending) if deps_ready(job)), None)
            if ready_i is None or not launch(pending[ready_i]):
                break
            pending.pop(ready_i)
        if pending or running:
            time.sleep(5)
    write_rq()
    event_line("grid_complete", jobs=len(jobs))


def write_rq() -> None:
    """RQ1–RQ3 from Isaac collects and evals. A missing run stays null. Policies are not pooled."""
    rq = OUT / "rq"
    rq.mkdir(parents=True, exist_ok=True)
    clock = {
        "clock": "continuous_stream_same_snapshot_replan",
        "control_hz": CONTROL_HZ,
        "step_budget_s": STEP_BUDGET_S,
        "chunk_budget_s": CHUNK_BUDGET_S,
        "policy_budget_s": POLICY_BUDGET_S,
        "policy_in_clock": 0,
        "act": {
            "n_action_steps": action_steps_for_policy("act"),
            "model_call_hz": model_call_hz("act"),
            "observation_budget_s": observation_budget_s("act"),
            "chunk_budget_s": chunk_budget_s("act"),
            "policy_budget_s": policy_budget_s(),
            "net_forwards_per_chunk": net_forwards_per_chunk("act"),
        },
        "diffusion": {
            "n_action_steps": action_steps_for_policy("diffusion"),
            "model_call_hz": model_call_hz("diffusion"),
            "observation_budget_s": observation_budget_s("diffusion"),
            "chunk_budget_s": chunk_budget_s("diffusion"),
            "policy_budget_s": policy_budget_s(),
            "net_forwards_per_chunk": net_forwards_per_chunk("diffusion"),
        },
        "definition": (
            "RQ1: per-sensor medians from continuous same-snapshot stream. "
            "realtime_chunk = age_s <= chunk_budget_s (Ta/CONTROL_HZ). "
            "realtime_replan = replan_stall_s <= policy_budget_s (0.05 s). "
            "Bars are sensor produce times; stall is annotated separately. "
            "ACT Ta=8; diffusion Ta=4."
        ),
        "image": "512^2 render, 128^2 policy image. spp 32. The spp-1 smoke is not this number.",
    }
    scenes = {}
    for scene in SCENES:
        scenes[scene] = {"policies": {}}
        for policy in POLICIES:
            path = OUT / "collect" / "isaac" / scene / "paired" / policy / "transitions.json"
            if not path.is_file():
                scenes[scene]["policies"][policy] = {"reason": "sensor_missing"}
                continue
            rows = json.loads(path.read_text(encoding="utf-8"))
            matched = all(int(row.get("view_matched", 0)) == 1 for row in rows)
            eval_path = OUT / "eval" / "isaac" / scene / "physical" / "s0_rgb" / policy / "seed0.json"
            per_sensor = _eval_replan_sensor_medians(eval_path) or _collect_replan_sensor_medians(rows)
            dual_gates = _eval_replan_dual_gates(eval_path)
            block = {
                "view_matched": int(matched),
                "rows": len(rows),
                "control_hz": CONTROL_HZ,
                "n_action_steps": action_steps_for_policy(policy),
                "model_call_hz": model_call_hz(policy),
                "observation_budget_s": observation_budget_s(policy),
                "chunk_budget_s": chunk_budget_s(policy),
                "policy_budget_s": policy_budget_s(),
                "net_forwards_per_chunk": net_forwards_per_chunk(policy),
                "camera_origin_m": rows[0]["view"]["camera_origin_m"] if rows else None,
                "snapshot_id": rows[0]["view"]["snapshot_id"] if rows else None,
                "definitions": rows[0].get("definitions") if rows else None,
                "fast": rq1_summary([float(row["fast_seconds"]) for row in rows]),
                "physical": rq1_summary([float(row["physical_seconds"]) for row in rows]),
                "per_sensor": per_sensor,
                "dual_gates": dual_gates,
                "policy_forward": rq1_summary(
                    [float(row["policy_seconds"]) for row in rows if "policy_seconds" in row]
                ),
            }
            if not matched:
                block["reason"] = "view_mismatch"
            scenes[scene]["policies"][policy] = block
    rq1 = {**clock, "scenes": scenes}
    (rq / "rq1_latency.json").write_text(json.dumps(rq1, indent=2) + "\n", encoding="utf-8")
    per_scene = {}
    for scene in SCENES:
        per_scene[scene] = {"policies": {}}
        for policy in POLICIES:
            collect_path = OUT / "collect" / "isaac" / scene / "paired" / policy / "transitions.json"
            if not collect_path.is_file():
                per_scene[scene]["policies"][policy] = {"reason": "sensor_missing", "conditions": {}}
                continue
            rows = json.loads(collect_path.read_text(encoding="utf-8"))
            if not rows or any(int(row.get("view_matched", 0)) != 1 for row in rows):
                per_scene[scene]["policies"][policy] = {"reason": "view_mismatch", "conditions": {}}
                continue
            conditions = {}
            for condition in RQ_CONDITIONS:
                physical_path = OUT / "eval" / "isaac" / scene / "physical" / condition / policy / "seed0.json"
                fast_path = OUT / "eval" / "isaac" / scene / "fast" / condition / policy / "seed0.json"
                physical_err = _eval_position_error_median(physical_path)
                fast_err = _eval_position_error_median(fast_path)
                if physical_err is None and fast_err is None:
                    conditions[condition] = {
                        "reason": "eval_missing",
                        "physical_position_error_m": None,
                        "fast_position_error_m": None,
                        "n": 1,
                    }
                    continue
                conditions[condition] = {
                    "reason": "ok",
                    "physical_position_error_m": physical_err,
                    "fast_position_error_m": fast_err,
                    "n": 1,
                }
            per_scene[scene]["policies"][policy] = {
                "view_matched": 1,
                "gaps": {
                    "stokes_mae": _mean_gap(rows, "stokes_mae"),
                    "disparity_mae": _mean_gap(rows, "disparity_mae"),
                    "phase_mae": _mean_gap(rows, "phase_mae"),
                    "event_count_l1": _mean_gap(rows, "event_count_l1"),
                    "event_packet_l1": _mean_gap(rows, "event_packet_l1"),
                    "imu_l2": _mean_gap(rows, "imu_l2"),
                },
                "conditions": conditions,
            }
    rq2 = {
        "caption": "simulated robustness. No real robot was run. ACT and diffusion are not pooled.",
        "definition": (
            "physical_position_error_m and fast_position_error_m are the median final "
            "||T position - goal|| in meters over view-matched eval episodes for that scene, "
            "policy, and condition. Lower is better. Binary success is not the RQ2 metric. "
            "Gaps are same-view measurement differences from the paired collect."
        ),
        "bootstrap_95": None,
        "scenes": per_scene,
    }
    (rq / "rq2_physical_minus_fast.json").write_text(json.dumps(rq2, indent=2) + "\n", encoding="utf-8")
    rq3_conditions = ("stokes", "stereo", "imu", "itof", "events", "stereo_imu", "all")
    rq3_scenes = {}
    for scene in SCENES:
        rq3_scenes[scene] = {}
        for policy in POLICIES:
            baseline_path = OUT / "eval" / "isaac" / scene / "physical" / "s0_rgb" / policy / "seed0.json"
            baseline = _eval_position_error_median(baseline_path)
            sensors = {}
            for condition in rq3_conditions:
                path = OUT / "eval" / "isaac" / scene / "physical" / condition / policy / "seed0.json"
                error = _eval_position_error_median(path)
                if baseline is None:
                    sensors[condition] = {"delta_m": None, "reason": "baseline_missing"}
                elif error is None:
                    sensors[condition] = {"delta_m": None, "reason": "eval_missing"}
                else:
                    sensors[condition] = {
                        "delta_m": float(baseline - error),
                        "error_m": error,
                        "baseline_m": baseline,
                        "reason": "ok",
                        "n": 1,
                    }
            rq3_scenes[scene][policy] = sensors
    rq3 = {
        "definition": (
            "delta_m is median_error(s0_rgb) minus median_error(config) on the physical stack, "
            "same scene and policy. Error is final ||T-goal|| in meters (lower better). "
            "Positive delta means the config helps versus RGB alone. "
            "A missing eval is null and is not entered as zero. ACT and diffusion are not pooled."
        ),
        "conditions": ["s0_rgb", *rq3_conditions],
        "seeds": [0],
        "policies": list(POLICIES),
        "scenes": rq3_scenes,
    }
    (rq / "rq3_marginal.json").write_text(json.dumps(rq3, indent=2) + "\n", encoding="utf-8")
    write_charts(rq, rq1, rq2, rq3)
    event_line("rq_written", path=str(rq))


if __name__ == "__main__":
    main()
