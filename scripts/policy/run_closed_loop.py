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

from sensor_sim.policy.closed_loop import (  # noqa: E402
    CHUNK_BUDGET_S,
    CONTROL_TICKS,
    PHYSICS_DT,
    POLICY_SENSORS,
    SCENES,
    STEP_BUDGET_S,
    ClosedLoopError,
    SensorSession,
    bootstrap_interval,
    bundle_dir,
    bundle_meshes,
    chunks_from_episode,
    collect_episode,
    condition_spec,
    release_sensors,
    sensor_report,
    require_bundle,
    require_policy_rgb,
    require_reuse_graph,
    rq1_summary,
    write_bundle,
)
from sensor_sim.policy.place_t_log import event_line  # noqa: E402
from sensor_sim.policy.tasks import place_t_episode_success  # noqa: E402

BLENDER = Path("/home/cmoore/sensor_sim/tools/blender-5.0.1-linux-x64/blender")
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
    isaac = Path("/home/cmoore/isaacsim/python.sh")
    if not isaac.is_file():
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
            "/home/cmoore/visionsim",
            env.get("PYTHONPATH", ""),
        ]
    )
    event_line("isaac_python", path=str(isaac), cuda=env.get("CUDA_VISIBLE_DEVICES"))
    os.execve(str(isaac), [str(isaac), *sys.argv], env)


def main() -> None:
    _reexec_isaac()
    parser = argparse.ArgumentParser(description="Closed-loop Franka place_t.")
    parser.add_argument("command", choices=("export-bundles", "sensors", "smoke", "collect", "train", "eval", "rq", "grid", "contact-probe"))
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
    parser.add_argument("--conditions", default="s0_rgb,polarization,stereo,imu,itof,events")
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
            [str(BLENDER), "--background", "--python", str(ROOT / "scripts/policy/export_place_bundle_blender.py"), "--", str(blend), str(extracted)],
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
    from sensor_sim.policy.franka_isaac import IsaacFrankaEnv

    from sensor_sim.policy.franka_isaac import load_setup_tee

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
        event_line("isaac_unavailable", python=sys.executable, detail=type(exc).__name__ + ":" + str(exc).replace(" ", "_")[:240])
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
        path_integrator = {"type": "path"}
        integrator = {"type": "aov", "aovs": "depth:depth,albedo:albedo", "integrator": path_integrator}
        if self.scene.get("integrator", {}).get("reuse_graph"):
            integrator["reuse_graph"] = True
        self.rgb_scene["integrator"] = integrator
        self.apply = apply_snapshot
        self.render_stokes = render_wrist_products
        self.render_rgb = render_rgb_products
        self.spp = int(spp)
        self.folder = OUT / "frames" / scene
        self.folder.mkdir(parents=True, exist_ok=True)
        event_line("mitsuba_wrist", scene=scene, spp=self.spp, bundle=str(bundle), urdf="panda_arm_hand", tee=str(obj))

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
        samples = self.spp if spp is None else int(spp)
        if camera == "polarization":
            self.apply(self.scene, payload)
            path = self.folder / f"{packet['snapshot_id']}-stokes.exr"
            return self.render_stokes(self.scene, path, samples, int(packet["physics_step"]))
        self.apply(self.rgb_scene, payload)
        return self.render_rgb(self.rgb_scene, samples, int(packet["physics_step"]))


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
    """One kitchen approach. No Mitsuba, no transitions file, no grid.

    Exits with reason=contact_missed when every push leaves the T within 1 mm.
    A non-finite joint read raises reason=joint_nonfinite from the tracker.
    """
    from sensor_sim.policy.closed_loop import scripted_push

    env = _env(args)
    env.reset(args.seed)
    moved = 0.0
    for index in range(6):
        packet = env.packet()
        command = scripted_push(packet)
        event_line(
            "contact_probe_command",
            index=index,
            action=",".join(f"{float(value):.6g}" for value in command),
        )
        stepped = env.step(command)
        moved = max(moved, float(stepped["t_delta_m"]))
        event_line("contact_probe_step", index=index, t_delta_m=stepped["t_delta_m"], pinch_gap_m=stepped.get("pinch_gap_m"))
    event_line("contact_probe_done", t_delta_max_m=moved)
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
        stored = images if stored is None else {key: np.concatenate([stored[key], value]) for key, value in images.items()}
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
    """Two Isaac steps at 1 sample per pixel. Writes the deliverable checks."""
    args.smoke = True
    args.spp = 1
    scene = args.scenes.split(",")[0]
    env = _env(args)
    session = _session(args)
    rows, images = collect_episode(
        env, version="physical", steps=2, seed=args.seed, session=session, policy=_actor("act")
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
    ready = (
        report["view_matched"] == 1
        and report["physics_ticks"] == CONTROL_TICKS
        and report["rgb_fast_max"] > 1e-8
        and report["rgb_physical_max"] > 1e-8
        and report["policy_in_clock"] == 0
        and max(report["hand_delta_m"]) <= 1.2
        and max(report["t_delta_m"]) > 0.0
        and tuple(report["joint_names"])[:7] == ("panda_joint1", "panda_joint2", "panda_joint3", "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7")
        and physical_defs["imu"] == "visionsim_emulate_imu"
        and physical_defs["itof"] == "visionsim_simulate_measurements"
        and physical_defs["events"] == "visionsim_generate_events"
        and physical_defs["stereo"] == "mitsuba_stereo_pair"
        and int(images["physical_itof"].shape[1]) == 4
        and int(images["physical_events_packet"].shape[-1]) == 4
        and abs(float(report["stereo_baseline_m"]) - 0.065) < 1e-6
        and report["imu_max_abs"] > 0.0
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
    return OUT / "train" / "isaac" / scene / args.version / args.condition / args.policy / f"seed{args.seed}" / f"{args.policy}.pt"


def train(args) -> None:
    if args.backend != "isaac":
        event_line("fake_rejected", backend=args.backend)
        raise SystemExit("reason=fake_rejected")
    import torch

    from sensor_sim.policy.nets import PolicyNet
    from sensor_sim.policy.sensor_fusion import action_stats, scale_action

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
    event_packet = torch.tensor(observations[f"{prefix}_events_packet"][:count], dtype=torch.float32) if "events" in sensors else None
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
    event_line("train", scene=scene, steps=args.steps, loss=last, backend="isaac", version=args.version, condition=args.condition, loop="closed", rgb_max=metrics["rgb_max"])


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
        event_line("checkpoint_sensors", path=str(checkpoint), sensors=",".join(blob.get("sensors", [])), condition=args.condition)
        raise SystemExit("reason=checkpoint_sensors")
    model = PolicyNet(blob["kind"], use_second=bool(blob.get("use_second")), sensors=sensors, dropout=0.0)
    model.load_state_dict(blob["state"])
    model.eval()
    return model, blob


def _policy_action(model, blob, packet: dict, measurements: dict, *, allow_dark: bool = False) -> np.ndarray:
    """First action of the chunk. The image is the wrist observation."""
    import torch

    from sensor_sim.policy.sensor_fusion import unscale_action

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
    with torch.no_grad():
        chunk = model.sample_chunk(rgb, state, extra=second, extras=extras, imu=imu, event_packet=event_packet)
        action = unscale_action(chunk[:, 0], blob["mean"], blob["std"])[0]
    return action.numpy()


def evaluate(args) -> None:
    scene = args.scenes.split(",")[0]
    env = _env(args)
    session = _session(args)
    model, blob = _load_policy(args)
    episodes = 2 if args.smoke else int(args.episodes)
    steps = 20 if args.smoke else int(args.eval_steps)
    scores = []
    for episode in range(episodes):
        env.reset(args.seed + episode)
        session.begin_episode()
        sensor_seconds = []
        policy_seconds = []
        view_matched = 1
        for _step in range(steps):
            packet = env.packet()
            pair = session.measure_pair(packet, versions=(args.version,))
            measurements = pair[args.version]
            released = release_sensors(
                measurements,
                t_start=packet["time_s"] - CONTROL_TICKS * PHYSICS_DT,
                t_end=packet["time_s"],
            )
            if released["observation"] is None:
                event_line("eval_isaac", scene=scene, episode=episode, reason="sync_incomplete")
                break
            if pair["view"]["snapshot_id"] != packet["snapshot_id"]:
                view_matched = 0
            policy_started = time.perf_counter()
            action = _policy_action(model, blob, packet, measurements, allow_dark=args.version == "fast")
            policy_seconds.append(time.perf_counter() - policy_started)
            env.step(action)
            sensor_seconds.append(pair["physical_seconds"] if args.version == "physical" else pair["fast_seconds"])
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
                "view_matched": view_matched,
                "policy_in_clock": 0,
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
        )
    destination = OUT / "eval" / "isaac" / scene / args.version / args.condition / args.policy / f"seed{args.seed}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"episodes": scores, "backend": "isaac", "version": args.version}) + "\n", encoding="utf-8")


def _eval_success_rate(path: Path) -> float | None:
    """Fraction of episodes that pass. A missing file or a mismatched view returns None."""
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    episodes = payload.get("episodes") or []
    if not episodes or any(int(episode.get("view_matched", 0)) != 1 for episode in episodes):
        return None
    return float(sum(int(episode["success"]) for episode in episodes) / len(episodes))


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


RQ_CONDITIONS = ("s0_rgb", "stokes", "stereo", "imu", "itof", "events")
POLICIES = ("act", "diffusion")


def _mean_gap(rows: list[dict], key: str) -> float | None:
    values = [row.get("gaps", {}).get(key) for row in rows if isinstance(row.get("gaps"), dict)]
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return float(np.mean(numbers))


def _sensor_columns(rows: list[dict]) -> dict:
    keys = (
        "polarization",
        "stereo_left",
        "stereo_right",
        "itof",
        "events",
        "fast_polarization",
        "fast_stereo_left",
        "fast_stereo_right",
        "fast_itof",
        "fast_events",
    )
    columns = {}
    for key in keys:
        samples = [float(row["sensor_seconds"][key]) for row in rows if key in (row.get("sensor_seconds") or {})]
        columns[key] = None if not samples else rq1_summary(samples)
    return columns


def write_charts(rq: Path, rq1: dict, rq2: dict, rq3: dict) -> None:
    """One chart per question. A missing score is left blank."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = rq / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    labels = []
    medians = []
    for scene, payload in rq1["scenes"].items():
        for policy, block in (payload.get("policies") or {}).items():
            summary = (block or {}).get("physical") or {}
            if summary.get("median_s") is None:
                continue
            labels.append(f"{scene}\n{policy}")
            medians.append(summary["median_s"])
    figure, axis = plt.subplots(figsize=(8, 3))
    if labels:
        axis.bar(labels, medians)
    axis.axhline(0.05, color="black", linewidth=0.8)
    axis.set_ylabel("median sensor seconds, frames 2-end")
    axis.set_title("RQ1 sensor clock. Policy time is not in these bars.")
    figure.tight_layout()
    figure.savefig(folder / "rq1_latency.png", dpi=120)
    plt.close(figure)

    labels = []
    values = []
    for scene, payload in rq2["scenes"].items():
        for policy, block in (payload.get("policies") or {}).items():
            for condition, score in (block.get("conditions") or {}).items():
                if score.get("paired_mean") is None:
                    continue
                labels.append(f"{scene[:4]} {policy[:3]}\n{condition}")
                values.append(score["paired_mean"])
    figure, axis = plt.subplots(figsize=(12, 3))
    if labels:
        axis.bar(labels, values)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("physical success minus fast success")
    axis.set_title("RQ2 place predicate. n=1 episode, one seed. Not a confidence interval.")
    figure.tight_layout()
    figure.savefig(folder / "rq2_physical_minus_fast.png", dpi=120)
    plt.close(figure)

    labels = []
    values = []
    for scene, policies in rq3["scenes"].items():
        for policy, sensors in policies.items():
            for condition, score in sensors.items():
                if score.get("mean") is None:
                    continue
                labels.append(f"{scene[:4]} {policy[:3]}\n{condition}")
                values.append(score["mean"])
    figure, axis = plt.subplots(figsize=(12, 3))
    if labels:
        axis.bar(labels, values)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("success minus s0_rgb")
    axis.set_title("RQ3 marginal sensor. Missing evals are omitted, not drawn as zero.")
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
    event_line("grid_scope", scenes=",".join(scenes), conditions=",".join(conditions), policies=",".join(policies), seed=args.seed)
    jobs = []
    for scene in scenes:
        for policy in policies:
            jobs.append(("collect", scene, "physical", "s0_rgb", policy, args.collect_steps))
    for scene in scenes:
        for version in ("physical", "fast"):
            for condition in conditions:
                for policy in policies:
                    jobs.append(("train", scene, version, condition, policy, 2000 if args.steps == 12500 else args.steps))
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
            "32",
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
        event_line("grid_start", gpu=choice["index"], command=command, scene=scene, version=version, condition=condition, policy=policy, pid=process.pid)
        return True

    while pending or running:
        finished = []
        for index, (process, job) in running.items():
            code = process.poll()
            if code is None:
                continue
            finished.append(index)
            event_line("grid_done", gpu=index, command=job[0], scene=job[1], version=job[2], condition=job[3], policy=job[4], exit=code)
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
        while pending and len(running) < 2 and launch(pending[0]):
            pending.pop(0)
        if pending or running:
            time.sleep(5)
    write_rq()
    event_line("grid_complete", jobs=len(jobs))


def write_rq() -> None:
    """RQ1–RQ3 from Isaac collects and evals. A missing run stays null. Policies are not pooled."""
    rq = OUT / "rq"
    rq.mkdir(parents=True, exist_ok=True)
    clock = {
        "clock": "sensor_only_frames_2_end",
        "step_budget_s": STEP_BUDGET_S,
        "chunk_budget_s": CHUNK_BUDGET_S,
        "policy_in_clock": 0,
        "fast_seconds": "fast simulator time, including spp-1 renders. Not the Stokes film.",
        "physical_seconds": "polarization, two stereo cameras, iToF depth, event intensity, plus VisionSIM.",
        "realtime_20hz": "1 when the median of frames 2 through the end is at most step_budget_s (0.05 s).",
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
            block = {
                "view_matched": int(matched),
                "rows": len(rows),
                "camera_origin_m": rows[0]["view"]["camera_origin_m"] if rows else None,
                "snapshot_id": rows[0]["view"]["snapshot_id"] if rows else None,
                "definitions": rows[0].get("definitions") if rows else None,
                "fast": rq1_summary([float(row["fast_seconds"]) for row in rows]),
                "physical": rq1_summary([float(row["physical_seconds"]) for row in rows]),
                "render": rq1_summary([float(row["render_seconds"]) for row in rows]),
                "policy_forward": rq1_summary([float(row["policy_seconds"]) for row in rows if "policy_seconds" in row]),
                "columns": _sensor_columns(rows),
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
                if not physical_path.is_file() or not fast_path.is_file():
                    conditions[condition] = {"reason": "eval_missing", "paired_mean": None, "n": 1}
                    continue
                left = json.loads(physical_path.read_text())["episodes"]
                right = json.loads(fast_path.read_text())["episodes"]
                diffs = [float(item["success"]) - float(other["success"]) for item, other in zip(left, right, strict=False)]
                conditions[condition] = {
                    "reason": "ok",
                    "paired_mean": float(np.mean(diffs)) if diffs else None,
                    "n": len(diffs),
                    "position_error_m_median": float(np.median([float(item["position_error_m"]) for item in left])) if left else None,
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
            "paired_mean is the mean over eval episodes of physical_success minus fast_success "
            "for that scene, policy, and condition. Success is the place predicate: "
            "||T position - goal|| <= 0.005 m, wrapped yaw difference <= 15 degrees, and the gripper open. "
            "n=1 episode and one seed. No confidence interval is reported. "
            "Gaps are same-view measurement differences from the paired collect."
        ),
        "bootstrap_95": None,
        "scenes": per_scene,
    }
    (rq / "rq2_physical_minus_fast.json").write_text(json.dumps(rq2, indent=2) + "\n", encoding="utf-8")
    rq3_conditions = ("stokes", "stereo", "imu", "itof", "events")
    rq3_scenes = {}
    for scene in SCENES:
        rq3_scenes[scene] = {}
        for policy in POLICIES:
            baseline_path = OUT / "eval" / "isaac" / scene / "physical" / "s0_rgb" / policy / "seed0.json"
            baseline = _eval_success_rate(baseline_path)
            sensors = {}
            for condition in rq3_conditions:
                path = OUT / "eval" / "isaac" / scene / "physical" / condition / policy / "seed0.json"
                rate = _eval_success_rate(path)
                if baseline is None:
                    sensors[condition] = {"mean": None, "reason": "baseline_missing"}
                elif rate is None:
                    sensors[condition] = {"mean": None, "reason": "eval_missing"}
                else:
                    sensors[condition] = {"mean": rate - baseline, "success": rate, "baseline": baseline, "reason": "ok", "n": 1}
            rq3_scenes[scene][policy] = sensors
    rq3 = {
        "definition": (
            "mean is the physical-version success rate of wrist RGB plus that one sensor, minus the "
            "s0_rgb success rate, on the same scene and the same policy. Success is the place_t predicate: "
            "at the last control step, ||T position - goal|| <= 0.005 m, wrapped yaw difference <= 15 degrees, "
            "and the gripper open. n=1 episode, one seed. No confidence interval is reported. "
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
