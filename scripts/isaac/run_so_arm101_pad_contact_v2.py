"""CPU contact fixture for the geometry-qualified jaw pieces.

One case per process: ``none``, ``fixed``, ``moving``, or ``both``. The cube
is placed before reset and is not teleported during the measurement.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
REFERENCE = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0]
TIMESTEP_S = 1.0 / 120.0
STEPS = 120


def main() -> int:
    case = sys.argv[1] if len(sys.argv) > 1 else "none"
    if case not in {"none", "fixed", "moving", "both"}:
        raise SystemExit("reason=case")
    prepared = _prepare(case)
    if not prepared["accepted"]:
        path = OUT / f"stage2_contact_{case}.json"
        path.write_text(json.dumps({"status": "blocked", "reason": "jaw_geometry_not_accepted", "case": case}, indent=2) + "\n")
        print(f"event=pad_contact case={case} status=blocked", flush=True)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    report = {"status": "failed", "case": case, "fixture_joint_rad": REFERENCE, "label": "geometry_fixture_not_a_task_pose"}
    try:
        report.update(_run(case, prepared))
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        path = OUT / f"stage2_contact_{case}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=pad_contact case={case} status={report['status']} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report["status"] in {"passed", "measured"} else 1


def _prepare(case: str) -> dict:
    from sensor_sim.scene_gen.jaw_collision import jaw_variants, pad_link_pieces
    from sensor_sim.scene_gen.pad_surface import REFERENCE_JOINTS
    from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH, gripper_command

    model = load_urdf(URDF_PATH)
    command = gripper_command(model)["command_rad"]
    geometry = jaw_variants(model, command)
    pieces = pad_link_pieces(model, command) if geometry["accepted"] else []
    values = model.controlled_positions(list(REFERENCE_JOINTS))
    transforms = model.link_transforms(values)
    centers = {}
    for piece in pieces:
        world = np.asarray(piece["points_m"]) @ transforms[piece["link"]][:3, :3].T + transforms[piece["link"]][:3, 3]
        centers.setdefault(piece["jaw"], []).append(world.mean(axis=0))
    fixed = np.mean(centers.get("fixed", [np.zeros(3)]), axis=0)
    moving = np.mean(centers.get("moving", [np.zeros(3)]), axis=0)
    if case == "none":
        center = np.array([2.0, 0.0, 1.0])
        size = 0.02
    elif case == "fixed":
        center = np.asarray(centers["fixed"][0])
        size = 0.02
    elif case == "moving":
        center = np.asarray(centers["moving"][0])
        size = 0.02
    else:
        center = 0.5 * (fixed + moving)
        size = 0.08
    return {
        "accepted": bool(geometry["accepted"]),
        "pieces": pieces,
        "cube_center_m": center.tolist(),
        "cube_size_m": size,
        "geometry_status": geometry["status"],
        "pad_deviation_m": {name: geometry["jaws"][name]["pad_deviation_max_m"] for name in geometry["jaws"]},
        "command_used_for_pieces_rad": command,
        "reference_matches_pad_module": list(REFERENCE_JOINTS) == list(REFERENCE),
    }


class _Callback:
    def __init__(self):
        self.events = []
        self.step = 0

    def __call__(self, headers, data):
        from pxr import PhysicsSchemaTools

        for header in headers:
            contacts = []
            offset = int(header.contact_data_offset)
            count = int(header.num_contact_data)
            for index in range(offset, min(offset + count, offset + 2)):
                item = data[index]
                contacts.append(
                    {
                        "position": [float(item.position[i]) for i in range(3)],
                        "normal": [float(item.normal[i]) for i in range(3)],
                        "impulse": [float(item.impulse[i]) for i in range(3)],
                    }
                )
            self.events.append(
                {
                    "type": str(header.type),
                    "collider0": str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                    "collider1": str(PhysicsSchemaTools.intToSdfPath(header.collider1)),
                    "step": self.step,
                    "contacts": contacts,
                }
            )


def _run(case: str, prepared: dict) -> dict:
    import copy

    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
    from isaaclab.sim.schemas import schemas_cfg
    from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    robot_cfg = copy.deepcopy(SO_ARM101_CFG)
    robot_cfg.prim_path = "/World/Robot"
    robot_cfg.init_state.pos = (0.0, 0.0, 0.0)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
    robot = Articulation(robot_cfg)
    center = prepared["cube_center_m"]
    size = float(prepared["cube_size_m"])
    cube = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Probe",
            spawn=sim_utils.CuboidCfg(
                size=(size, size, size),
                rigid_props=schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=True),
                mass_props=schemas_cfg.MassPropertiesCfg(mass=0.05),
                collision_props=schemas_cfg.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(center), rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    created = _author_pieces(stage, prepared["pieces"], UsdGeom, UsdPhysics, Gf)
    _disable_source_jaws(stage, UsdPhysics)
    sim.reset()
    readback = _read_approximations(stage, created, UsdPhysics)
    if created:
        matrix = UsdGeom.Mesh(stage.GetPrimAtPath(created[0])).ComputeLocalToWorldTransform(0)
        point = prepared["pieces"][0]["points_m"][0]
        world = matrix.Transform(Gf.Vec3d(*point))
        report_bound = [float(world[0]), float(world[1]), float(world[2])]
    else:
        report_bound = None
    joint_ids, names = robot.find_joints(list(JOINTS), preserve_order=True)
    state = torch.tensor([REFERENCE], dtype=torch.float32, device=robot.device)
    robot.write_joint_state_to_sim(state, torch.zeros_like(state), joint_ids=joint_ids)
    robot.reset()
    placed = _place_probe(stage, cube, case, prepared, created, UsdGeom, Gf)
    api = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath("/World/Probe"))
    api.CreateThresholdAttr(0.0)
    callback = _Callback()
    subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)
    for step in range(STEPS):
        callback.step = step
        robot.set_joint_position_target(state, joint_ids=joint_ids)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(TIMESTEP_S)
        cube.update(TIMESTEP_S)
    pad_events = [event for event in callback.events if "pad_piece" in event["collider0"] or "pad_piece" in event["collider1"]]
    wrist = [event for event in pad_events if "sts3215" in event["collider0"] + event["collider1"] or "wrist_roll_pitch" in event["collider0"] + event["collider1"]]
    fixed_hits = [event for event in pad_events if "gripper_link" in event["collider0"] or "gripper_link" in event["collider1"]]
    moving_hits = [event for event in pad_events if "moving_jaw" in event["collider0"] or "moving_jaw" in event["collider1"]]
    both_steps = sorted({event["step"] for event in fixed_hits} & {event["step"] for event in moving_hits})
    duration = len(both_steps) * TIMESTEP_S
    status, reason = _judge(case, fixed_hits, moving_hits, duration, wrist)
    return {
        "status": status,
        "reason": reason,
        "simulation_device": str(getattr(sim, "device", "cpu")),
        "piece_count": len(created),
        "approximation_readback": readback[:8],
        "approximation_readback_count": len(readback),
        "threshold_readback": float(api.GetThresholdAttr().Get()),
        "subscription_retained": subscription is not None and callback is not None,
        "event_count": len(callback.events),
        "pad_event_count": len(pad_events),
        "fixed_pad_event_count": len(fixed_hits),
        "moving_pad_event_count": len(moving_hits),
        "bilateral_duration_s": duration,
        "wrist_or_servo_event_count": len(wrist),
        "sample_events": pad_events[:4],
        "first_piece_translation_m": report_bound,
        "probe_placed_m": placed,
        "cube_center_m": prepared["cube_center_m"],
        "cube_size_m": prepared["cube_size_m"],
        "pad_deviation_m": prepared["pad_deviation_m"],
        "joint_names": list(names),
        "teleported_during_measurement": False,
    }


def _judge(case, fixed_hits, moving_hits, duration, wrist) -> tuple[str, str]:
    if wrist:
        return "failed", "servo_or_wrist_contact"
    if case == "none":
        return ("passed", "no_pad_contact") if not fixed_hits and not moving_hits else ("failed", "unexpected_contact")
    if case == "fixed":
        return ("passed", "fixed_pad_contact") if fixed_hits and not moving_hits else ("failed", "fixed_pad_contact_missing")
    if case == "moving":
        return ("passed", "moving_pad_contact") if moving_hits and not fixed_hits else ("failed", "moving_pad_contact_missing")
    if fixed_hits and moving_hits and duration >= 0.05:
        return "passed", "bilateral_pad_contact"
    return "failed", "bilateral_contact_missing"


def _place_probe(stage, cube, case, prepared, created, UsdGeom, Gf):
    import torch

    world_points = []
    for path, piece in zip(created, prepared["pieces"], strict=True):
        matrix = UsdGeom.Mesh(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
        local = np.mean(np.asarray(piece["points_m"], dtype=np.float64), axis=0)
        world = matrix.Transform(Gf.Vec3d(float(local[0]), float(local[1]), float(local[2])))
        world_points.append((piece["jaw"], np.array([float(world[0]), float(world[1]), float(world[2])])))
    case_jaws = {"fixed": ["fixed"], "moving": ["moving"], "both": ["fixed", "moving"], "none": []}[case]
    chosen = [point for jaw, point in world_points if jaw in case_jaws] or [point for _, point in world_points]
    if not chosen or case == "none":
        return prepared["cube_center_m"]
    center = np.mean(chosen, axis=0)
    pose = torch.tensor([[float(center[0]), float(center[1]), float(center[2]), 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    cube.write_root_pose_to_sim(pose)
    cube.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32))
    return center.tolist()


def _author_pieces(stage, pieces, UsdGeom, UsdPhysics, Gf) -> list[str]:
    paths = []
    for index, piece in enumerate(pieces):
        path = f"/World/Robot/{piece['link']}/pad_piece_{piece['jaw']}_{index}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in piece["points_m"]])
        mesh.CreateFaceVertexCountsAttr([3] * len(piece["faces"]))
        mesh.CreateFaceVertexIndicesAttr([int(item) for face in piece["faces"] for item in face])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        api = UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim())
        api.CreateApproximationAttr("convexHull")
        paths.append(path)
    return paths


def _disable_source_jaws(stage, UsdPhysics) -> None:
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "/collisions/" not in path:
            continue
        if "wrist_roll_follower" not in path and "moving_jaw_so101_v1" not in path:
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)


def _read_approximations(stage, paths, UsdPhysics) -> list[dict]:
    rows = []
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        token = None
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            token = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
        rows.append({"path": path, "approximation": token})
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
