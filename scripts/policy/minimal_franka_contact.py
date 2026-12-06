#!/usr/bin/env python3
"""Minimal Franka + table + box contact probe.

No kitchen meshes. Proves articulation-vs-dynamic contact with force logs.

    PYTHONPATH=src python scripts/policy/minimal_franka_contact.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/rss_place_t/closed_loop"
LOG = OUT / "minimal_contact.log"


def _reexec_isaac() -> None:
    if os.environ.get("SENSOR_SIM_ISAAC_PYTHON") == "1":
        return
    if "kit/python" in Path(sys.executable).as_posix():
        os.environ["SENSOR_SIM_ISAAC_PYTHON"] = "1"
        return
    sys.path.insert(0, str(ROOT / "src"))
    from sensor_sim.paths import isaac_python

    try:
        isaac = isaac_python()
    except FileNotFoundError as exc:
        raise SystemExit(f"reason=isaac_unavailable detail={exc}") from exc
    env = os.environ.copy()
    env["SENSOR_SIM_ISAAC_PYTHON"] = "1"
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env["PYTHONPATH"] = ":".join(
        [
            str(ROOT / ".vendor/isaaclab"),
            str(ROOT / ".venv/lib/python3.12/site-packages"),
            str(ROOT / "src"),
            env.get("PYTHONPATH", ""),
        ]
    )
    os.execve(str(isaac), [str(isaac), *sys.argv], env)


def main() -> None:
    _reexec_isaac()
    OUT.mkdir(parents=True, exist_ok=True)
    sys.stdout = open(LOG, "w", buffering=1)
    sys.stderr = sys.stdout
    from sensor_sim.policy.closed_loop import CONTACT_FORCE_N, PHYSICS_DT, event_line
    from sensor_sim.policy.franka_control import finger_targets, hand_pose, panda_model
    from sensor_sim.policy.franka_isaac import (
        FRANKA_USD,
        START_CONTACT_GAP_M,
        _box_triangles,
        _enable_world_collisions,
        _force_norm,
        _robot_contact_bodies,
        _spawn_mesh,
        _spawn_tee_box_collider,
        _tune_arm_contact,
        _uninstance_robot,
    )
    from sensor_sim.policy.franka_placement import PANDA_JOINTS, PANDA_URDF, solve_hand

    sys.argv = [sys.argv[0], "--headless", "--enable_cameras"]
    from isaaclab.app import AppLauncher

    AppLauncher(headless=True, enable_cameras=True)
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaaclab.sim.utils import enable_extension, stage as stage_utils
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

    enable_extension("isaacsim.asset.importer.urdf")
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    import omni.usd

    FRANKA_USD.mkdir(parents=True, exist_ok=True)
    usd_file = URDFImporter(
        URDFImporterConfig(
            urdf_path=str(PANDA_URDF),
            usd_path=str(FRANKA_USD / "minimal"),
            fix_base=True,
            collision_from_visuals=False,
            merge_fixed_joints=False,
        )
    ).import_urdf()
    kit_stage = omni.usd.get_context().get_stage()
    stage_utils._context.stage = kit_stage
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYSICS_DT, device="cpu", gravity=(0.0, 0.0, -9.81)))
    stage = sim.stage
    UsdGeom.Xform.Define(stage, "/World")
    spawn_from_usd("/World/Robot", sim_utils.UsdFileCfg(usd_path=str(usd_file), variants={"Physics": "physx"}))
    stage_utils._context.stage = stage

    # Table top at z=0. Table and cube start with a 1 mm gap.
    table_top = 0.0
    table_size = np.array([0.6, 0.6, 0.04])
    table_center = np.array([0.4, 0.0, table_top - table_size[2] * 0.5])
    table_verts, table_faces = _box_triangles(table_center, table_size)
    _spawn_mesh(
        stage,
        "/World/Table",
        table_verts,
        table_faces,
        dynamic=False,
        collide=True,
        gf=Gf,
        usd_geom=UsdGeom,
        usd_physics=UsdPhysics,
        physx=PhysxSchema,
        vt=Vt,
    )

    cube_size = np.array([0.05, 0.05, 0.05])
    cube_pos = np.array([0.45, 0.0, table_top + cube_size[2] * 0.5 + START_CONTACT_GAP_M])
    cube_local = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    ) * cube_size
    cube_faces = [
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
        [0, 4, 5],
        [0, 5, 1],
        [1, 5, 6],
        [1, 6, 2],
        [2, 6, 7],
        [2, 7, 3],
        [3, 7, 4],
        [3, 4, 0],
    ]
    _spawn_mesh(
        stage,
        "/World/Cube",
        cube_local,
        cube_faces,
        dynamic=True,
        collide=True,
        gf=Gf,
        usd_geom=UsdGeom,
        usd_physics=UsdPhysics,
        physx=PhysxSchema,
        vt=Vt,
    )
    UsdGeom.XformCommonAPI(stage.GetPrimAtPath("/World/Cube")).SetTranslate(Gf.Vec3d(*cube_pos.tolist()))
    _spawn_tee_box_collider(
        stage,
        "/World/Cube/collider",
        cube_size,
        gf=Gf,
        usd_geom=UsdGeom,
        usd_physics=UsdPhysics,
        physx=PhysxSchema,
    )

    _uninstance_robot(stage)
    _tune_arm_contact(stage, physx=PhysxSchema, usd_physics=UsdPhysics)
    _enable_world_collisions(stage, usd_physics=UsdPhysics, physx=PhysxSchema)
    finger_bodies = _robot_contact_bodies(stage)

    model = panda_model()
    base = np.eye(4)
    # solve_hand places the hand origin HAND_ABOVE_MARK_M (10 cm) above the mark
    # with +Z down. Fingertips sit ~6 cm past the hand origin, so a mark near the
    # cube center drives the fingers into the volume before the +X push.
    cube_top = cube_pos + np.array([0.0, 0.0, cube_size[2] * 0.5])
    mark_above = cube_top + np.array([0.0, 0.0, 0.08])
    mark_contact = cube_pos + np.array([0.0, 0.0, -0.04])
    mark_push = cube_pos + np.array([0.06, 0.0, -0.04])
    joints0 = solve_hand(model, base, mark_above)
    joints_contact = solve_hand(model, base, mark_contact)
    joints_push = solve_hand(model, base, mark_push)
    if joints0 is None or joints_contact is None or joints_push is None:
        raise SystemExit("reason=ik_failed")
    event_line(
        "minimal_ik",
        above_m=",".join(f"{v:.4f}" for v in hand_pose(model, joints0, base)[:3, 3]),
        contact_m=",".join(f"{v:.4f}" for v in hand_pose(model, joints_contact, base)[:3, 3]),
        push_m=",".join(f"{v:.4f}" for v in hand_pose(model, joints_push, base)[:3, 3]),
        cube_m=",".join(f"{v:.4f}" for v in cube_pos),
    )

    fingers = finger_targets(0.0)
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/Robot",
            spawn=None,
            init_state=ArticulationCfg.InitialStateCfg(joint_pos={name: float(value) for name, value in zip(PANDA_JOINTS, joints0)}),
            actuators={
                "panda_shoulder": ImplicitActuatorCfg(joint_names_expr=["panda_joint[1-4]"], joint_effort_limit=87.0, stiffness=400.0, damping=80.0),
                "panda_forearm": ImplicitActuatorCfg(joint_names_expr=["panda_joint[5-7]"], joint_effort_limit=12.0, stiffness=400.0, damping=80.0),
                "panda_hand": ImplicitActuatorCfg(joint_names_expr=["panda_finger_joint.*"], joint_effort_limit=200.0, stiffness=2.0e3, damping=1.0e2),
            },
        )
    )
    cube = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Cube",
            spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(float(v) for v in cube_pos), rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )
    report = PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath("/World/Cube"))
    report.CreateThresholdAttr(0.0)
    for path in finger_bodies:
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.0)
    cube_sensor = ContactSensor(
        ContactSensorCfg(
            prim_path="/World/Cube",
            update_period=0.0,
            history_length=1,
            track_contact_points=True,
            force_threshold=1.0e-4,
            max_contact_data_count_per_prim=16,
            filter_prim_paths_expr=list(finger_bodies),
        )
    )
    finger_sensors = [
        ContactSensor(
            ContactSensorCfg(
                prim_path=path,
                update_period=0.0,
                history_length=1,
                track_contact_points=True,
                force_threshold=1.0e-4,
                max_contact_data_count_per_prim=16,
                filter_prim_paths_expr=["/World/Cube"],
            )
        )
        for path in finger_bodies
    ]

    sim.reset()
    peak = 0.0
    before = cube_pos.copy()

    def write(joints: np.ndarray, *, place: bool) -> None:
        values = np.concatenate([joints, fingers])
        tensor = torch.tensor(values, dtype=torch.float32).view(1, -1)
        if place:
            robot.write_joint_state_to_sim(tensor, torch.zeros_like(tensor))
        robot.set_joint_position_target(tensor, joint_ids=list(range(tensor.shape[1])))
        robot.write_data_to_sim()

    def read_force() -> float:
        nonlocal peak
        force = _force_norm(cube_sensor.data.force_matrix_w)
        for sensor in finger_sensors:
            force = max(force, _force_norm(sensor.data.force_matrix_w))
        peak = max(peak, force)
        return force

    write(joints0, place=True)
    for tick in range(20):
        write(joints0, place=True)
        sim.step(render=False)
        robot.update(PHYSICS_DT)
        cube.update(PHYSICS_DT)

    # Descend onto the cube, then push +X.
    phases = (
        ("descend", joints0, joints_contact, 250),
        ("push", joints_contact, joints_push, 250),
    )
    step = 0
    for name, start, goal, steps in phases:
        for i in range(steps):
            alpha = min(1.0, (i + 1) / float(steps))
            joints = start + (goal - start) * alpha
            write(joints, place=False)
            sim.step(render=step % 25 == 0)
            robot.update(PHYSICS_DT)
            cube.update(PHYSICS_DT)
            cube_sensor.update(PHYSICS_DT)
            for sensor in finger_sensors:
                sensor.update(PHYSICS_DT)
            force = read_force()
            if step % 50 == 0:
                pos = cube.data.root_pos_w[0].detach().cpu().numpy().reshape(3)
                hand = hand_pose(model, joints, base)[:3, 3]
                event_line(
                    "minimal_contact_tick",
                    phase=name,
                    step=step,
                    force_n=force,
                    peak_n=peak,
                    hand_m=",".join(f"{v:.4f}" for v in hand),
                    cube_m=",".join(f"{v:.4f}" for v in pos),
                )
            step += 1

    pos = cube.data.root_pos_w[0].detach().cpu().numpy().reshape(3)
    moved = float(np.linalg.norm(pos - before))
    event_line(
        "minimal_contact_done",
        peak_force_n=peak,
        cube_delta_m=moved,
        cube_position_m=",".join(f"{value:.4f}" for value in pos),
        threshold_n=CONTACT_FORCE_N,
    )
    if peak < CONTACT_FORCE_N:
        raise SystemExit("reason=contact_force_missed")
    if moved < 1.0e-4:
        raise SystemExit("reason=contact_missed")
    event_line("minimal_contact_passed", peak_force_n=peak, cube_delta_m=moved)


if __name__ == "__main__":
    main()
