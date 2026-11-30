"""Runtime can and gripper contact diagnosis.

Each case is one fresh CPU process. Experimental colliders are created in
the stage and are not written back to the robot or can assets.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_stage2_runtime_contact_v1"
HASH = "463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72"
CAN_USD = ROOT / "dataset/task_scene/robot_collision" / HASH / "schema_removal_v1/can/asset.usd"
TABLE_USD = ROOT / "dataset/task_scene/robot_collision" / HASH / "schema_removal_v1/table_dining/asset.usd"
SUPPORT_Z = 0.845598
CAN_POSE = (-0.03778670615793589, -0.1802425623013782, 0.845598)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
REFERENCE = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0]
OPEN_GRIPPER = 1.26536425
TIMESTEP_S = 1.0 / 120.0


class Callback:
    def __init__(self):
        self.invocations = 0
        self.raw = []
        self.errors = []
        self.step = 0

    def __call__(self, headers, data):
        self.invocations += 1
        try:
            from pxr import PhysicsSchemaTools

            for header in headers or []:
                contacts = []
                offset = int(getattr(header, "contact_data_offset", 0))
                count = int(getattr(header, "num_contact_data", 0))
                for index in range(offset, min(offset + count, offset + 4)):
                    item = data[index]
                    contacts.append(
                        {
                            "position": [float(item.position[i]) for i in range(3)],
                            "normal": [float(item.normal[i]) for i in range(3)],
                            "impulse": [float(item.impulse[i]) for i in range(3)],
                            "separation": float(getattr(item, "separation", 0.0)),
                        }
                    )
                self.raw.append(
                    {
                        "type": str(getattr(header, "type", "")),
                        "actor0": str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                        "actor1": str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                        "collider0": str(PhysicsSchemaTools.intToSdfPath(header.collider0)),
                        "collider1": str(PhysicsSchemaTools.intToSdfPath(header.collider1)),
                        "step": self.step,
                        "contacts": contacts,
                    }
                )
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {exc}")


def main() -> int:
    case = sys.argv[1] if len(sys.argv) > 1 else "can_inventory"
    gravity = "--gravity" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
    report = {"status": "failed", "case": case, "gravity_enabled": gravity, "sensor_extension": "isaacsim.sensors.physics"}
    try:
        report.update(_dispatch(case, gravity))
        if "status" not in report or report["status"] == "failed" and "reason" not in report:
            report["status"] = report.get("status", "measured")
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        path = OUT / f"{case}{'_gravity' if gravity else ''}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=runtime_contact case={case} status={report.get('status')} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report.get("status") in {"passed", "measured", "blocked"} else 1


def _dispatch(case: str, gravity: bool) -> dict:
    if case == "can_inventory":
        return _can_inventory()
    if case == "can_drop":
        return _can_drop()
    if case == "pad_inventory":
        return _pad_inventory()
    if case == "test_a":
        return _test_a()
    if case in {"test_b", "test_c"}:
        return _primitive(case)
    if case in {"test_d_fixed", "test_d_moving"}:
        return _imported(case)
    if case.startswith("stage2_"):
        return _stage2(case.removeprefix("stage2_"), gravity)
    if case == "lift":
        return _lift()
    raise RuntimeError(f"reason=case value={case}")


def _sim(gravity: bool):
    import isaaclab.sim as sim_utils

    vector = (0.0, 0.0, -9.81) if gravity else (0.0, 0.0, 0.0)
    return sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=vector))


def _can_inventory() -> dict:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    sim = _sim(True)
    spawn_from_usd("/World/Table", sim_utils.UsdFileCfg(usd_path=str(TABLE_USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    RigidObject(
        RigidObjectCfg(
            prim_path="/World/Can",
            spawn=sim_utils.UsdFileCfg(usd_path=str(CAN_USD)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=CAN_POSE, rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )
    sim.reset()
    stage = _stage()
    rows = [_describe(prim) for prim in _range(stage, "/World/Can")]
    collision = [row for row in rows if row["collision_api"]]
    rigid = [row for row in rows if row["rigid_body_api"]]
    return {
        "status": "measured",
        "reason": "can_inventory",
        "usd": str(CAN_USD),
        "prims": rows,
        "collision_count": len(collision),
        "rigid_body_count": len(rigid),
        "approximations": sorted({row["approximation"] for row in collision if row["approximation"]}),
        "query": _query(list(CAN_POSE)),
    }


def _can_drop() -> dict:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from sensor_sim.scene_gen.contact_diagnosis import can_drop_landed

    sim = _sim(True)
    spawn_from_usd("/World/Table", sim_utils.UsdFileCfg(usd_path=str(TABLE_USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    from isaaclab.sensors import ContactSensor, ContactSensorCfg

    start = (CAN_POSE[0], CAN_POSE[1], CAN_POSE[2] + 0.020)
    spawn = sim_utils.UsdFileCfg(usd_path=str(CAN_USD))
    spawn.activate_contact_sensors = True
    can = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Can",
            spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=start, rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )
    stage = _stage()
    _report_on(stage, ["/World/Can", "/World/Can/Collision/geometry/mesh"])
    sensor_error = None
    try:
        sensor = ContactSensor(
            ContactSensorCfg(
                prim_path="/World/Can",
                update_period=0.0,
                history_length=2,
                track_contact_points=True,
                force_threshold=0.0,
                filter_prim_paths_expr=["/World/Table"],
            )
        )
    except Exception as exc:
        sensor = None
        sensor_error = f"{type(exc).__name__}: {exc}"
    sim.reset()
    _report_on(stage, ["/World/Can", "/World/Can/Collision/geometry/mesh"])
    callback = Callback()
    subscription = _subscribe(callback)
    samples = []
    for step in range(360):
        callback.step = step
        sim.step(render=False)
        can.update(TIMESTEP_S)
        if sensor is not None:
            try:
                sensor.update(TIMESTEP_S)
            except Exception as exc:
                sensor_error = f"{type(exc).__name__}: {exc}"
        if step in (0, 180, 359):
            position = [float(value) for value in can.data.root_pos_w[0].detach().cpu().tolist()]
            velocity = [float(value) for value in can.data.root_lin_vel_w[0].detach().cpu().tolist()]
            samples.append({"step": step, "position_m": position, "velocity_m_s": velocity})
    final = samples[-1]
    speed = float(np.linalg.norm(final["velocity_m_s"]))
    landed = can_drop_landed(start[2], final["position_m"][2], SUPPORT_Z, 0.0, speed)
    counts = _counts(callback, "")
    material = _describe(stage.GetPrimAtPath("/World/Can/PhysicsMaterial"))
    interior = [
        0.5 * (row["world_bounds"][0] + row["world_bounds"][3]),
        0.5 * (row["world_bounds"][1] + row["world_bounds"][4]),
        0.5 * (row["world_bounds"][2] + row["world_bounds"][5]),
    ] if (row := _describe(stage.GetPrimAtPath("/World/Can/Collision/geometry/mesh"))).get("world_bounds") else list(start)
    return {
        "status": "passed" if landed["settled"] and counts["raw_events_present"] else "failed",
        "reason": "can_landed_and_reported" if landed["settled"] and counts["raw_events_present"] else ("contact_report_missing" if landed["settled"] else "can_did_not_settle_on_table"),
        "sensor_error": sensor_error,
        "landed": landed,
        "samples": samples,
        "accounting": counts,
        "subscription_retained": subscription is not None,
        "report_readback": _read_report(stage, ["/World/Can"]),
        "material": material,
        "interior_query": _query(interior),
    }


def _pad_inventory() -> dict:
    robot, sim, stage, pieces, _sensors = _robot_with_pieces(True)
    _set_joints(robot, _open_reference())
    robot.update(TIMESTEP_S)
    described = [_describe(stage.GetPrimAtPath(path)) for path in pieces]
    originals = [_describe(prim) for prim in _range(stage, "/World/Robot") if _interesting(str(prim.GetPath()))]
    before = _piece_centers(stage, pieces)
    _set_joints(robot, [0.0, 0.0, 0.0, 1.57, 0.0, 0.2])
    for _ in range(5):
        sim.step(render=False)
        robot.update(TIMESTEP_S)
    after = _piece_centers(stage, pieces)
    moved = _moving_delta(before, after)
    return {
        "status": "measured",
        "reason": "pad_inventory",
        "piece_count": len(pieces),
        "pieces": described[:12],
        "piece_summary": _summary(described),
        "nearby_originals": originals[:40],
        "moving_piece_followed_joint_m": moved,
        "query_at_first_piece": _query(before[0]["center"]) if before else {"status": "not_run"},
        "report_readback": _read_report(stage, ["/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"]),
    }


def _test_a() -> dict:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim.schemas import schemas_cfg
    from pxr import PhysxSchema, Usd, UsdPhysics

    sim = _sim(True)
    sim_utils.GroundPlaneCfg().func("/World/Ground", sim_utils.GroundPlaneCfg())
    cube = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(0.05, 0.05, 0.05),
                rigid_props=schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=False),
                mass_props=schemas_cfg.MassPropertiesCfg(mass=0.2),
                collision_props=schemas_cfg.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.075), rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )
    stage = _stage()
    body = stage.GetPrimAtPath("/World/Cube")
    if not body.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.CollisionAPI.Apply(body)
    if body.IsInstanceable():
        body.SetInstanceable(False)
    PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
    sensor = ContactSensor(
        ContactSensorCfg(
            prim_path="/World/Cube",
            update_period=0.0,
            history_length=2,
            track_contact_points=True,
            force_threshold=0.0,
            filter_prim_paths_expr=["/World/Ground/GroundPlane/CollisionPlane"],
        )
    )
    sim.reset()
    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath("/World/Cube")).CreateThresholdAttr(0.0)
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Cube")):
        if prim.IsInstanceable() and not prim.IsInstanceProxy():
            prim.SetInstanceable(False)
    callback = Callback()
    subscription = _subscribe(callback)
    sensor_error = None
    poses = []
    for step in range(180):
        callback.step = step
        sim.step(render=False)
        cube.update(TIMESTEP_S)
        try:
            sensor.update(TIMESTEP_S)
        except Exception as exc:
            sensor_error = f"{type(exc).__name__}: {exc}"
        if step in (0, 60, 179):
            poses.append({"step": step, "position_m": [float(value) for value in cube.data.root_pos_w[0].detach().cpu().tolist()]})
    counts = _counts(callback, "Cube")
    found = [event for event in callback.raw if "Cube" in event["collider0"] or "Cube" in event["collider1"]]
    return {
        "status": "passed" if found else "failed",
        "reason": "contact_found" if found else "contact_found_missing",
        "accounting": counts,
        "first_raw": found[0] if found else None,
        "sensor_error": sensor_error,
        "cube_positions_m": poses,
        "sensor_created": sensor is not None,
        "subscription_retained": subscription is not None,
    }


def _primitive(case: str) -> dict:
    link = "gripper_link" if case == "test_b" else "moving_jaw_so101_v1_link"
    robot, sim, stage, _, _sensors = _robot_with_pieces(False, reset=False)
    joints = _open_reference()
    box = _box(stage, f"/World/Robot/{link}/diagnostic_box", 0.02, (0.15, 0.0, 0.0))
    probe = _probe([2.0, 0.0, 1.0], 0.02, False)
    sim.reset()
    _report_on(stage, [f"/World/Robot/{link}"])
    _set_joints(robot, joints)
    robot.update(TIMESTEP_S)
    center = _body_point(robot, link, [0.15, 0.0, 0.0])
    placed = _overlap_probe(probe, center, 0.002)
    return _step_probe(sim, robot, probe, stage, link, placed, "diagnostic_box")


def _imported(case: str) -> dict:
    link = "gripper_link" if case == "test_d_fixed" else "moving_jaw_so101_v1_link"
    robot, sim, stage, pieces, _sensors = _robot_with_pieces(True, reset=False)
    joints = _open_reference()
    chosen = [path for path in pieces if f"/{link}/" in path][:1]
    probe = _probe([2.0, 0.0, 1.0], 0.02, False)
    sim.reset()
    _report_on(stage, [f"/World/Robot/{link}"])
    _set_joints(robot, joints)
    robot.update(TIMESTEP_S)
    if not chosen:
        return {"status": "blocked", "reason": "pad_piece_missing", "link": link}
    center = _physics_center(stage, robot, chosen[0])
    placed = _overlap_probe(probe, center, 0.002)
    result = _step_probe(sim, robot, probe, stage, link, placed, "pad_piece")
    result["piece"] = chosen[0]
    result["query"] = _query(center)
    return result


def _stage2(name: str, gravity: bool) -> dict:
    from sensor_sim.scene_gen.contact_diagnosis import bilateral_duration, contact_on_pad

    robot, sim, stage, pieces, _sensors = _robot_with_pieces(True, gravity, reset=False)
    can = _spawn_can(gravity)
    can_sensor = _link_sensors(["/World/Can"])
    if name == "moving":
        _set_collision(stage, [path for path in pieces if "pad_piece_fixed" in path], False)
    if name == "fixed":
        _set_collision(stage, [path for path in pieces if "pad_piece_moving" in path], False)
    sim.reset()
    bodies = ["/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link", "/World/Can"]
    _report_on(stage, bodies)
    joints = _open_reference()
    _set_joints(robot, joints)
    robot.update(TIMESTEP_S)
    fixed = _mean_center(stage, robot, [path for path in pieces if "/gripper_link/" in path][:8])
    moving = _mean_center(stage, robot, [path for path in pieces if "/moving_jaw_so101_v1_link/" in path][:8])
    if name == "none":
        center = [2.0, 0.0, 1.0]
    elif name == "fixed":
        center = fixed
    elif name == "moving":
        center = moving
    else:
        center = [0.5 * (fixed[i] + moving[i]) for i in range(3)]
    _move_can(can, [center[0], center[1], center[2] - 0.0146])
    callback = Callback()
    subscription = _subscribe(callback)
    close = joints[:]
    for step in range(180):
        callback.step = step
        if name == "both" and step > 30:
            close[5] = max(0.2, OPEN_GRIPPER - (step - 30) * 0.01)
            _command(robot, close)
        else:
            _command(robot, joints)
        sim.step(render=False)
        robot.update(TIMESTEP_S)
    counts = _counts(callback, "Can")
    fixed_events = [event for event in callback.raw if "pad_piece_fixed" in event["collider0"] + event["collider1"] and "Can" in event["collider0"] + event["collider1"]]
    moving_events = [event for event in callback.raw if "pad_piece_moving" in event["collider0"] + event["collider1"] and "Can" in event["collider0"] + event["collider1"]]
    duration = bilateral_duration([event["step"] for event in fixed_events], [event["step"] for event in moving_events], TIMESTEP_S)
    point = None
    events = fixed_events or moving_events
    if events and events[0]["contacts"]:
        point = contact_on_pad(events[0]["contacts"][0]["position"], [center])
    status, reason = _judge_stage2(name, fixed_events, moving_events, duration)
    return {
        "status": status,
        "reason": reason,
        "gravity_enabled": gravity,
        "accounting": counts,
        "probe_or_can_center_m": center,
        "fixed_event_count": len(fixed_events),
        "moving_event_count": len(moving_events),
        "bilateral": duration,
        "contact_to_target_m": point,
        "report_readback": _read_report(stage, bodies),
        "sample_raw": callback.raw[:3],
        "can_retained": True,
        "subscription_retained": subscription is not None,
    }


def _judge_stage2(name, fixed_events, moving_events, duration) -> tuple[str, str]:
    if name == "none":
        return ("passed", "no_pad_contact") if not fixed_events and not moving_events else ("failed", "unexpected_contact")
    if name == "fixed":
        return ("passed", "fixed_pad_contact") if fixed_events and not moving_events else ("failed", "fixed_pad_contact_missing")
    if name == "moving":
        return ("passed", "moving_pad_contact") if moving_events and not fixed_events else ("failed", "moving_pad_contact_missing")
    if fixed_events and moving_events and duration["passed"]:
        return "passed", "bilateral_pad_contact"
    return "failed", "bilateral_contact_missing"


def _lift() -> dict:
    import torch

    from sensor_sim.scene_gen.contact_diagnosis import lift_result

    start = json.loads((ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text(encoding="utf-8"))
    grasp = json.loads((OUT / "grasp_ik.json").read_text(encoding="utf-8"))["selected"]["joint_position_rad"]
    targets = json.loads((OUT / "lift_targets.json").read_text(encoding="utf-8"))
    robot, sim, stage, pieces, _sensors = _robot_with_pieces(True, True, reset=False)
    table = _spawn_table()
    can = _spawn_can(True)
    _link_sensors(["/World/Can"])
    sim.reset()
    _report_on(stage, ["/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link", "/World/Can"])
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32, device=robot.device)
    joints = list(start["joint_position_rad"])
    _write_state(robot, root, joints)
    callback = _LiftCallback()
    subscription = _subscribe(callback)
    measured_open = _read_joints(robot)
    _command(robot, joints)
    sim.step(render=False)
    robot.update(TIMESTEP_S)
    can.update(TIMESTEP_S)
    callback.finish_step()
    initial = _snapshot(robot, can, callback)
    closing_delta = _approach_and_close(sim, robot, can, callback, joints, grasp)
    established = _recent_bilateral(callback, 12)
    record = _snapshot(robot, can, callback)
    lifted = {"attempted": False}
    if established:
        lifted = _raise_can(sim, robot, can, callback, grasp, targets)
    else:
        lifted = {"attempted": False, "reason": "bilateral_contact_not_established"}
    outcome = lift_result(
        cleared_table=bool(lifted.get("cleared_10_mm")),
        held=bool(lifted.get("held")),
        slipped=bool(lifted.get("slipped")),
        unintended_contact=bool(lifted.get("unintended_contact")),
        limit_exceeded=bool(lifted.get("limit_exceeded")),
    )
    if not established:
        outcome = {"status": "failed", "reason": "bilateral_contact_not_established", "simulation_result": True}
    return {
        "status": outcome["status"],
        "reason": outcome["reason"],
        "simulation_result": True,
        "gains_friction_contact_offsets_unchanged": True,
        "open_joint_rad": measured_open,
        "initial_scene": initial,
        "closing_joint_delta_rad": closing_delta,
        "contact_established": record,
        "lift": lifted,
        "callback_invocations": callback.invocations,
        "subscription_retained": subscription is not None,
        "sample_contacts": callback.sample,
    }


class _LiftCallback:
    def __init__(self):
        self.invocations = 0
        self.sample = []
        self.flags = []
        self.current = {"fixed": False, "moving": False, "unintended": []}
        self.step = 0

    def __call__(self, headers, data):
        self.invocations += 1
        try:
            from pxr import PhysicsSchemaTools

            for header in headers or []:
                paths = " ".join(str(PhysicsSchemaTools.intToSdfPath(getattr(header, name))) for name in ("actor0", "actor1", "collider0", "collider1"))
                if "Can" not in paths:
                    continue
                if "pad_piece_fixed" in paths:
                    self.current["fixed"] = True
                if "pad_piece_moving" in paths:
                    self.current["moving"] = True
                if "sts3215" in paths or "wrist_link" in paths:
                    self.current["unintended"].append(paths)
                if len(self.sample) < 6 and "pad_piece" in paths:
                    self.sample.append({"step": self.step, "paths": paths})
        except Exception as exc:
            self.sample.append({"error": f"{type(exc).__name__}: {exc}"})

    def finish_step(self) -> None:
        self.flags.append(self.current)
        self.current = {"fixed": False, "moving": False, "unintended": []}


def _write_state(robot, root, joints) -> None:
    import torch

    joint_ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
    state = torch.tensor([joints], dtype=torch.float32, device=robot.device)
    robot.write_root_pose_to_sim(root)
    robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=robot.device))
    robot.write_joint_state_to_sim(state, torch.zeros_like(state), joint_ids=joint_ids)
    robot.reset()
    robot.write_root_pose_to_sim(root)
    _command(robot, joints)


def _read_joints(robot) -> list[float]:
    return [float(value) for value in robot.data.joint_pos[0].detach().cpu().tolist()]


def _recent_bilateral(callback: _LiftCallback, count: int) -> bool:
    recent = callback.flags[-count:]
    return len(recent) == count and all(item["fixed"] and item["moving"] for item in recent)


def _snapshot(robot, can, callback: _LiftCallback) -> dict:
    return {
        "joint_rad": _read_joints(robot),
        "can_position_m": [float(value) for value in can.data.root_pos_w[0].detach().cpu().tolist()],
        "can_quaternion_wxyz": [float(value) for value in can.data.root_quat_w[0].detach().cpu().tolist()],
        "bilateral_steps": sum(item["fixed"] and item["moving"] for item in callback.flags),
    }


def _approach_and_close(sim, robot, can, callback, start_joints, grasp) -> float:
    before = _read_joints(robot)[5]
    sequence = []
    for index in range(1, 31):
        blended = [start_joints[joint] + (grasp[joint] - start_joints[joint]) * index / 30.0 for joint in range(6)]
        sequence.append(blended)
    closed = grasp[:]
    for index in range(1, 241):
        closed[5] = max(-0.174533, grasp[5] - index * 0.005)
        sequence.append(closed[:])
        if index > 30 and _recent_bilateral(callback, 12):
            break
    for values in sequence:
        callback.step += 1
        _command(robot, values)
        sim.step(render=False)
        robot.update(TIMESTEP_S)
        can.update(TIMESTEP_S)
        callback.finish_step()
        if _recent_bilateral(callback, 12):
            break
    after = _read_joints(robot)[5]
    return after - before


def _raise_can(sim, robot, can, callback, grasp, targets) -> dict:
    closed = _read_joints(robot)
    gripper = closed[5]
    phases = [("lift_10_mm", targets["lift_10_mm"], 120, 120), ("lift_25_mm", targets["lift_25_mm"], 180, 240)]
    current = closed[:]
    holds = []
    for name, goal, move_steps, hold_steps in phases:
        goal = goal[:]
        goal[5] = gripper
        start_pose = [float(value) for value in can.data.root_pos_w[0].detach().cpu().tolist()]
        for index in range(1, move_steps + 1):
            values = [current[joint] + (goal[joint] - current[joint]) * index / move_steps for joint in range(6)]
            _step_lift(sim, robot, can, callback, values)
        current = goal
        hold_samples = []
        for _ in range(hold_steps):
            _step_lift(sim, robot, can, callback, current)
            if len(hold_samples) < 3 or _ % (hold_steps // 2) == 0:
                hold_samples.append([float(value) for value in can.data.root_pos_w[0].detach().cpu().tolist()])
        window = callback.flags[-hold_steps:]
        heights = [sample[2] - SUPPORT_Z for sample in hold_samples]
        xy_drift = max(float(np.linalg.norm(np.asarray(sample[:2]) - np.asarray(start_pose[:2]))) for sample in hold_samples)
        unintended = any(item["unintended"] for item in window)
        bilateral = sum(item["fixed"] and item["moving"] for item in window)
        holds.append(
            {
                "phase": name,
                "height_above_table_m": heights,
                "xy_drift_m": xy_drift,
                "bilateral_steps": bilateral,
                "hold_steps": hold_steps,
                "unintended_contact": unintended,
                "joint_rad": _read_joints(robot),
            }
        )
        if heights[-1] < 0.010 or bilateral < hold_steps * 0.5 or xy_drift > 0.005 or unintended:
            break
    first = holds[0] if holds else {}
    cleared = bool(first) and min(first["height_above_table_m"]) >= 0.010
    held = bool(first) and first["bilateral_steps"] >= first["hold_steps"] * 0.5
    slipped = bool(first) and (first["xy_drift_m"] > 0.005 or min(first["height_above_table_m"]) < 0.010)
    return {
        "attempted": True,
        "holds": holds,
        "cleared_10_mm": cleared,
        "held": held,
        "slipped": slipped,
        "unintended_contact": any(item["unintended_contact"] for item in holds),
        "limit_exceeded": False,
    }


def _step_lift(sim, robot, can, callback, values) -> None:
    callback.step += 1
    _command(robot, values)
    sim.step(render=False)
    robot.update(TIMESTEP_S)
    can.update(TIMESTEP_S)
    callback.finish_step()


def _robot_with_pieces(author: bool, gravity: bool = False, reset: bool = True):
    import copy

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

    sim = _sim(gravity)
    robot_cfg = copy.deepcopy(SO_ARM101_CFG)
    robot_cfg.prim_path = "/World/Robot"
    robot_cfg.spawn.activate_contact_sensors = True
    robot = Articulation(robot_cfg)
    stage = _stage()
    _uninstance_tree(stage.GetPrimAtPath("/World/Robot"))
    pieces = _author(stage) if author else []
    if author:
        _disable_original(stage)
    _report_on(stage, ["/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"])
    sensors = _link_sensors()
    if reset:
        sim.reset()
    return robot, sim, stage, pieces, sensors


def _author(stage) -> list[str]:
    from pxr import Gf, UsdGeom, UsdPhysics

    from sensor_sim.scene_gen.jaw_collision import pad_link_pieces
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    pieces = pad_link_pieces(load_urdf(URDF_PATH), OPEN_GRIPPER)
    paths = []
    for index, piece in enumerate(pieces):
        if index % 4:
            continue
        path = f"/World/Robot/{piece['link']}/pad_piece_{piece['jaw']}_{index}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in piece["points_m"]])
        mesh.CreateFaceVertexCountsAttr([3] * len(piece["faces"]))
        mesh.CreateFaceVertexIndicesAttr([int(item) for face in piece["faces"] for item in face])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        from pxr import PhysxSchema

        if hasattr(PhysxSchema, "PhysxConvexHullCollisionAPI"):
            PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim())
        if hasattr(PhysxSchema, "PhysxCollisionAPI"):
            PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        paths.append(path)
    return paths


def _box(stage, path: str, size: float, translate: tuple[float, float, float] = (0.15, 0.0, 0.0)) -> str:
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(size)
    UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d(*translate))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return path


def _probe(center, size: float, gravity: bool):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sim.schemas import schemas_cfg

    return RigidObject(
        RigidObjectCfg(
            prim_path="/World/Probe",
            spawn=sim_utils.CuboidCfg(
                size=(size, size, size),
                rigid_props=schemas_cfg.RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=not gravity),
                mass_props=schemas_cfg.MassPropertiesCfg(mass=0.05),
                collision_props=schemas_cfg.CollisionPropertiesCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(center), rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )


def _overlap_probe(probe, center, penetration: float):
    import torch

    placed = [float(center[0]) + 0.01 - penetration, float(center[1]), float(center[2])]
    pose = torch.tensor([placed + [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    probe.write_root_pose_to_sim(pose)
    probe.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32))
    return placed


def _step_probe(sim, robot, probe, stage, link, placed, token) -> dict:
    from pxr import PhysxSchema

    PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath("/World/Probe")).CreateThresholdAttr(0.0)
    callback = Callback()
    subscription = _subscribe(callback)
    joints = _open_reference()
    for step in range(60):
        callback.step = step
        _command(robot, joints)
        sim.step(render=False)
        robot.update(TIMESTEP_S)
        probe.update(TIMESTEP_S)
    matched = []
    for event in callback.raw:
        paths = event["collider0"] + event["collider1"] + event["actor0"] + event["actor1"]
        if "Probe" in paths and link in paths and token in paths:
            matched.append(event)
    counts = _counts(callback, link)
    return {
        "status": "passed" if matched else "failed",
        "reason": "link_contact" if matched else "link_contact_missing",
        "link": link,
        "probe_m": placed,
        "accounting": counts,
        "matched_count": len(matched),
        "sample_raw": callback.raw[:3],
        "token": token,
        "overlap_commanded_m": 0.002,
        "subscription_retained": subscription is not None,
    }


def _spawn_table():
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    spawn_from_usd("/World/Table", sim_utils.UsdFileCfg(usd_path=str(TABLE_USD)), translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0))
    return "/World/Table"


def _spawn_can(gravity: bool):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg

    spawn = sim_utils.UsdFileCfg(usd_path=str(CAN_USD))
    spawn.activate_contact_sensors = True
    return RigidObject(
        RigidObjectCfg(
            prim_path="/World/Can",
            spawn=spawn,
            init_state=RigidObjectCfg.InitialStateCfg(pos=CAN_POSE, rot=(1.0, 0.0, 0.0, 0.0)),
        )
    )


def _link_sensors(paths: list[str] | None = None):
    from isaaclab.sensors import ContactSensor, ContactSensorCfg

    created = []
    errors = []
    for path in paths or ["/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"]:
        try:
            created.append(
                ContactSensor(
                    ContactSensorCfg(
                        prim_path=path,
                        update_period=0.0,
                        history_length=2,
                        track_contact_points=True,
                        force_threshold=0.0,
                        filter_prim_paths_expr=[],
                    )
                )
            )
        except Exception as exc:
            errors.append(f"{path} {type(exc).__name__}: {exc}")
    return {"sensors": created, "errors": errors}


def _move_can(can, center) -> None:
    import torch

    pose = torch.tensor([[float(center[0]), float(center[1]), float(center[2]), 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    can.write_root_pose_to_sim(pose)
    can.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32))


def _set_joints(robot, values) -> None:
    import torch

    joint_ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
    state = torch.tensor([values], dtype=torch.float32, device=robot.device)
    root = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=robot.device)
    robot.write_root_pose_to_sim(root)
    robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=robot.device))
    robot.write_joint_state_to_sim(state, torch.zeros_like(state), joint_ids=joint_ids)
    robot.reset()
    _command(robot, values)


def _command(robot, values) -> None:
    import torch

    joint_ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
    robot.set_joint_position_target(torch.tensor([values], dtype=torch.float32, device=robot.device), joint_ids=joint_ids)
    robot.write_data_to_sim()


def _open_reference() -> list[float]:
    values = list(REFERENCE)
    values[5] = OPEN_GRIPPER
    return values


def _stage():
    import omni.usd

    return omni.usd.get_context().get_stage()


def _range(stage, root: str):
    from pxr import Usd

    prim = stage.GetPrimAtPath(root)
    if not prim.IsValid():
        return []
    return list(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))


def _interesting(path: str) -> bool:
    tokens = ("gripper_link", "moving_jaw", "wrist", "sts3215", "pad_piece")
    return any(token in path for token in tokens) and ("collision" in path or "pad_piece" in path or path.endswith("gripper_link") or path.endswith("moving_jaw_so101_v1_link"))


def _describe(prim) -> dict:
    from pxr import UsdGeom, UsdPhysics

    path = str(prim.GetPath())
    collision = prim.HasAPI(UsdPhysics.CollisionAPI)
    mesh_api = prim.HasAPI(UsdPhysics.MeshCollisionAPI)
    enabled = None
    approximation = None
    if collision:
        enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
    if mesh_api:
        approximation = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
    ancestor = _rigid_ancestor(prim)
    friction = None
    if prim.HasAPI(UsdPhysics.MaterialAPI):
        material = UsdPhysics.MaterialAPI(prim)
        friction = {
            "static": _optional(material.GetStaticFrictionAttr()),
            "dynamic": _optional(material.GetDynamicFrictionAttr()),
            "restitution": _optional(material.GetRestitutionAttr()),
        }
    bounds = None
    if prim.IsA(UsdGeom.Boundable):
        box = UsdGeom.Boundable(prim).ComputeWorldBound(0, "default")
        bounds = [float(value) for value in box.ComputeAlignedRange().GetMin()] + [float(value) for value in box.ComputeAlignedRange().GetMax()] if not box.GetRange().IsEmpty() else None
    return {
        "path": path,
        "collision_api": bool(collision),
        "collision_enabled": None if enabled is None else bool(enabled),
        "mesh_collision_api": bool(mesh_api),
        "approximation": approximation,
        "rigid_body_api": bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)),
        "rigid_ancestor": ancestor,
        "instanceable": bool(prim.IsInstanceable()),
        "instance_proxy": bool(prim.IsInstanceProxy()),
        "schemas": list(prim.GetAppliedSchemas())[:10],
        "friction": friction,
        "world_bounds": bounds,
    }


def _rigid_ancestor(prim) -> str | None:
    from pxr import UsdPhysics

    current = prim
    while current and current.IsValid():
        if current.HasAPI(UsdPhysics.RigidBodyAPI) or "PhysicsArticulationRootAPI" in current.GetAppliedSchemas():
            return str(current.GetPath())
        current = current.GetParent()
    return None


def _report_on(stage, paths: list[str]) -> None:
    from pxr import PhysxSchema

    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)


def _read_report(stage, paths: list[str]) -> list[dict]:
    from pxr import PhysxSchema

    rows = []
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        present = prim.IsValid() and prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
        threshold = None
        if present:
            threshold = PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr().Get()
        rows.append({"path": path, "present": bool(present), "threshold": None if threshold is None else float(threshold)})
    return rows


def _subscribe(callback):
    from omni.physx import get_physx_simulation_interface

    return get_physx_simulation_interface().subscribe_contact_report_events(callback)


def _counts(callback: Callback, token: str) -> dict:
    from sensor_sim.scene_gen.contact_diagnosis import event_accounting

    decoded = [event for event in callback.raw if token in event["collider0"] + event["collider1"] + event["actor0"] + event["actor1"]] if token else callback.raw
    counts = event_accounting(callback.invocations, len(callback.raw), len(decoded))
    counts["callback_errors"] = callback.errors[:3]
    return counts


def _query(position) -> dict:
    try:
        from omni.physx import get_physx_scene_query_interface
    except Exception as exc:
        return {"status": "not_exposed", "error": f"{type(exc).__name__}: {exc}"}
    interface = get_physx_scene_query_interface()
    names = [name for name in dir(interface) if "overlap" in name.lower() or "ray" in name.lower()]
    if not hasattr(interface, "overlap_sphere"):
        return {"status": "not_exposed", "methods": names}
    hits = []

    def _hit(hit):
        hits.append(str(getattr(hit, "collision", hit)))
        return True

    try:
        interface.overlap_sphere(0.02, tuple(position), _hit, False)
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "methods": names}
    return {"status": "measured", "hit_count": len(hits), "hits": hits[:8]}


def _uninstance_tree(prim) -> None:
    if not prim or not prim.IsValid() or prim.IsInstanceProxy():
        return
    if prim.IsInstanceable():
        prim.SetInstanceable(False)
    for child in prim.GetChildren():
        _uninstance_tree(child)


def _set_collision(stage, paths: list[str], enabled: bool) -> None:
    from pxr import UsdPhysics

    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid() and prim.HasAPI(UsdPhysics.CollisionAPI) and not prim.IsInstanceProxy():
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(enabled)


def _disable_original(stage) -> None:
    from pxr import UsdPhysics

    for prim in _range(stage, "/World/Robot"):
        path = str(prim.GetPath())
        if "/collisions/" not in path:
            continue
        if "wrist_roll_follower" not in path and "moving_jaw_so101_v1" not in path:
            continue
        if prim.IsInstanceProxy():
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)


def _body_point(robot, link: str, local) -> list[float]:
    from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

    index = list(robot.body_names).index(link)
    position = robot.data.body_pos_w[0, index].detach().cpu().numpy()
    quaternion = robot.data.body_quat_w[0, index].detach().cpu().numpy()
    matrix = quat_wxyz_to_matrix([float(value) for value in quaternion])
    world = matrix[:3, :3] @ np.asarray(local, dtype=np.float64) + position
    return [float(value) for value in world]


def _world_point(stage, path: str, local):
    from pxr import Gf, UsdGeom

    matrix = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
    if local is None:
        local = [0.0, 0.0, 0.0]
    world = matrix.Transform(Gf.Vec3d(*local))
    return [float(world[0]), float(world[1]), float(world[2])]


def _piece_centers(stage, paths: list[str]) -> list[dict]:
    return [{"path": path, "center": _world_point(stage, path, [0.0, 0.0, 0.0])} for path in paths[:20]]


def _moving_delta(before, after) -> float | None:
    paired = {row["path"]: row["center"] for row in before}
    deltas = []
    for row in after:
        if "moving" in row["path"] and row["path"] in paired:
            deltas.append(float(np.linalg.norm(np.asarray(row["center"]) - np.asarray(paired[row["path"]]))))
    return float(max(deltas)) if deltas else None


def _bounds_center(stage, path: str) -> list[float]:
    bounds = _describe(stage.GetPrimAtPath(path)).get("world_bounds")
    if not bounds:
        return _world_point(stage, path, [0.0, 0.0, 0.0])
    return [0.5 * (bounds[index] + bounds[index + 3]) for index in range(3)]


def _physics_center(stage, robot, path: str) -> list[float]:
    from pxr import UsdGeom

    points = UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get()
    if not points:
        return _bounds_center(stage, path)
    local = np.mean([[float(point[0]), float(point[1]), float(point[2])] for point in points], axis=0)
    link = path.split("/")[3]
    return _body_point(robot, link, local)


def _mean_center(stage, robot, paths: list[str]) -> list[float]:
    if not paths:
        return [0.0, 0.0, 1.0]
    centers = np.asarray([_physics_center(stage, robot, path) for path in paths], dtype=np.float64)
    return centers.mean(axis=0).tolist()


def _optional(attr):
    value = attr.Get() if attr is not None else None
    return None if value is None else float(value)


def _summary(rows: list[dict]) -> dict:
    return {
        "count": len(rows),
        "collision_enabled": sum(bool(row["collision_enabled"]) for row in rows),
        "instance_proxy": sum(bool(row["instance_proxy"]) for row in rows),
        "with_rigid_ancestor": sum(bool(row["rigid_ancestor"]) for row in rows),
        "approximations": sorted({row["approximation"] for row in rows if row["approximation"]}),
    }


if __name__ == "__main__":
    raise SystemExit(main())
