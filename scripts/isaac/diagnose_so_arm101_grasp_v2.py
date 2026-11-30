"""Servo audit and a step-by-step replay of the v1 close.

One case per process. Reports go to the v2 directory and do not touch the
v1 artifacts.
"""

from __future__ import annotations

import hashlib
import json
import sys
import traceback

import numpy as np

import diagnose_so_arm101_can_support as support
import diagnose_so_arm101_pad_runtime_contact as diag
from sensor_sim.scene_gen.grasp_alignment import (
    centering_shift,
    classify_contact_event,
    gap_change_cause,
    loaded_bilateral,
    measured_next_target,
    select_inward_surface,
    settle_result,
    signed_convex_separation,
)
from sensor_sim.scene_gen.ready_trajectory import effective_velocity_limits, sample_quintic, segment_duration_s
from sensor_sim.scene_gen.robot_reachability import solve_ik
from sensor_sim.scene_gen.pad_surface import load_stl
from sensor_sim.scene_gen.robot_kinematics import load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

OUT = diag.OUT.parent / "so_arm101_grasp_alignment_v2"
V1 = diag.OUT.parent / "so_arm101_grasp_alignment_v1"
STL = URDF_PATH.parent / "assets" / "sts3215_03a_v1.stl"


def main() -> int:
    case = sys.argv[1] if len(sys.argv) > 1 else "servo"
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
    report = {"status": "failed", "case": case, "simulation_device": "cpu"}
    try:
        report.update({"servo": _servo, "replay": _replay, "close": _close}[case]())
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        path = OUT / f"{case}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=grasp_v2 case={case} status={report.get('status')} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report.get("status") in {"measured", "passed"} else 1


def _servo() -> dict:
    import torch
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    robot, sim, stage, pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    diag._link_sensors(["/World/Can"])
    diag._report_on(stage, ["/World/Can"])
    sim.reset()
    diag._report_on(stage, ["/World/Can"])
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, list(start["joint_position_rad"]))
    for _ in range(5):
        diag._command(robot, list(start["joint_position_rad"]))
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
    model = load_urdf(URDF_PATH)
    elements = [item for item in model.collisions if item.filename.endswith("sts3215_03a_v1.stl") or item.filename.endswith("sts3215_03a_no_horn_v1.stl")]
    digest = hashlib.sha256(STL.read_bytes()).hexdigest()
    source = load_stl(STL)
    rows = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        path = str(prim.GetPath())
        if "sts3215" not in path or prim.GetName() == "mesh":
            continue
        parent = prim.GetParent()
        described = diag._describe(prim if prim.HasAPI(UsdPhysics.CollisionAPI) else parent)
        mesh_path = path if prim.IsA(UsdGeom.Mesh) else str(prim.GetChild("mesh").GetPath()) if prim.GetChild("mesh") else ""
        if not mesh_path or not stage.GetPrimAtPath(mesh_path).IsA(UsdGeom.Mesh):
            continue
        points = support._link_points(stage, mesh_path)
        link = path.split("/")[3]
        ancestor = described.get("rigid_ancestor") or ""
        moves = "moving_jaw" in ancestor
        offset = _offset(prim)
        match = next((item for item in elements if item.link == link and item.filename.split("/")[-1].split(".")[0] in path), None)
        query_point = points.mean(axis=0)
        if match is not None and link in list(robot.body_names):
            query_point = support._body_cloud(robot, link, match.origin[:3, 3].reshape(1, 3))[0]
        query = diag._query(query_point) if link in list(robot.body_names) else {"status": "link_missing"}
        comparison = _compare(model, robot, link, match, points, source["vertices"]) if match is not None and "no_horn" not in path else None
        rows.append(
            {
                **described,
                "link": link,
                "moves_with_gripper_joint": bool(moves),
                "vertex_count": int(len(points)),
                "contact_offset_m": offset,
                "physx_query": query,
                "urdf_filename": None if match is None else match.filename,
                "urdf_origin_m": None if match is None else match.origin[:3, 3].tolist(),
                "urdf_scale": None if match is None else match.scale.tolist(),
                "source_comparison": comparison,
            }
        )
    scene_offset = _scene_offset(stage)
    gripper = [row for row in rows if row["link"] == "gripper_link" and "no_horn" not in row["path"]]
    classification = _classify_geometry(gripper[0]["source_comparison"] if gripper else None)
    return {
        "status": "measured",
        "reason": classification,
        "stl_sha256": digest,
        "stl_path": str(STL),
        "stl_vertex_count": int(len(source["vertices"])),
        "urdf_collision_count": len(elements),
        "identical_stl_collision_count": sum(item.filename.endswith("sts3215_03a_v1.stl") for item in elements),
        "scene_contact_offset_m": scene_offset,
        "occurrences": rows,
        "collider_correction": "not_applied",
        "subscription_retained": True,
    }


def _replay() -> dict:
    import torch

    grasp = json.loads((V1 / "grasp_lift.json").read_text())
    commands = [row["command_rad"] for row in grasp["closure"]["increments"]]
    measured = grasp["approach"][-1]["measured_rad"]
    robot, sim, stage, pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    diag._link_sensors(["/World/Can", "/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"])
    diag._report_on(stage, ["/World/Can", "/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"])
    corners = support._local_corners(stage)
    local_pieces = [(path, support._link_points(stage, path)) for path in pieces]
    sim.reset()
    diag._report_on(stage, ["/World/Can", "/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"])
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, measured)
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    for _ in range(10):
        diag._command(robot, measured)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
    axis = _closing_axis(sim, robot, stage, pieces, measured, root)
    model = load_urdf(URDF_PATH)
    joint = model.joint("gripper")
    world_axis = _joint_axis(robot, "gripper_link", joint.origin[:3, :3] @ joint.axis)
    steps = []
    previous = None
    causes = []
    servo_contact = None
    for command_index, gripper_target in enumerate(commands):
        target = diag._read_joints(robot)
        target[5] = gripper_target
        for _ in range(40):
            diag._command(robot, target)
            callback.step = len(steps)
            sim.step(render=False)
            robot.update(diag.TIMESTEP_S)
            can.update(diag.TIMESTEP_S)
            sample = _step_sample(len(steps), robot, can, stage, corners, local_pieces, callback, axis, target)
            current = {"path": sample["moving_inward"]["path"], "transform": sample["moving_pose"]}
            if previous is not None:
                cause = gap_change_cause(previous, current)
                causes.append({"step": len(steps), "cause": cause, "from": previous["path"], "to": current["path"], "gap_m": sample["moving_inward"].get("signed_separation_m")})
            previous = current
            steps.append(sample)
            if servo_contact is None:
                servo_contact = _servo_event(callback, sample["step"])
            if sample["gripper_effort_nm"] is not None and abs(sample["gripper_effort_nm"]) >= 2.4 and servo_contact is not None:
                break
        if servo_contact is not None and steps[-1]["gripper_effort_nm"] is not None and abs(steps[-1]["gripper_effort_nm"]) >= 2.4:
            break
    located = None if servo_contact is None else _locate(robot, can, stage, corners, servo_contact)
    _figure(steps, axis)
    return {
        "status": "measured",
        "reason": "v1_close_replayed",
        "commands_rad": commands,
        "preclosure_joints_rad": measured,
        "closing_direction": axis["direction"],
        "urdf_gripper_axis_world": world_axis,
        "axis_alignment_deg": _angle(axis["direction"], world_axis),
        "steps": _compact(steps),
        "gap_causes": causes,
        "servo_contact": servo_contact,
        "servo_contact_frames": located,
        "subscription_retained": subscription is not None,
    }


def _step_sample(step, robot, can, stage, corners, local_pieces, callback, axis, target) -> dict:
    can_points = support._can_world(can, corners)
    fixed = _pieces(robot, local_pieces, "pad_piece_fixed")
    moving = _pieces(robot, local_pieces, "pad_piece_moving")
    fixed_rows = [_measure(piece, can_points) for piece in fixed]
    moving_rows = [_measure(piece, can_points) for piece in moving]
    toward_moving = _centroid(moving) - _centroid(fixed)
    toward_fixed = -toward_moving
    fixed_inward = select_inward_surface(fixed_rows, toward_moving)
    moving_inward = select_inward_surface(moving_rows, toward_fixed)
    events = [event for event in callback.raw if event["step"] == step and ("Can" in event["collider0"] or "Can" in event["collider1"])]
    position, quaternion = [float(v) for v in can.data.root_pos_w[0].detach().cpu().tolist()], [float(v) for v in can.data.root_quat_w[0].detach().cpu().tolist()]
    return {
        "step": step,
        "gripper_target_rad": target[5],
        "gripper_measured_rad": diag._read_joints(robot)[5],
        "gripper_velocity_rad_s": _joint_velocity(robot, 5),
        "gripper_effort_nm": _effort(robot),
        "arm_target_rad": target[:5],
        "arm_measured_rad": diag._read_joints(robot)[:5],
        "moving_inward": {key: moving_inward.get(key) for key in ("path", "normal", "signed_separation_m", "alignment")},
        "fixed_inward": {key: fixed_inward.get(key) for key in ("path", "normal", "signed_separation_m", "alignment")},
        "moving_minimum_m": min(row["signed_separation_m"] for row in moving_rows),
        "fixed_minimum_m": min(row["signed_separation_m"] for row in fixed_rows),
        "moving_pose": _body_origin(robot, "moving_jaw_so101_v1_link"),
        "fixed_pose": _body_origin(robot, "gripper_link"),
        "can_position_m": position,
        "can_quaternion_wxyz": quaternion,
        "contacts": [_brief(event) for event in events[:8]],
        "class_counts": _classes(events),
    }


def _measure(piece, can_points) -> dict:
    measured = signed_convex_separation(piece["points"], can_points)
    measured["path"] = piece["path"]
    return measured


def _pieces(robot, local_pieces, token):
    return [{"path": path, "points": support._body_cloud(robot, path.split("/")[3], points)} for path, points in local_pieces if token in path]


def _centroid(pieces):
    return np.mean(np.vstack([item["points"] for item in pieces]), axis=0)


def _brief(event) -> dict:
    contact = (event.get("contacts") or [{}])[0]
    impulse = contact.get("impulse")
    return {
        "pair": [event["collider0"], event["collider1"]],
        "position_m": contact.get("position"),
        "normal": contact.get("normal"),
        "separation_m": contact.get("separation"),
        "impulse_n_s": impulse,
        "impulse_norm": None if impulse is None else float(np.linalg.norm(impulse)),
    }


def _classes(events, noise: float = 1.0e-4) -> dict:
    counts = {"contact_offset": 0, "geometric_overlap": 0, "load_bearing": 0, "clear": 0}
    for event in events:
        contact = (event.get("contacts") or [{}])[0]
        if contact.get("separation") is None:
            continue
        impulse = None if contact.get("impulse") is None else float(np.linalg.norm(contact["impulse"]))
        kind = classify_contact_event(contact["separation"], impulse, 0.005, noise)
        counts[kind] += 1
    return counts


def _servo_event(callback, step):
    for event in callback.raw:
        if event["step"] != step:
            continue
        pair = event["collider0"] + event["collider1"]
        if "sts3215_03a_v1" in pair and "gripper_link" in pair and event.get("contacts"):
            return _brief(event) | {"step": step, "pair": [event["collider0"], event["collider1"]]}
    return None


def _locate(robot, can, stage, corners, event) -> dict:
    point = np.asarray(event["position_m"], dtype=np.float64)
    servo = _into_body(robot, "gripper_link", point)
    can_position = np.asarray(can.data.root_pos_w[0].detach().cpu().numpy(), dtype=np.float64)
    can_rotation = quat_wxyz_to_matrix([float(v) for v in can.data.root_quat_w[0].detach().cpu().tolist()])[:3, :3]
    return {
        "servo_local_m": servo["link_local_m"],
        "gripper_link_m": servo["link_local_m"],
        "can_local_m": (can_rotation.T @ (point - can_position)).tolist(),
        "world_m": point.tolist(),
        "normal": event.get("normal"),
        "separation_m": event.get("separation_m"),
        "impulse_n_s": event.get("impulse_n_s"),
    }


def _into_body(robot, link, point) -> dict:
    index = list(robot.body_names).index(link)
    origin = robot.data.body_pos_w[0, index].detach().cpu().numpy()
    rotation = quat_wxyz_to_matrix([float(v) for v in robot.data.body_quat_w[0, index].detach().cpu().tolist()])[:3, :3]
    return {"link_local_m": (rotation.T @ (np.asarray(point) - origin)).tolist()}


def _closing_axis(sim, robot, stage, pieces, joints, root) -> dict:
    from sensor_sim.scene_gen.grasp_alignment import closing_direction

    positive = support._pad_shift(sim, robot, stage, pieces, joints, root, 0.02)
    diag._write_state(robot, root, joints)
    negative = support._pad_shift(sim, robot, stage, pieces, joints, root, -0.02)
    diag._write_state(robot, root, joints)
    return closing_direction(positive["centroid_delta_m"], negative["centroid_delta_m"])


def _joint_axis(robot, link, axis_local) -> list[float]:
    index = list(robot.body_names).index(link)
    rotation = quat_wxyz_to_matrix([float(v) for v in robot.data.body_quat_w[0, index].detach().cpu().tolist()])[:3, :3]
    world = rotation @ np.asarray(axis_local, dtype=np.float64)
    length = float(np.linalg.norm(world))
    return (world / length).tolist()


def _compare(model, robot, link, element, usd_points, stl_vertices) -> dict:
    from scipy.spatial import cKDTree

    index = list(robot.body_names).index(link)
    origin = robot.data.body_pos_w[0, index].detach().cpu().numpy()
    rotation = quat_wxyz_to_matrix([float(v) for v in robot.data.body_quat_w[0, index].detach().cpu().tolist()])[:3, :3]
    local = (element.origin[:3, :3] @ (np.asarray(stl_vertices) * element.scale).T).T + element.origin[:3, 3]
    world = (rotation @ local.T).T + origin
    usd = np.asarray(usd_points, dtype=np.float64)
    usd_world = (rotation @ usd.T).T + origin
    tree = cKDTree(world)
    distance, _ = tree.query(usd_world, k=1)
    raw_tree = cKDTree(np.asarray(stl_vertices))
    raw_distance, _ = raw_tree.query(usd, k=1)
    return {
        "usd_vertices_match_link_frame_stl_max_m": float(np.max(distance)),
        "usd_vertices_match_raw_stl_max_m": float(np.max(raw_distance)),
        "usd_vertex_count": int(len(usd)),
        "stl_vertex_count": int(len(stl_vertices)),
    }


def _classify_geometry(comparison) -> str:
    if comparison is None:
        return "servo_mesh_missing"
    if comparison["usd_vertices_match_link_frame_stl_max_m"] <= 0.001 or comparison["usd_vertices_match_raw_stl_max_m"] <= 0.001:
        return "source_mesh_matches_authored_vertices"
    return "authored_vertices_differ_from_source"


def _offset(prim) -> float | None:
    from pxr import PhysxSchema

    if not prim.HasAPI(PhysxSchema.PhysxCollisionAPI):
        return None
    attribute = PhysxSchema.PhysxCollisionAPI(prim).GetContactOffsetAttr()
    return None if not attribute.HasAuthoredValue() else float(attribute.Get())


def _scene_offset(stage) -> dict:
    from pxr import PhysxSchema, Usd

    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        if not prim.HasAPI(PhysxSchema.PhysxSceneAPI):
            continue
        api = PhysxSchema.PhysxSceneAPI(prim)
        names = [name for name in dir(api) if "ontact" in name or "ffset" in name]
        value = None
        for name in ("GetContactOffsetAttr", "GetDefaultContactOffsetAttr"):
            if hasattr(api, name):
                attribute = getattr(api, name)()
                if attribute.HasAuthoredValue():
                    value = float(attribute.Get())
        return {"prim": str(prim.GetPath()), "contact_offset_m": value, "attributes": names}
    return {"prim": None, "contact_offset_m": None, "attributes": []}


def _body_centroid(robot, link, points):
    return support._body_cloud(robot, link, points).mean(axis=0)


def _body_origin(robot, link) -> list[float]:
    index = list(robot.body_names).index(link)
    return [float(v) for v in robot.data.body_pos_w[0, index].detach().cpu().tolist()]


def _joint_velocity(robot, index) -> float | None:
    value = getattr(robot.data, "joint_vel", None)
    if value is None:
        return None
    return float(value[0, index].detach().cpu())


def _arm_efforts(robot):
    joint_ids, _ = robot.find_joints(list(diag.JOINTS[:5]), preserve_order=True)
    for name in ("applied_torque", "computed_torque", "joint_effort"):
        value = getattr(robot.data, name, None)
        if value is not None:
            return [float(value[0, index].detach().cpu()) for index in joint_ids]
    return None


def _effort(robot):
    joint_ids, _ = robot.find_joints(["gripper"], preserve_order=True)
    for name in ("applied_torque", "computed_torque", "joint_effort"):
        value = getattr(robot.data, name, None)
        if value is not None:
            return float(value[0, joint_ids[0]].detach().cpu())
    return None


def _angle(left, right) -> float:
    cosine = float(np.clip(np.dot(_unit(left), _unit(right)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _unit(vector):
    value = np.asarray(vector, dtype=np.float64)
    length = float(np.linalg.norm(value))
    return value / length if length > 1e-12 else value


def _compact(steps: list[dict]) -> list[dict]:
    kept = []
    for sample in steps:
        row = dict(sample)
        row.pop("arm_target_rad", None)
        kept.append(row)
    return kept


def _close() -> dict:
    import torch

    selected = _selected_candidate()
    robot, sim, stage, pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    watched = ["/World/Can", "/World/Robot/gripper_link", "/World/Robot/moving_jaw_so101_v1_link"]
    diag._link_sensors(watched)
    diag._report_on(stage, watched)
    corners = support._local_corners(stage)
    local_pieces = [(path, support._link_points(stage, path)) for path in pieces]
    sim.reset()
    diag._report_on(stage, watched)
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    target = list(selected["joint_position_rad"])
    diag._write_state(robot, root, target)
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    measured, errors, can_track, _residuals, _efforts = _hold(sim, robot, can, target, callback)
    settlement = settle_result(len(errors), errors)
    moved = float(np.linalg.norm(np.asarray(can_track[-1]) - np.asarray(can_track[0])))
    sample = _step_sample(0, robot, can, stage, corners, local_pieces, callback, {"direction": [0, 1, 0]}, target)
    if moved > 0.005:
        centering = {"applied": False, "reason": "can_moved_during_settle", "can_motion_m": moved}
        blocked = _blocked_close(selected, settlement, sample, centering, subscription, errors)
        blocked["can_track_m"] = can_track
        blocked["lift"] = {"status": "blocked", "reason": "can_moved_during_settle", "stage5": "blocked"}
        return blocked
    centering = _center(robot, sample, root, measured)
    centering["precomputed_shift_m"] = selected.get("centering_shift_m")
    open_target = list(target)
    if centering["applied"]:
        measured, errors, centered_track, residuals, efforts = _hold(sim, robot, can, centering["joints_rad"], callback)
        can_track = can_track + centered_track
        shifted = float(np.linalg.norm(np.asarray(centered_track[-1]) - np.asarray(centered_track[0])))
        settlement = settle_result(len(errors), errors)
        centering["residuals_rad"] = residuals[-1]
        centering["efforts_nm"] = efforts
        centering["can_motion_m"] = shifted
        if settlement["settled"] and shifted <= 0.005:
            target = centering["joints_rad"]
            sample = _step_sample(0, robot, can, stage, corners, local_pieces, callback, {"direction": centering.get("direction", [0, 1, 0])}, target)
        else:
            centering["used_for_close"] = False
            measured, errors, restored, _residuals, _efforts = _hold(sim, robot, can, open_target, callback)
            can_track = can_track + restored
            settlement = settle_result(len(errors), errors)
            target = open_target
            sample = _step_sample(0, robot, can, stage, corners, local_pieces, callback, {"direction": [0, 1, 0]}, target)
    if not settlement["settled"]:
        return _blocked_close(selected, settlement, sample, centering, subscription, errors)
    axis = _closing_axis(sim, robot, stage, pieces, diag._read_joints(robot), root)
    history, outcome = _drive_close(sim, robot, can, stage, corners, local_pieces, callback, axis, target)
    lift = _drive_lift(sim, robot, can, stage, corners, local_pieces, callback, root, history) if outcome["bilateral"]["passed"] else {
        "status": "blocked",
        "reason": "bilateral_contact_absent",
        "stage5": "blocked",
    }
    return {
        "status": "measured",
        "reason": outcome["reason"],
        "candidate": selected["grasp"],
        "retreat_m": selected.get("retreat_m"),
        "settlement": settlement,
        "arm_errors_rad": errors[-12:],
        "can_track_m": can_track,
        "centering": centering,
        "preclose_gaps": {"fixed_m": sample["fixed_inward"].get("signed_separation_m"), "moving_m": sample["moving_inward"].get("signed_separation_m")},
        "closure": outcome,
        "steps": history,
        "lift": lift,
        "subscription_retained": subscription is not None,
    }


def _selected_candidate() -> dict:
    data = json.loads((OUT / "candidates.json").read_text())
    selected = next(row for row in data["candidates"] if row.get("geometry_passed"))
    centered = OUT / "centered.json"
    if centered.exists():
        override = json.loads(centered.read_text())
        selected = dict(selected)
        selected["joint_position_rad"] = override["joints_rad"]
        selected["centering_shift_m"] = override["shift_m"]
    return selected


def _hold(sim, robot, can, joints, callback):
    errors = []
    residuals = []
    can_positions = []
    measured = list(joints)
    before = [float(v) for v in can.data.root_pos_w[0].detach().cpu().tolist()]
    can_positions.append(before)
    for _ in range(240):
        diag._command(robot, joints)
        callback.step = len(errors)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        measured = diag._read_joints(robot)
        can_positions.append([float(v) for v in can.data.root_pos_w[0].detach().cpu().tolist()])
        residual = [abs(measured[index] - joints[index]) for index in range(5)]
        residuals.append(residual)
        errors.append(max(residual))
        if len(errors) >= 30 and max(errors[-3:]) <= 0.02:
            break
    return measured, errors, can_positions, residuals, _arm_efforts(robot)


def _center(robot, sample, root, measured) -> dict:
    fixed = sample["fixed_inward"]
    moving = sample["moving_inward"]
    if fixed.get("signed_separation_m") is None or moving.get("signed_separation_m") is None:
        return {"applied": False, "reason": "inward_gap_missing"}
    shift = centering_shift(fixed["signed_separation_m"], moving["signed_separation_m"], fixed["normal"], moving["normal"])
    if shift["status"] != "solved" or float(np.linalg.norm(shift["shift_m"])) < 0.001:
        return {"applied": False, "reason": shift["reason"], "shift_m": shift["shift_m"]}
    model = load_urdf(URDF_PATH)
    transforms = model.link_transforms(model.controlled_positions(list(measured)), _base(root))
    pose = transforms["gripper_link"] @ model.tcp_in_gripper()
    target = pose[:3, 3] + np.asarray(shift["shift_m"], dtype=np.float64)
    solved = solve_ik(model, target, pose[:3, 2], measured, damping=0.05, base=_base(root))
    if not solved["solved"]:
        return {"applied": False, "reason": "centering_ik_failed", "shift_m": shift["shift_m"], "position_error_m": solved["position_error_m"]}
    delta = max(abs(solved["joint_position_rad"][index] - measured[index]) for index in range(5))
    if delta > 0.15:
        return {"applied": False, "reason": "centering_solution_not_local", "shift_m": shift["shift_m"], "max_joint_change_rad": delta}
    return {"applied": True, "reason": "equalize_inward_gaps", "shift_m": shift["shift_m"], "joints_rad": solved["joint_position_rad"], "direction": pose[:3, 2].tolist(), "max_joint_change_rad": delta}


def _drive_close(sim, robot, can, stage, corners, local_pieces, callback, axis, target) -> tuple[list[dict], dict]:
    start = np.asarray(can.data.root_pos_w[0].detach().cpu().numpy(), dtype=np.float64)
    start_quat = [float(v) for v in can.data.root_quat_w[0].detach().cpu().tolist()]
    noise = _noise_floor(callback)
    callback.raw.clear()
    history = []
    flags = []
    tracked = 0
    opening = 0
    stop_motion = 0.0
    stop_turn = 0.0
    command = list(target)
    reason = "step_budget"
    for _ in range(4000):
        measured = diag._read_joints(robot)
        step = 0.002 if measured[5] < 0.55 else 0.005
        if abs(measured[5] - command[5]) <= 0.002:
            tracked += 1
        else:
            tracked = 0
        if tracked >= 3:
            command = list(measured)
            command[5] = measured_next_target(measured[5], -1.0, step)
            tracked = 0
        if command[5] <= -0.174533:
            reason = "gripper_limit"
            break
        diag._command(robot, command)
        callback.step = len(history)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        sample = _step_sample(len(history), robot, can, stage, corners, local_pieces, callback, axis, command)
        sample["class_counts"] = _classes(sample_events(callback, sample["step"]), noise)
        flag = _pad_flags(sample, noise)
        flags.append(flag)
        sample["pad_flags"] = flag
        history.append(_brief_step(sample))
        motion = float(np.linalg.norm(np.asarray(sample["can_position_m"]) - start))
        turned = _angle(quat_wxyz_to_matrix(start_quat)[:3, 2], quat_wxyz_to_matrix(sample["can_quaternion_wxyz"])[:3, 2])
        if flag["nonpad"]:
            reason = "nonpad_contact"
            break
        effort = sample["gripper_effort_nm"]
        sprung = effort is not None and abs(effort) >= 2.4 and sample["gripper_measured_rad"] > command[5] + 0.01
        opening = opening + 1 if sprung else 0
        if opening >= 3:
            reason = "effort_limit_tracking_stopped"
            break
        stop_motion = motion
        stop_turn = turned
        if motion > 0.005 or turned > 5.0:
            if not (flag["fixed_loaded"] and flag["moving_loaded"]):
                reason = "can_moved_before_bilateral"
                break
        if loaded_bilateral(flags)["passed"]:
            reason = "bilateral_contact"
            break
    return [_thin(row) for row in history], {
        "reason": reason,
        "noise_floor_n_s": noise,
        "bilateral": loaded_bilateral(flags),
        "can_motion_m": stop_motion,
        "can_rotation_deg": stop_turn,
        "final_gripper_rad": None if not history else history[-1]["gripper_measured_rad"],
        "final_gaps_m": None
        if not history
        else {
            "fixed": history[-1]["fixed_inward"].get("signed_separation_m"),
            "moving": history[-1]["moving_inward"].get("signed_separation_m"),
        },
    }


def _drive_lift(sim, robot, can, stage, corners, local_pieces, callback, root, history) -> dict:
    model = load_urdf(URDF_PATH)
    pose = _tcp_pose(robot, model)
    measured = diag._read_joints(robot)
    waypoints = []
    for distance in (0.002, 0.004, 0.006, 0.008, 0.010):
        target = pose[:3, 3] + np.array([0.0, 0.0, distance])
        solved = solve_ik(model, target, pose[:3, 2], measured, damping=0.05, base=_base(root))
        if not solved["solved"]:
            return {"status": "blocked", "reason": "lift_ik_failed", "stage5": "blocked", "position_error_m": solved["position_error_m"]}
        waypoints.append(solved["joint_position_rad"])
    limits = effective_velocity_limits({"urdf": [10.0] * 6, "actuator": [1.5] * 6, "live": [1.5] * 6})
    for waypoint in waypoints:
        current = diag._read_joints(robot)
        duration = segment_duration_s([abs(waypoint[index] - current[index]) for index in range(6)], limits)
        for sample in sample_quintic(current, waypoint, max(int(duration["steps"]), 2)):
            diag._command(robot, sample)
            sim.step(render=False)
            robot.update(diag.TIMESTEP_S)
            can.update(diag.TIMESTEP_S)
    held = _hold_lift(sim, robot, can, diag._read_joints(robot), 120)
    return {"status": "measured" if held["cleared"] else "blocked", "reason": held["reason"], "stage5": "passed" if held["cleared"] else "blocked", "hold": held}


def _hold_lift(sim, robot, can, joints, steps) -> dict:
    bottom = []
    for _ in range(steps):
        diag._command(robot, joints)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        bottom.append(float(can.data.root_pos_w[0, 2].detach().cpu()) - 0.845598)
    cleared = min(bottom) >= 0.010
    return {"cleared": cleared, "reason": "held_10mm" if cleared else "can_below_10mm", "minimum_bottom_clearance_m": min(bottom)}


def _blocked_close(selected, settlement, sample, centering, subscription, errors) -> dict:
    return {
        "status": "measured",
        "reason": "settling_timeout",
        "candidate": selected["grasp"],
        "settlement": settlement,
        "arm_errors_rad": errors[-12:],
        "centering": centering,
        "preclose_gaps": {"fixed_m": sample["fixed_inward"].get("signed_separation_m"), "moving_m": sample["moving_inward"].get("signed_separation_m")},
        "closure": {"reason": "not_started", "bilateral": {"passed": False}},
        "lift": {"status": "blocked", "reason": "settling_timeout", "stage5": "blocked"},
        "subscription_retained": subscription is not None,
    }


def _pad_flags(sample, noise) -> dict:
    fixed = _pair(sample, "pad_piece_fixed")
    moving = _pair(sample, "pad_piece_moving")
    return {
        "fixed_loaded": _loaded(fixed, noise),
        "moving_loaded": _loaded(moving, noise),
        "nonpad": any("sts3215" in "".join(item["pair"]) or "wrist" in "".join(item["pair"]) for item in sample["contacts"]),
    }


def _pair(sample, token):
    return next((item for item in sample["contacts"] if any(token in path for path in item["pair"])), None)


def _loaded(contact, noise) -> bool:
    if contact is None or contact.get("separation_m") is None or contact.get("impulse_norm") is None:
        return False
    return contact["separation_m"] <= 0.001 and contact["impulse_norm"] > noise


def _noise_floor(callback) -> float:
    """Largest impulse that is not the can resting on the table.

    The table support is a real load. It is not the sensor noise floor used
    to decide whether a pad contact is loaded.
    """
    values = []
    for event in callback.raw:
        pair = event.get("collider0", "") + event.get("collider1", "")
        if "Table" in pair:
            continue
        contact = (event.get("contacts") or [{}])[0]
        if contact.get("impulse") is not None:
            values.append(float(np.linalg.norm(contact["impulse"])))
    return max(values) if values else 0.0


def sample_events(callback, step):
    return [event for event in callback.raw if event["step"] == step]


def _brief_step(sample) -> dict:
    return sample


def _thin(sample) -> dict:
    return {
        "step": sample["step"],
        "gripper_target_rad": sample["gripper_target_rad"],
        "gripper_measured_rad": sample["gripper_measured_rad"],
        "gripper_effort_nm": sample["gripper_effort_nm"],
        "fixed_gap_m": sample["fixed_inward"].get("signed_separation_m"),
        "moving_gap_m": sample["moving_inward"].get("signed_separation_m"),
        "fixed_path": sample["fixed_inward"].get("path"),
        "moving_path": sample["moving_inward"].get("path"),
        "can_position_m": sample["can_position_m"],
        "pad_flags": sample.get("pad_flags"),
        "contacts": sample["contacts"][:4],
    }


def _tcp_pose(robot, model):
    index = list(robot.body_names).index("gripper_link")
    position = np.asarray(robot.data.body_pos_w[0, index].detach().cpu().numpy(), dtype=np.float64)
    quaternion = [float(v) for v in robot.data.body_quat_w[0, index].detach().cpu().tolist()]
    pose = quat_wxyz_to_matrix(quaternion)
    pose[:3, 3] = position
    return pose @ model.tcp_in_gripper()


def _base(root):
    values = [float(v) for v in root[0].detach().cpu().tolist()]
    pose = quat_wxyz_to_matrix(values[3:])
    pose[:3, 3] = values[:3]
    return pose


def _figure(steps, axis) -> None:
    return None


if __name__ == "__main__":
    raise SystemExit(main())
