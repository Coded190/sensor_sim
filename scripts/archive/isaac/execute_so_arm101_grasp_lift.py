"""Track the open-jaw alignment, close until bilateral contact, then lift once.

The table is spawned in this scene the same way as the corrected lift routine.
The can pose is not rewritten after the scene is initialized.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

import diagnose_so_arm101_can_support as support
import diagnose_so_arm101_pad_runtime_contact as diag
from sensor_sim.scene_gen.grasp_alignment import (
    can_between_pads,
    centering_shift,
    closure_step_rad,
    consecutive_bilateral,
    increment_settled,
    lift_cleared,
    one_sided_abort,
    relative_slip,
)
from sensor_sim.scene_gen.ready_trajectory import (
    EVALUATION_ACCELERATION_RAD_S2,
    effective_velocity_limits,
    sample_quintic,
    segment_duration_s,
)
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import solve_ik
from sensor_sim.scene_gen.start_state import URDF_PATH
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

OUT = diag.OUT.parent / "so_arm101_grasp_alignment_v1"
ALIGNMENT = OUT / "alignment.json"
GRIPPER_LOWER = -0.174533
GRIPPER_EFFORT = 2.5


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
    report = {"status": "failed", "simulation_device": "cpu"}
    try:
        report.update(_execute())
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        path = OUT / "grasp_lift.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=grasp_lift status={report.get('status')} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report.get("status") in {"passed", "failed", "blocked"} else 1


def _execute() -> dict:
    import torch

    alignment = json.loads(ALIGNMENT.read_text(encoding="utf-8"))
    if alignment.get("status") != "passed":
        return {"status": "blocked", "reason": "alignment_not_ready"}
    robot, sim, stage, pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    diag._link_sensors(["/World/Can"])
    diag._report_on(stage, ["/World/Can"])
    corners = support._local_corners(stage)
    local_pieces = [(path, support._link_points(stage, path)) for path in pieces]
    sim.reset()
    diag._report_on(stage, ["/World/Can"])
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text(encoding="utf-8"))
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, list(start["joint_position_rad"]))
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    model = load_urdf(URDF_PATH)
    base = quat_wxyz_to_matrix(start["root_quaternion_wxyz"], start["root_position_m"])
    path = alignment["selected_path_joints_rad"]
    approach = []
    for index, target in enumerate(path):
        tracked = _track(sim, robot, can, target, 150, 0.02)
        approach.append({"index": index, "target_rad": target, **tracked})
        if not tracked["settled"]:
            return _result("failed", "approach_not_tracked", approach, None, None, subscription)
    live = _live_gaps(robot, can, stage, corners, local_pieces)
    correction = None
    if not _ready(live):
        correction = _correct(model, base, robot, sim, can, stage, corners, local_pieces, live)
        live = correction["live_after"]
        if not _ready(live):
            return _result("failed", "alignment_gaps_not_open", approach, live, None, subscription, correction)
    callback.raw.clear()
    closure = _close(sim, robot, can, stage, corners, local_pieces, callback, alignment["centering_shift"])
    lift = None
    if closure["status"] == "passed":
        lift = _lift(sim, robot, can, stage, corners, local_pieces, callback, model, base)
    status = "passed" if lift and lift["status"] == "passed" else closure["status"]
    reason = lift["reason"] if lift else closure["reason"]
    return _result(status, reason, approach, live, closure, subscription, correction, lift)


def _track(sim, robot, can, target, limit: int, tolerance: float) -> dict:
    errors = []
    for _ in range(limit):
        diag._command(robot, target)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        measured = diag._read_joints(robot)
        error = [measured[index] - target[index] for index in range(5)]
        errors.append(max(abs(value) for value in error))
        recent = errors[-10:]
        steady = len(recent) == 10 and max(recent) - min(recent) <= 0.001 and max(recent) <= max(tolerance, 0.03)
        if len(errors) >= 3 and max(errors[-3:]) <= tolerance or steady:
            return {
                "settled": True,
                "steps": len(errors),
                "measured_rad": measured,
                "max_error_rad": errors[-1],
                "steady_residual": bool(errors[-1] > tolerance),
            }
    measured = diag._read_joints(robot)
    return {"settled": False, "steps": limit, "measured_rad": measured, "max_error_rad": errors[-1] if errors else None, "steady_residual": False}


def _ready(live: dict) -> bool:
    fixed = live["fixed_gap_m"]
    moving = live["moving_gap_m"]
    return fixed is not None and moving is not None and fixed > 0.002 and moving > 0.002 and not live["fit"]["offset_to_one_side"]


def _correct(model, base, robot, sim, can, stage, corners, local_pieces, live) -> dict:
    measured = diag._read_joints(robot)
    state = model.link_transforms(model.controlled_positions(measured), base)["gripper_link"] @ model.tcp_in_gripper()
    shift = centering_shift(live["fixed_gap_m"], live["moving_gap_m"], live["fixed_normal"], live["moving_normal"])
    solved = solve_ik(
        model,
        state[:3, 3] + np.asarray(shift["shift_m"]),
        state[:3, 2],
        measured,
        damping=0.05,
        base=base,
        position_tolerance_m=0.001,
        approach_tolerance_deg=1.0,
    )
    tracked = _track(sim, robot, can, solved["joint_position_rad"], 120, 0.02)
    return {"shift": shift, "solved": solved["solved"], "tracked": tracked, "live_after": _live_gaps(robot, can, stage, corners, local_pieces)}


def _close(sim, robot, can, stage, corners, local_pieces, callback, _shift) -> dict:
    measured = diag._read_joints(robot)
    command_gripper = measured[5]
    sign = -1.0
    position, quaternion = _can_pose(can)
    origin = np.asarray(position)
    origin_rotation = quat_wxyz_to_matrix(quaternion)[:3, :3]
    previous_gap = None
    contact_started = False
    flags = []
    rows = []
    for increment in range(40):
        command_gripper = command_gripper + sign * closure_step_rad(contact_started)
        target_gripper = command_gripper
        if target_gripper < GRIPPER_LOWER + 0.005:
            return {"status": "failed", "reason": "joint_limit", "increments": rows, "bilateral": consecutive_bilateral(flags)}
        command = diag._read_joints(robot)
        command[5] = target_gripper
        errors = []
        settled = False
        for _ in range(90):
            diag._command(robot, command)
            callback.step = increment
            sim.step(render=False)
            robot.update(diag.TIMESTEP_S)
            can.update(diag.TIMESTEP_S)
            error = diag._read_joints(robot)[5] - command[5]
            errors.append(error)
            if increment_settled(errors):
                settled = True
                break
            if len(errors) >= 30 and abs(errors[-1]) >= abs(errors[-10]) - 1e-4:
                break
        live = _live_gaps(robot, can, stage, corners, local_pieces)
        events = [event for event in callback.raw if event["step"] == increment]
        contacts = support._classify(events)
        intended = _intended(contacts, local_pieces, robot)
        position, quaternion = _can_pose(can)
        motion = float(np.linalg.norm((np.asarray(position) - origin)[:2]))
        rotation = relative_slip(origin, position, origin_rotation, quat_wxyz_to_matrix(quaternion)[:3, :3])
        gap = live["moving_minimum_gap_m"]
        decreased = previous_gap is None or (gap is not None and gap < previous_gap - 1.0e-5)
        effort = _gripper_effort(robot)
        bottom = live["bottom_z_m"]
        abort = one_sided_abort(
            motion,
            rotation["rotation_deg"],
            decreased or not contact_started,
            intended["on_pad"],
            settled,
            effort is not None and abs(effort) >= 0.98 * GRIPPER_EFFORT,
            False,
            bottom is not None and bottom > diag.SUPPORT_Z - 0.001,
            bool(contacts["other_robot"]),
        )
        both = bool(contacts["fixed_pad"]) and bool(contacts["moving_pad"]) and intended["on_pad"]
        flags.append({"fixed": bool(contacts["fixed_pad"]) and intended["fixed_near_surface"], "moving": bool(contacts["moving_pad"]) and intended["moving_near_surface"]})
        rows.append(
            {
                "increment": increment,
                "command_rad": command[5],
                "measured_rad": diag._read_joints(robot)[5],
                "settled": settled,
                "jaw_gap_m": live["jaw_gap_m"],
                "fixed_gap_m": live["fixed_gap_m"],
                "moving_gap_m": live["moving_gap_m"],
                "moving_minimum_gap_m": live["moving_minimum_gap_m"],
                "can_position_m": position,
                "counts": {name: len(events) for name, events in contacts.items()},
                "contact_pairs": _pairs(events),
                "gripper_effort_nm": effort,
                "intended": intended,
                "horizontal_motion_m": motion,
                "rotation_deg": rotation["rotation_deg"],
                "abort": abort,
            }
        )
        if contacts["fixed_pad"] or contacts["moving_pad"]:
            contact_started = True
        previous_gap = gap
        bilateral = consecutive_bilateral(flags)
        if bilateral["passed"]:
            return {"status": "passed", "reason": "bilateral_contact", "increments": rows, "bilateral": bilateral, "final_contacts": _contact_sample(contacts)}
        if abort["stop"]:
            return {"status": "failed", "reason": "closure_abort", "abort_reasons": abort["reasons"], "increments": rows, "bilateral": bilateral}
    return {"status": "failed", "reason": "closure_step_limit", "increments": rows, "bilateral": consecutive_bilateral(flags)}


def _lift(sim, robot, can, stage, corners, local_pieces, callback, model, base) -> dict:
    hold = _hold(sim, robot, can, callback, 60)
    if not hold["both_pads_held"]:
        return {"status": "failed", "reason": "hold_lost_contact", "stage": "pre_lift_hold", "hold": hold}
    limits = _velocity_limits(robot, model)
    first = _raise(sim, robot, can, stage, corners, local_pieces, callback, model, base, limits, 0.010, 0.010, 120, "lift_10")
    if first["status"] != "passed":
        return first
    second = _raise(sim, robot, can, stage, corners, local_pieces, callback, model, base, limits, 0.015, 0.025, 240, "lift_15")
    if second["status"] != "passed":
        return {"status": "failed", "reason": second["reason"], "stage": "lift_15", "lift_10": first, "lift_15": second}
    lowered = _lower_and_release(sim, robot, can, model, base, limits, first["start_joints_rad"])
    return {"status": "passed", "reason": "lift_held", "hold": hold, "velocity_limits_rad_s": limits, "lift_10": first, "lift_15": second, "lower": lowered}


def _raise(sim, robot, can, stage, corners, local_pieces, callback, model, base, limits, height_m: float, required_clearance_m: float, hold_steps: int, name: str) -> dict:
    measured = diag._read_joints(robot)
    state = model.link_transforms(model.controlled_positions(measured), base)["gripper_link"] @ model.tcp_in_gripper()
    target = state[:3, 3] + np.array([0.0, 0.0, height_m])
    solved = solve_ik(model, target, state[:3, 2], measured, damping=0.05, base=base, position_tolerance_m=0.001, approach_tolerance_deg=1.0)
    if not solved["solved"]:
        return {"status": "failed", "reason": "lift_ik_not_solved", "stage": name, "ik": {key: solved[key] for key in ("reason", "position_error_m", "approach_error_deg")}}
    timing = segment_duration_s(np.asarray(solved["joint_position_rad"]) - np.asarray(measured), limits, EVALUATION_ACCELERATION_RAD_S2)
    samples = sample_quintic(measured, solved["joint_position_rad"], timing["steps"])
    peaks = _peaks(samples)
    start_bottom = _live_gaps(robot, can, stage, corners, local_pieces)["bottom_z_m"]
    start_pose = _can_pose(can)
    start_gripper = _gripper_pose(robot)
    for sample in samples:
        diag._command(robot, sample)
        callback.step = callback.step + 1
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
    held = []
    minimum_bottom = None
    lost = None
    for index in range(hold_steps):
        diag._command(robot, samples[-1])
        callback.step = callback.step + 1
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        live = _live_gaps(robot, can, stage, corners, local_pieces) if index % 10 == 0 or index == hold_steps - 1 else None
        bottom = support.can_bottom_z(corners, *_can_arrays(can)) if live is None else live["bottom_z_m"]
        minimum_bottom = bottom if minimum_bottom is None else min(minimum_bottom, bottom)
        events = [event for event in callback.raw if event["step"] == callback.step]
        contacts = support._classify(events)
        both = bool(contacts["fixed_pad"]) and bool(contacts["moving_pad"])
        pose = _can_pose(can)
        slip = _slip(start_pose, start_gripper, pose, _gripper_pose(robot))
        if not both or slip["slipped"] or (bottom is not None and bottom < diag.SUPPORT_Z + required_clearance_m - 0.001):
            lost = {"step": index, "both_pads": both, "slip": slip, "bottom_z_m": bottom}
            break
        if index % 30 == 0:
            held.append({"step": index, "bottom_z_m": bottom, "both_pads": both, "slip": slip})
    decision = lift_cleared(
        minimum_bottom if minimum_bottom is not None else diag.SUPPORT_Z,
        diag.SUPPORT_Z,
        required_clearance_m,
        lost is None,
        bool(lost and lost.get("slip", {}).get("slipped")),
    )
    passed = decision["passed"]
    return {
        "status": "passed" if passed else "failed",
        "reason": "height_held" if passed else "lift_not_held",
        "stage": name,
        "height_command_m": height_m,
        "timing": timing,
        "peaks": peaks,
        "ik_error_m": solved["position_error_m"],
        "start_bottom_z_m": start_bottom,
        "minimum_bottom_z_m": minimum_bottom,
        "required_bottom_z_m": diag.SUPPORT_Z + required_clearance_m,
        "lost": lost,
        "samples": held,
        "start_joints_rad": measured,
    }


def _lower_and_release(sim, robot, can, model, base, limits, grasp_joints) -> dict:
    measured = diag._read_joints(robot)
    goal = list(grasp_joints)
    goal[5] = measured[5]
    timing = segment_duration_s(np.asarray(goal) - np.asarray(measured), limits)
    for sample in sample_quintic(measured, goal, timing["steps"]):
        diag._command(robot, sample)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
    released = diag._read_joints(robot)
    released[5] = min(1.26536425, released[5] + 0.2)
    _track(sim, robot, can, released, 40, 0.02)
    return {"status": "measured", "reason": "lowered_and_opened", "timing": timing, "final_joints_rad": diag._read_joints(robot)}


def _hold(sim, robot, can, callback, steps: int) -> dict:
    command = diag._read_joints(robot)
    both = 0
    for index in range(steps):
        diag._command(robot, command)
        callback.step = callback.step + 1
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
        events = [event for event in callback.raw if event["step"] == callback.step]
        contacts = support._classify(events)
        both += int(bool(contacts["fixed_pad"]) and bool(contacts["moving_pad"]))
    return {"steps": steps, "bilateral_steps": both, "both_pads_held": both == steps, "can_position_m": _can_pose(can)[0], "joints_rad": diag._read_joints(robot)}


def _live_gaps(robot, can, stage, corners, local_pieces) -> dict:
    del stage
    can_points = support._can_world(can, corners)
    fixed = _world_pieces(robot, local_pieces, "pad_piece_fixed")
    moving = _world_pieces(robot, local_pieces, "pad_piece_moving")
    fixed_face = support._facing_piece(fixed, can_points, np.array([0.0, 0.0, 1.0]))
    moving_face = support._facing_piece(moving, can_points, np.array([0.0, 0.0, 1.0]))
    moving_nearest = support._closest_piece(moving, can_points)
    jaw = support._closest_between(fixed, moving)
    position = can_points.mean(axis=0)
    bottom = support.can_bottom_z(corners, *_can_arrays(can))
    fixed_gap = fixed_face.get("signed_separation_m")
    moving_gap = moving_face.get("signed_separation_m")
    fit = can_between_pads(fixed_gap if fixed_gap is not None else -1.0, moving_gap if moving_gap is not None else -1.0, 0.0, 0.03)
    return {
        "fixed_gap_m": fixed_gap,
        "moving_gap_m": moving_gap,
        "moving_minimum_gap_m": None if moving_nearest is None else moving_nearest.get("signed_separation_m"),
        "fixed_normal": fixed_face.get("normal"),
        "moving_normal": moving_face.get("normal"),
        "jaw_gap_m": None if jaw is None else jaw.get("signed_separation_m"),
        "bottom_z_m": bottom,
        "can_centroid_m": position.tolist(),
        "fit": fit,
    }


def _world_pieces(robot, local_pieces, token: str) -> list[dict]:
    rows = []
    for path, points in local_pieces:
        if token not in path:
            continue
        rows.append({"path": path, "points": support._body_cloud(robot, path.split("/")[3], points)})
    return rows


def _intended(contacts: dict, local_pieces, robot) -> dict:
    fixed = _near_surface(contacts["fixed_pad"], local_pieces, robot)
    moving = _near_surface(contacts["moving_pad"], local_pieces, robot)
    other = bool(contacts["other_robot"])
    return {
        "on_pad": not other,
        "fixed_near_surface": fixed,
        "moving_near_surface": moving,
        "servo_or_wrist": other,
    }


def _near_surface(events: list[dict], local_pieces, robot) -> bool:
    if not events:
        return False
    for event in events[:4]:
        for contact in event.get("contacts") or []:
            point = np.asarray(contact["position"], dtype=np.float64)
            for path, points in local_pieces:
                if path not in (event["collider0"], event["collider1"]):
                    continue
                world = support._body_cloud(robot, path.split("/")[3], points)
                if float(np.linalg.norm(world - point, axis=1).min()) <= 0.001:
                    return True
            if abs(float(contact.get("separation", 1.0))) <= 0.001:
                return True
    return False


def _velocity_limits(robot, model) -> list[float]:
    joint_ids, _ = robot.find_joints(list(diag.JOINTS), preserve_order=True)
    live = None
    for name in ("joint_vel_limits", "joint_velocity_limits"):
        value = getattr(robot.data, name, None)
        if value is not None:
            live = [float(item) for item in value[0, joint_ids].detach().cpu().tolist()]
    actuator = {name: None for name in diag.JOINTS}
    for item in robot.actuators.values():
        limit = getattr(item, "velocity_limit_sim", None)
        number = _first(limit)
        for name in item.joint_names:
            if name in actuator and number is not None:
                actuator[name] = number
    urdf = [model.joint(name).velocity for name in CONTROLLED_JOINTS]
    return effective_velocity_limits({"urdf": urdf, "actuator_velocity_limit_sim": [actuator[name] for name in diag.JOINTS], "articulation_joint_vel_limits": live})


def _peaks(samples: list[list[float]]) -> dict:
    rows = np.asarray(samples, dtype=np.float64)
    if len(rows) < 3:
        return {"peak_velocity_rad_s": None, "peak_acceleration_rad_s2": None}
    velocity = np.diff(rows, axis=0) / diag.TIMESTEP_S
    acceleration = np.diff(velocity, axis=0) / diag.TIMESTEP_S
    return {
        "peak_velocity_rad_s": np.max(np.abs(velocity), axis=0).tolist(),
        "peak_acceleration_rad_s2": np.max(np.abs(acceleration), axis=0).tolist(),
        "acceleration_bound_rad_s2": EVALUATION_ACCELERATION_RAD_S2,
        "acceleration_bound_is_evaluation_choice": True,
    }


def _slip(start_pose, start_gripper, pose, gripper) -> dict:
    start_relative = _relative(start_pose, start_gripper)
    end_relative = _relative(pose, gripper)
    measured = relative_slip(start_relative[0], end_relative[0], start_relative[1], end_relative[1])
    return measured


def _relative(can_pose, gripper_pose):
    position, quaternion = can_pose
    origin, rotation = gripper_pose
    local = rotation.T @ (np.asarray(position) - origin)
    can_rotation = quat_wxyz_to_matrix(quaternion)[:3, :3]
    return local, rotation.T @ can_rotation


def _gripper_pose(robot):
    index = list(robot.body_names).index("gripper_link")
    position = robot.data.body_pos_w[0, index].detach().cpu().numpy()
    quaternion = [float(value) for value in robot.data.body_quat_w[0, index].detach().cpu().tolist()]
    return position, quat_wxyz_to_matrix(quaternion)[:3, :3]


def _can_pose(can):
    position = [float(value) for value in can.data.root_pos_w[0].detach().cpu().tolist()]
    quaternion = [float(value) for value in can.data.root_quat_w[0].detach().cpu().tolist()]
    return position, quaternion


def _can_arrays(can):
    position, quaternion = _can_pose(can)
    return position, quat_wxyz_to_matrix(quaternion)[:3, :3]


def _gripper_effort(robot):
    joint_ids, _ = robot.find_joints(["gripper"], preserve_order=True)
    for name in ("applied_torque", "computed_torque", "joint_effort"):
        value = getattr(robot.data, name, None)
        if value is not None:
            return float(value[0, joint_ids[0]].detach().cpu())
    return None


def _pairs(events: list[dict]) -> list[dict]:
    rows = {}
    for event in events:
        if "Can" not in event["collider0"] and "Can" not in event["collider1"]:
            continue
        key = tuple(sorted((event["collider0"], event["collider1"])))
        separation = None if not event.get("contacts") else event["contacts"][0].get("separation")
        current = rows.get(key)
        if current is None or (separation is not None and (current["separation_m"] is None or separation < current["separation_m"])):
            rows[key] = {"pair": list(key), "separation_m": separation}
    return list(rows.values())[:12]


def _contact_sample(contacts: dict) -> dict:
    sample = {}
    for name in ("fixed_pad", "moving_pad", "table"):
        sample[name] = contacts[name][:1]
    return sample


def _first(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        values = value.detach().cpu().flatten().tolist()
        return float(values[0]) if values else None
    try:
        return float(value)
    except TypeError:
        return None


def _result(status, reason, approach, live, closure, subscription, correction=None, lift=None) -> dict:
    return {
        "status": status,
        "reason": reason,
        "approach": approach,
        "live_alignment": live,
        "correction": correction,
        "closure": closure,
        "lift": lift,
        "subscription_retained": subscription is not None,
    }


if __name__ == "__main__":
    raise SystemExit(main())
