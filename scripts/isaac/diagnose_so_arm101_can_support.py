"""Can support in the lift scene: table and can, then the robot, then the pads.

Each case is one fresh CPU process. The table is the same USD the corrected
lift routine spawns.
"""

from __future__ import annotations

import json
import sys
import traceback

import numpy as np

import diagnose_so_arm101_pad_runtime_contact as diag
from sensor_sim.scene_gen.grasp_alignment import can_bottom_z, support_is_stable
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

OUT = diag.OUT.parent / "so_arm101_grasp_alignment_v1"
SUPPORT_Z = diag.SUPPORT_Z


def main() -> int:
    case = sys.argv[1] if len(sys.argv) > 1 else "support_a"
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
    report = {"status": "failed", "case": case, "simulation_device": "cpu"}
    try:
        report.update(_dispatch(case))
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        path = OUT / f"{case}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=can_support case={case} status={report.get('status')} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report.get("status") in {"passed", "measured"} else 1


def _dispatch(case: str) -> dict:
    if case == "support_a":
        return _run(False, False)
    if case == "support_b":
        return _run(True, False)
    if case == "support_c":
        return _run(True, True)
    if case == "geometry":
        return _geometry()
    raise RuntimeError(f"reason=case value={case}")


def _run(robot_enabled: bool, pads_enabled: bool) -> dict:
    import torch
    from pxr import UsdPhysics

    if robot_enabled:
        robot, sim, stage, pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
        if not pads_enabled:
            diag._set_collision(stage, pieces, False)
    else:
        robot = None
        pieces = []
        sim = diag._sim(True)
        stage = diag._stage()
    table = diag._spawn_table()
    can = diag._spawn_can(True)
    diag._link_sensors(["/World/Can"])
    diag._report_on(stage, ["/World/Can"])
    local_corners = _local_corners(stage)
    sim.reset()
    diag._report_on(stage, ["/World/Can"])
    table_rows = []
    for prim in diag._range(stage, "/World/Table"):
        path = str(prim.GetPath()).lower()
        if prim.HasAPI(UsdPhysics.CollisionAPI) or "visual" in path or "collision" in path:
            table_rows.append(diag._describe(prim))
    support_z = _support_height(table_rows)
    if robot is not None:
        start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text(encoding="utf-8"))
        root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
        diag._write_state(robot, root, list(start["joint_position_rad"]))
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    samples = []
    bottoms = []
    speeds = []
    total = 121
    for step in range(total):
        callback.step = step
        sim.step(render=False)
        can.update(diag.TIMESTEP_S)
        if robot is not None:
            robot.update(diag.TIMESTEP_S)
        sample = _sample(step, can, local_corners, callback)
        bottoms.append(sample["bottom_z_m"])
        speeds.append(sample["linear_velocity_m_s"][2])
        if step < 21 or step in (60, 120):
            samples.append(sample)
    classified = _classify(callback.raw)
    errors = [value - support_z for value in bottoms]
    stable = support_is_stable(errors, speeds, bool(classified["table"]))
    return {
        "status": "passed" if stable["passed"] else "failed",
        "reason": "can_supported" if stable["passed"] else "can_not_supported",
        "table_path": table,
        "table_prims": table_rows[:30],
        "support_height_m": support_z,
        "expected_support_height_m": SUPPORT_Z,
        "support_height_error_m": None if support_z is None else support_z - SUPPORT_Z,
        "pads_enabled": pads_enabled,
        "robot_enabled": robot_enabled,
        "piece_count": len(pieces),
        "samples": samples,
        "final_bottom_errors_m": errors[-20:],
        "final_vertical_speeds_m_s": speeds[-20:],
        "classified_counts": {name: len(events) for name, events in classified.items()},
        "sample_contacts": {name: events[:2] for name, events in classified.items()},
        "stable": stable,
        "subscription_retained": subscription is not None,
    }


def _sample(step, can, local_corners, callback) -> dict:
    position = [float(value) for value in can.data.root_pos_w[0].detach().cpu().tolist()]
    quaternion = [float(value) for value in can.data.root_quat_w[0].detach().cpu().tolist()]
    rotation = quat_wxyz_to_matrix(quaternion)[:3, :3]
    linear = [float(value) for value in can.data.root_lin_vel_w[0].detach().cpu().tolist()]
    angular = [float(value) for value in can.data.root_ang_vel_w[0].detach().cpu().tolist()]
    return {
        "step": step,
        "root_position_m": position,
        "root_quaternion_wxyz": quaternion,
        "bottom_z_m": can_bottom_z(local_corners, position, rotation),
        "linear_velocity_m_s": linear,
        "angular_velocity_rad_s": angular,
        "raw_event_count": len(callback.raw),
    }


def _local_corners(stage) -> np.ndarray:
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Can/Collision/geometry/mesh"))
    points = np.array([[float(point[0]), float(point[1]), float(point[2])] for point in mesh.GetPointsAttr().Get()], dtype=np.float64)
    mesh_matrix = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/Can/Collision/geometry/mesh")).ComputeLocalToWorldTransform(0), dtype=np.float64)
    root_matrix = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/Can")).ComputeLocalToWorldTransform(0), dtype=np.float64)
    local = mesh_matrix @ np.linalg.inv(root_matrix)
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    return (homogeneous @ local)[:, :3]


def _support_height(rows: list[dict]) -> float | None:
    tops = []
    for row in rows:
        bounds = row.get("world_bounds")
        if bounds and row.get("collision_api"):
            tops.append(float(bounds[5]))
    return max(tops) if tops else None


def _classify(events: list[dict]) -> dict:
    groups = {"table": [], "fixed_pad": [], "moving_pad": [], "other_robot": []}
    for event in events:
        paths = " ".join(event[name] for name in ("actor0", "actor1", "collider0", "collider1"))
        if "Can" not in paths:
            continue
        if "pad_piece_fixed" in paths:
            groups["fixed_pad"].append(event)
        elif "pad_piece_moving" in paths:
            groups["moving_pad"].append(event)
        elif "Table" in paths:
            groups["table"].append(event)
        elif "Robot" in paths:
            groups["other_robot"].append(event)
    return groups


def _geometry() -> dict:
    import torch

    from sensor_sim.scene_gen.grasp_alignment import can_between_pads, closing_direction, signed_convex_separation

    robot, sim, stage, pieces, _sensors = diag._robot_with_pieces(True, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True)
    diag._link_sensors(["/World/Can"])
    sim.reset()
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text(encoding="utf-8"))
    joints = list(start["joint_position_rad"])
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, joints)
    for _ in range(5):
        diag._command(robot, joints)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        can.update(diag.TIMESTEP_S)
    can_points = _can_world(can, _local_corners(stage))
    fixed = _pad_cloud(stage, robot, [path for path in pieces if "pad_piece_fixed" in path])
    moving = _pad_cloud(stage, robot, [path for path in pieces if "pad_piece_moving" in path])
    fixed_gap = _closest_piece(fixed, can_points)
    moving_gap = _closest_piece(moving, can_points)
    fixed_face = _facing_piece(fixed, can_points, np.array([0.0, 0.0, 1.0]))
    moving_face = _facing_piece(moving, can_points, np.array([0.0, 0.0, 1.0]))
    jaw = _closest_between(fixed, moving)
    positive = _pad_shift(sim, robot, stage, pieces, joints, root, 0.02)
    diag._write_state(robot, root, joints)
    negative = _pad_shift(sim, robot, stage, pieces, joints, root, -0.02)
    diag._write_state(robot, root, joints)
    restored = diag._read_joints(robot)
    direction = closing_direction(positive["centroid_delta_m"], negative["centroid_delta_m"])
    axis = np.asarray(direction["direction"], dtype=np.float64)
    fixed_cloud = np.vstack([item["points"] for item in fixed])
    moving_cloud = np.vstack([item["points"] for item in moving])
    width = float(np.max(can_points @ axis) - np.min(can_points @ axis))
    fixed_axis_gap = float(np.min(fixed_cloud @ axis) - np.max(can_points @ axis))
    moving_axis_gap = float(np.min(can_points @ axis) - np.max(moving_cloud @ axis))
    jaw_axis_gap = float(np.min(fixed_cloud @ axis) - np.max(moving_cloud @ axis))
    can_center = can_points.mean(axis=0)
    midpoint = 0.5 * (fixed_cloud.mean(axis=0) + moving_cloud.mean(axis=0))
    lateral = float(np.dot(can_center - midpoint, axis))
    inward_fixed = fixed_face.get("signed_separation_m")
    inward_moving = moving_face.get("signed_separation_m")
    fit = can_between_pads(
        inward_fixed if inward_fixed is not None else fixed_axis_gap,
        inward_moving if inward_moving is not None else moving_axis_gap,
        lateral,
        0.5 * width,
    )
    rate = direction["displacement_per_radian_norm_m"]
    travel = None if inward_moving is None or rate < 1e-6 else inward_moving / rate
    return {
        "status": "measured",
        "reason": "pregrasp_surface_gaps",
        "fixed_pad": fixed_gap,
        "moving_pad": moving_gap,
        "fixed_inward_face": fixed_face,
        "moving_inward_face": moving_face,
        "jaw_gap_m": jaw["signed_separation_m"],
        "jaw_gap_along_closing_axis_m": jaw_axis_gap,
        "fixed_gap_along_closing_axis_m": fixed_axis_gap,
        "moving_gap_along_closing_axis_m": moving_axis_gap,
        "can_projected_width_m": width,
        "closing": direction,
        "positive_step": positive,
        "negative_step": negative,
        "restored_joint_error_rad": [restored[index] - joints[index] for index in range(6)],
        "fit": fit,
        "remaining_travel_rad": travel,
        "clouds": {
            "can": _downsample(can_points).tolist(),
            "fixed": _downsample(np.vstack([item["points"] for item in fixed])).tolist(),
            "moving": _downsample(np.vstack([item["points"] for item in moving])).tolist(),
        },
    }


def _pad_cloud(stage, robot, paths: list[str]) -> list[dict]:
    rows = []
    for path in paths:
        points = _link_points(stage, path)
        world = _body_cloud(robot, path.split("/")[3], points)
        rows.append({"path": path, "points": world})
    return rows


def _link_points(stage, path: str) -> np.ndarray:
    from pxr import UsdGeom

    points = UsdGeom.Mesh(stage.GetPrimAtPath(path)).GetPointsAttr().Get()
    return np.array([[float(point[0]), float(point[1]), float(point[2])] for point in points], dtype=np.float64)


def _body_cloud(robot, link: str, points: np.ndarray) -> np.ndarray:
    index = list(robot.body_names).index(link)
    position = robot.data.body_pos_w[0, index].detach().cpu().numpy()
    quaternion = [float(value) for value in robot.data.body_quat_w[0, index].detach().cpu().tolist()]
    rotation = quat_wxyz_to_matrix(quaternion)[:3, :3]
    return points @ rotation.T + position


def _can_world(can, local_points: np.ndarray) -> np.ndarray:
    position = can.data.root_pos_w[0].detach().cpu().numpy()
    quaternion = [float(value) for value in can.data.root_quat_w[0].detach().cpu().tolist()]
    rotation = quat_wxyz_to_matrix(quaternion)[:3, :3]
    return np.asarray(local_points) @ rotation.T + position


def _closest_between(left: list[dict], right: list[dict]) -> dict:
    from sensor_sim.scene_gen.grasp_alignment import signed_convex_separation

    best = None
    for first in left:
        for second in right:
            measured = signed_convex_separation(first["points"], second["points"])
            measured["first"] = first["path"]
            measured["second"] = second["path"]
            if best is None or measured["signed_separation_m"] < best["signed_separation_m"]:
                best = measured
    return best


def _facing_piece(pieces: list[dict], other: np.ndarray, vertical: np.ndarray) -> dict:
    from sensor_sim.scene_gen.grasp_alignment import signed_convex_separation

    best = None
    for piece in pieces:
        measured = signed_convex_separation(piece["points"], other)
        measured["path"] = piece["path"]
        if abs(float(np.dot(measured["normal"], vertical))) > 0.5:
            continue
        if best is None or measured["signed_separation_m"] < best["signed_separation_m"]:
            best = measured
    return best or {"signed_separation_m": None, "reason": "no_inward_face"}


def _closest_piece(pieces: list[dict], other: np.ndarray) -> dict:
    from sensor_sim.scene_gen.grasp_alignment import signed_convex_separation

    best = None
    for piece in pieces:
        measured = signed_convex_separation(piece["points"], other)
        measured["path"] = piece["path"]
        if best is None or measured["signed_separation_m"] < best["signed_separation_m"]:
            best = measured
    return best


def _pad_shift(sim, robot, stage, pieces, joints, root, delta: float) -> dict:
    before = _pad_cloud(stage, robot, [path for path in pieces if "pad_piece_moving" in path][:4])
    before_centroid = np.mean(np.vstack([item["points"] for item in before]), axis=0)
    commanded = joints[:]
    commanded[5] = joints[5] + delta
    for _ in range(30):
        diag._command(robot, commanded)
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
    after = _pad_cloud(stage, robot, [path for path in pieces if "pad_piece_moving" in path][:4])
    after_centroid = np.mean(np.vstack([item["points"] for item in after]), axis=0)
    return {
        "delta_rad": delta,
        "measured_joint_rad": diag._read_joints(robot)[5],
        "centroid_delta_m": (after_centroid - before_centroid).tolist(),
    }


def _downsample(points: np.ndarray, limit: int = 400) -> np.ndarray:
    cloud = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(cloud) <= limit:
        return cloud
    choice = np.linspace(0, len(cloud) - 1, limit).astype(int)
    return cloud[choice]


if __name__ == "__main__":
    raise SystemExit(main())
