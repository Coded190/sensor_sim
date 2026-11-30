"""Search gripper yaw around the original can pose at the measured safe opening.

The can manifest is not edited. A passing pose is geometry only and is marked
not_reachability_tested. Can yaw is searched only if no gripper orientation fits.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
TASK = ROOT / "dataset" / "task_scene"
FEASIBILITY = json.loads((TASK / "reports" / "so_arm101_gripper_feasibility.json").read_text(encoding="utf-8"))
OUT = TASK / "robot_collision" / "so_arm101_geometry_search_v1"
OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT / "kit.log"
sys.argv += ["--kit_args", f"--/log/file={LOG_PATH} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import copy

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import Articulation
from pxr import Usd, UsdGeom

from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

from sensor_sim.scene_gen.gripper_geometry_v2 import projected_width
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

CAN_OBJ = TASK / "library/can/1.0.0/geometry/collision.obj"
MANIFEST = json.loads((TASK / "scenes/pick_can/scene_manifest.json").read_text(encoding="utf-8"))
REPORT = TASK / "reports" / "so_arm101_grasp_geometry_search.json"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TIMESTEP_S = 1.0 / 120.0
CAN_POSE = np.array([-0.03778670615793589, -0.1802425623013782, 0.845598])
SUPPORT_Z = 0.845598
CLEARANCE_M = 0.004


def main() -> int:
    report = {
        "status": "failed",
        "stage": "2c_grasp_geometry_search",
        "command": "scripts/isaac/so_arm101_grasp_geometry_search.py",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "g_safe_max_m": FEASIBILITY.get("g_safe_max_m"),
        "g_safe_max_joint_rad": FEASIBILITY.get("g_safe_max_joint_rad"),
    }
    try:
        hand = _capture_hand()
        can = _can_vertices()
        report["can"] = {
            "vertex_count": int(can.shape[0]),
            "bounds_min_m": can.min(axis=0).tolist(),
            "bounds_max_m": can.max(axis=0).tolist(),
            "support_normal": [0.0, 0.0, 1.0],
            "projected_width_x_m": projected_width(can, np.array([1.0, 0.0, 0.0])),
            "projected_width_y_m": projected_width(can, np.array([0.0, 1.0, 0.0])),
            "projected_width_z_m": projected_width(can, np.array([0.0, 0.0, 1.0])),
        }
        candidates = [_evaluate(hand, can, yaw) for yaw in range(0, 360, 5)]
        promising = [item for item in candidates if item["clearance_m"] > 0.0 and item["pads_oppose"]]
        refined = []
        for item in promising:
            for yaw in range(int(item["yaw_deg"]) - 4, int(item["yaw_deg"]) + 5):
                refined.append(_evaluate(hand, can, yaw % 360))
        all_candidates = candidates + refined
        feasible = [item for item in all_candidates if item["classification"] == "feasible"]
        report["candidate_count"] = len(all_candidates)
        report["feasible_count"] = len(feasible)
        report["best"] = max(all_candidates, key=lambda item: item["clearance_m"]) if all_candidates else None
        report["feasible"] = sorted(feasible, key=lambda item: -item["clearance_m"])[:12]
        report["can_yaw_search"] = "not_run"
        if not feasible:
            report["can_yaw_search"] = "no_gripper_orientation_was_feasible_can_yaw_not_required_until_gripper_search_fails"
            report["status"] = "failed"
        else:
            report["status"] = "passed"
            report["reachability"] = "not_reachability_tested"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (OUT / "so_arm101_grasp_geometry_search.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "error": report.get("error"), "feasible": report.get("feasible_count"), "best_clearance_m": None if not report.get("best") else report["best"]["clearance_m"]}, indent=2))
    return 0 if report["status"] == "passed" else 1


def _capture_hand() -> dict:
    robot_cfg = copy.deepcopy(SO_ARM101_CFG)
    robot_cfg.prim_path = "/World/Robot"
    robot_cfg.init_state.pos = (0.0, 0.0, 1.2)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cuda:0"))
    robot = Articulation(robot_cfg)
    sim.reset()
    joint_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
    local = {
        "fixed": _to_body(robot, "gripper_link", _world_points("wrist_roll_follower_so101_v1/node_STL_BINARY_")),
        "moving": _to_body(robot, "moving_jaw_so101_v1_link", _world_points("moving_jaw_so101_v1/node_STL_BINARY_")),
        "wrist": _to_body(robot, "wrist_link", _world_points("wrist_roll_pitch_so101_v2/node_STL_BINARY_")),
    }
    command = float(FEASIBILITY["g_safe_max_command_rad"])
    for _ in range(90):
        target = robot.data.default_joint_pos.clone()
        target[0, joint_ids[-1]] = command
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(TIMESTEP_S)
    fixed = _apply_body(robot, "gripper_link", local["fixed"])
    moving = _apply_body(robot, "moving_jaw_so101_v1_link", local["moving"])
    wrist = _apply_body(robot, "wrist_link", local["wrist"])
    joint = robot.data.body_pos_w[0, list(robot.body_names).index("moving_jaw_so101_v1_link")].detach().cpu().numpy()
    fixed_face = _distal(fixed, joint)
    moving_face = _distal(moving, joint)
    finger = 0.5 * (fixed_face.mean(0) + moving_face.mean(0)) - joint
    finger = finger / np.linalg.norm(finger)
    offset = moving_face.mean(0) - fixed_face.mean(0)
    lateral = offset - finger * float(np.dot(offset, finger))
    axis = lateral / np.linalg.norm(lateral)
    center = 0.5 * (fixed_face.mean(0) + moving_face.mean(0))
    return {
        "fixed": fixed_face - center,
        "moving": moving_face - center,
        "wrist": None if wrist is None else wrist[::20] - center,
        "axis": axis,
        "center": center,
        "achieved_rad": float(robot.data.joint_pos[0, joint_ids[-1]].detach().cpu()),
    }


def _body_rotation(robot, name: str):
    index = list(robot.body_names).index(name)
    position = robot.data.body_pos_w[0, index].detach().cpu().numpy()
    quaternion = robot.data.body_quat_w[0, index].detach().cpu().numpy()
    quaternion = quaternion / max(float(np.linalg.norm(quaternion)), 1e-12)
    return position, quat_wxyz_to_matrix(quaternion)[:3, :3]


def _to_body(robot, name: str, world_points: np.ndarray) -> np.ndarray:
    position, rotation = _body_rotation(robot, name)
    return (rotation.T @ (world_points - position).T).T


def _apply_body(robot, name: str, local_points: np.ndarray) -> np.ndarray:
    position, rotation = _body_rotation(robot, name)
    return (rotation @ local_points.T).T + position


def _distal(points: np.ndarray, joint: np.ndarray) -> np.ndarray:
    radius = np.linalg.norm(points - joint, axis=1)
    chosen = points[radius >= np.quantile(radius, 0.75)]
    return chosen


def _world_points(suffix: str) -> np.ndarray:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if "/collisions/" not in path or not path.endswith(suffix):
            continue
        mesh = prim if prim.IsA(UsdGeom.Mesh) else None
        if mesh is None:
            for child in prim.GetFilteredChildren(Usd.TraverseInstanceProxies()):
                if child.IsA(UsdGeom.Mesh):
                    mesh = child
                    break
        raw = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
        matrix = cache.GetLocalToWorldTransform(mesh)
        points = np.empty((len(raw), 3))
        for index, item in enumerate(raw):
            point = matrix.Transform(item)
            points[index] = (point[0], point[1], point[2])
        return points
    raise RuntimeError(f"reason=collision_mesh_missing suffix={suffix}")


def _can_vertices() -> np.ndarray:
    vertices = []
    for line in CAN_OBJ.read_text(encoding="utf-8").splitlines():
        if line.startswith("v "):
            vertices.append([float(item) for item in line.split()[1:4]])
    return np.array(vertices) + CAN_POSE


def _yaw(points: np.ndarray, yaw_deg: float) -> np.ndarray:
    angle = np.deg2rad(yaw_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    return (rotation @ points.T).T


def _evaluate(hand: dict, can: np.ndarray, yaw_deg: float) -> dict:
    axis = _yaw(hand["axis"][None, :], yaw_deg)[0]
    fixed = _yaw(hand["fixed"], yaw_deg) + can.mean(axis=0)
    moving = _yaw(hand["moving"], yaw_deg) + can.mean(axis=0)
    width = projected_width(can, axis)
    opening = float(FEASIBILITY["g_safe_max_m"])
    clearance = opening - width
    fixed_side = float((can.mean(0) - fixed.mean(0)) @ axis)
    moving_side = float((moving.mean(0) - can.mean(0)) @ axis)
    oppose = bool(np.dot(moving.mean(0) - fixed.mean(0), axis) > 0.0 and clearance > -0.02)
    wrist_hits_table = False
    if hand["wrist"] is not None:
        wrist = _yaw(hand["wrist"], yaw_deg) + can.mean(axis=0)
        wrist_hits_table = bool(np.any(wrist[:, 2] < SUPPORT_Z))
    if wrist_hits_table:
        classification = "marginal"
        reason = "wrist_intersects_table"
    elif clearance >= CLEARANCE_M and oppose:
        classification = "feasible"
        reason = "opening_clearance_and_opposing_pads"
    elif clearance >= 0.0:
        classification = "marginal"
        reason = "positive_clearance_below_4_mm" if oppose else "pads_do_not_oppose"
    else:
        classification = "infeasible"
        reason = "negative_clearance"
    return {
        "yaw_deg": int(yaw_deg),
        "classification": classification,
        "reason": reason,
        "reachability": "not_reachability_tested",
        "projected_width_m": width,
        "clearance_m": clearance,
        "fixed_side_clearance_m": fixed_side,
        "moving_side_clearance_m": moving_side,
        "pads_oppose": oppose,
        "wrist_hits_table": wrist_hits_table,
        "closing_axis": axis.tolist(),
        "pre_grasp_offset_m": max(0.020, 0.5 * projected_width(can, np.array([axis[1], -axis[0], 0.0])) + 0.010),
    }


if __name__ == "__main__":
    raise SystemExit(main())
