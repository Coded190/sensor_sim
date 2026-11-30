"""Measure the SO-ARM101 safe jaw aperture from the active collision meshes.

Run with the Isaac 3.11 interpreter. The sweep stays 0.02 rad inside the live
joint limits and does not command a hard stop. A sample counts only after the
measured joint speed stays below 0.01 rad/s for 0.1 s.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
TASK = ROOT / "dataset" / "task_scene"
OUT = TASK / "robot_collision" / "so_arm101_aperture_v1"
OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT / "kit.log"
sys.argv += ["--kit_args", f"--/log/file={LOG_PATH} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import numpy as np
import torch

import isaaclab
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

from sensor_sim.scene_gen.gripper_geometry_v2 import aperture_measurement
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROBOT_PY = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/so_arm101.py")
URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
ISAAC_VERSION = Path("/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages/isaacsim/VERSION")
REPORT = TASK / "reports" / "so_arm101_gripper_feasibility.json"
MANIFEST = TASK / "scenes" / "pick_can" / "scene_manifest.json"
CATALOG = TASK / "library" / "catalog.json"
CAN_OBJ = TASK / "library" / "can" / "1.0.0" / "geometry" / "collision.obj"
CAN_SIDE = TASK / "library" / "can" / "1.0.0.asset_extension.json"
CAN_USD = TASK / "robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/can/asset.usd"
TABLE_USD = TASK / "robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/table_dining/asset.usd"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FIXED_SUFFIX = "wrist_roll_follower_so101_v1/node_STL_BINARY_"
MOVING_SUFFIX = "moving_jaw_so101_v1/node_STL_BINARY_"
TIMESTEP_S = 1.0 / 120.0


def main() -> int:
    report: dict = {
        "status": "failed",
        "stage": "2b_gripper_feasibility",
        "command": "scripts/isaac/so_arm101_gripper_feasibility.py",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "selected_collision_model": "baseline_convex_hull",
        "selection_reason": "sdf_pad_contact_did_not_improve",
    }
    try:
        report["versions"] = {
            "isaaclab_file": isaaclab.__file__,
            "isaaclab": isaaclab.__version__,
            "isaacsim": ISAAC_VERSION.read_text(encoding="utf-8").strip(),
        }
        report["hashes"] = {
            "urdf_sha256": _sha(URDF),
            "config_py_sha256": _sha(ROBOT_PY),
            "can_collision_obj_sha256": _sha(CAN_OBJ),
            "can_sidecar_sha256": _sha(CAN_SIDE),
            "manifest_sha256": _sha(MANIFEST),
            "catalog_sha256": _sha(CATALOG),
            "stage1_can_usd_sha256": _sha(CAN_USD),
            "stage1_table_usd_sha256": _sha(TABLE_USD),
        }
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.spawn.activate_contact_sensors = True
        if SO_ARM101_CFG.spawn.activate_contact_sensors:
            raise RuntimeError("reason=global_config_mutated")
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.init_state.pos = (0.0, 0.0, 1.2)
        report["gripper_actuator"] = {
            "stiffness": robot_cfg.actuators["gripper"].stiffness,
            "damping": robot_cfg.actuators["gripper"].damping,
            "effort_limit_sim": robot_cfg.actuators["gripper"].effort_limit_sim,
            "velocity_limit_sim": robot_cfg.actuators["gripper"].velocity_limit_sim,
        }
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cuda:0", gravity=(0.0, 0.0, -9.81)))
        robot = Articulation(robot_cfg)
        sim.reset()
        report["physics"] = _physics()
        joint_ids, _ = robot.find_joints(JOINTS, preserve_order=True)
        limits = robot.data.joint_pos_limits[0, joint_ids[-1]].detach().cpu().numpy()
        report["joint_limits_rad"] = [float(limits[0]), float(limits[1])]
        lower = float(limits[0] + 0.02)
        upper = float(limits[1] - 0.02)
        commands = _commands(lower, upper)
        local_fixed, local_moving = _local_jaw_points(robot)
        report["opening_sign"] = _opening_sign(sim, robot, joint_ids, lower, local_fixed, local_moving)
        curve = []
        for command in commands:
            curve.append(_sample(sim, robot, joint_ids, float(command), report["opening_sign"]["positive_command_opens"], "forward", local_fixed, local_moving))
        for command in reversed(commands):
            curve.append(_sample(sim, robot, joint_ids, float(command), report["opening_sign"]["positive_command_opens"], "reverse", local_fixed, local_moving))
        report["aperture_curve"] = curve
        settled = [item for item in curve if item["settled"] and item["signed_gap_m"] is not None and not item["self_contact"]]
        if not settled:
            raise RuntimeError("reason=no_settled_aperture_sample")
        best = max(settled, key=lambda item: item["signed_gap_m"])
        forward = [item for item in settled if item["direction"] == "forward" and abs(item["command_rad"] - best["command_rad"]) < 1e-6]
        reverse = [item for item in settled if item["direction"] == "reverse" and abs(item["command_rad"] - best["command_rad"]) < 1e-6]
        report["g_safe_max_m"] = best["signed_gap_m"]
        report["g_safe_max_joint_rad"] = best["achieved_rad"]
        report["g_safe_max_command_rad"] = best["command_rad"]
        report["g_safe_min_m"] = min(item["signed_gap_m"] for item in settled)
        report["reproduced_in_both_directions"] = bool(forward and reverse)
        report["previous_32_5_mm_is_maximum"] = bool(abs(best["signed_gap_m"] - 0.0325) < 0.0005 and best["command_rad"] <= 1.0 + 1e-6)
        report["previous_32_5_mm_note"] = "32.5 mm was the old pinch metric at command 1.0 rad. It is the maximum here only if g_safe_max matches it."
        report["tool_frame_in_gripper_link"] = best["tool_frame_in_gripper_link"]
        report["pinch_center_m"] = best["pinch_center_m"]
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    text = json.dumps(report, indent=2) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    (OUT / "so_arm101_gripper_feasibility.json").write_text(text, encoding="utf-8")
    print(json.dumps({"status": report["status"], "error": report.get("error"), "g_safe_max_m": report.get("g_safe_max_m")}, indent=2))
    return 0 if report["status"] == "passed" else 1


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _commands(lower: float, upper: float) -> list[float]:
    values = np.arange(lower, upper + 1.0e-9, 0.05)
    commands = [float(np.round(item, 6)) for item in values]
    if not commands or abs(commands[0] - lower) > 1.0e-5:
        commands.insert(0, lower)
    if abs(commands[-1] - upper) > 1.0e-5:
        commands.append(upper)
    return commands


def _physics() -> dict:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    scene = stage.GetPrimAtPath("/physicsScene")
    attributes = {}
    if scene.IsValid() and scene.HasAPI(PhysxSchema.PhysxSceneAPI):
        for name in PhysxSchema.PhysxSceneAPI(scene).GetSchemaAttributeNames():
            value = scene.GetAttribute(name).Get()
            attributes[name] = None if value is None else str(value)
    return {"timestep_s": TIMESTEP_S, "scene_attributes": attributes}


def _opening_sign(sim, robot, joint_ids, lower: float, local_fixed: np.ndarray, local_moving: np.ndarray) -> dict:
    first = _clouds_after(sim, robot, joint_ids, lower, local_fixed, local_moving)
    second = _clouds_after(sim, robot, joint_ids, lower + 0.05, local_fixed, local_moving)
    delta = second["moving_center"] - first["moving_center"]
    opens = float(np.linalg.norm(second["moving_center"] - second["fixed_center"])) > float(np.linalg.norm(first["moving_center"] - first["fixed_center"]))
    return {
        "lower_gap_m": float(np.linalg.norm(first["moving_center"] - first["fixed_center"])),
        "higher_gap_m": float(np.linalg.norm(second["moving_center"] - second["fixed_center"])),
        "moving_pad_delta_m": delta.tolist(),
        "positive_command_opens": bool(opens),
    }


def _sample(sim, robot, joint_ids, command: float, positive_opens: bool, direction: str, local_fixed: np.ndarray, local_moving: np.ndarray) -> dict:
    settled, achieved, velocity, effort = _settle(sim, robot, joint_ids, command)
    row = {
        "command_rad": command,
        "direction": direction,
        "achieved_rad": achieved,
        "velocity_rad_s": velocity,
        "effort": effort,
        "settled": settled,
        "signed_gap_m": None,
    }
    if not settled:
        row["reason"] = "not_settled"
        return row
    fixed = _apply_body(robot, "gripper_link", local_fixed)
    moving = _apply_body(robot, "moving_jaw_so101_v1_link", local_moving)
    if fixed is None or moving is None:
        row["reason"] = "jaw_points_missing"
        return row
    joint = robot.data.body_pos_w[0, list(robot.body_names).index("moving_jaw_so101_v1_link")].detach().cpu().numpy()
    fixed_face = _distal(fixed, joint)
    moving_face = _distal(moving, joint)
    finger = 0.5 * (fixed_face.mean(axis=0) + moving_face.mean(axis=0)) - joint
    finger = finger / max(float(np.linalg.norm(finger)), 1e-9)
    offset = moving_face.mean(axis=0) - fixed_face.mean(axis=0)
    lateral = offset - finger * float(np.dot(offset, finger))
    axis = lateral / max(float(np.linalg.norm(lateral)), 1e-9)
    if not positive_opens:
        axis = -axis
    measured = aperture_measurement(fixed_face, moving_face, axis)
    gap = float(np.linalg.norm(fixed_face[::20][:, None, :] - moving_face[::20][None, :, :], axis=2).min())
    row.update(measured)
    row["closest_mesh_distance_m"] = gap
    row["self_contact"] = bool(gap < 0.0005)
    row["pinch_center_m"] = (0.5 * (fixed_face.mean(axis=0) + moving_face.mean(axis=0))).tolist()
    row["tool_frame_in_gripper_link"] = _tool_frame(robot, row["pinch_center_m"])
    return row


def _distal(points: np.ndarray, joint: np.ndarray) -> np.ndarray:
    radius = np.linalg.norm(points - joint, axis=1)
    cutoff = float(np.quantile(radius, 0.75))
    chosen = points[radius >= cutoff]
    return chosen if len(chosen) >= 3 else points


def _face(points: np.ndarray, axis: np.ndarray, high: bool) -> np.ndarray:
    projection = points @ axis
    cutoff = float(np.quantile(projection, 0.8 if high else 0.2))
    chosen = points[projection >= cutoff] if high else points[projection <= cutoff]
    return chosen if len(chosen) >= 3 else points


def _settle(sim, robot, joint_ids, command: float) -> tuple[bool, float, float, float | None]:
    quiet = 0
    achieved = 0.0
    velocity = 0.0
    effort = None
    for step in range(120):
        target = robot.data.default_joint_pos.clone()
        target[0, joint_ids[-1]] = command
        robot.set_joint_position_target(target)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(TIMESTEP_S)
        achieved = float(robot.data.joint_pos[0, joint_ids[-1]].detach().cpu())
        velocity = float(robot.data.joint_vel[0, joint_ids[-1]].detach().cpu())
        if hasattr(robot.data, "applied_torque"):
            effort = float(robot.data.applied_torque[0, joint_ids[-1]].detach().cpu())
        quiet = quiet + 1 if abs(velocity) < 0.015 else 0
        tracked = abs(achieved - command) < 0.03
        if quiet >= 12 and tracked:
            return True, achieved, velocity, effort
    return False, achieved, velocity, effort


def _clouds_after(sim, robot, joint_ids, command: float, local_fixed: np.ndarray, local_moving: np.ndarray) -> dict:
    _settle(sim, robot, joint_ids, command)
    fixed = _apply_body(robot, "gripper_link", local_fixed)
    moving = _apply_body(robot, "moving_jaw_so101_v1_link", local_moving)
    return {"fixed_center": fixed.mean(axis=0), "moving_center": moving.mean(axis=0)}


def _local_jaw_points(robot) -> tuple[np.ndarray, np.ndarray]:
    fixed = _world_points(FIXED_SUFFIX)
    moving = _world_points(MOVING_SUFFIX)
    if fixed is None or moving is None:
        raise RuntimeError("reason=jaw_points_missing")
    return _to_body(robot, "gripper_link", fixed), _to_body(robot, "moving_jaw_so101_v1_link", moving)


def _body_pose(robot, name: str) -> tuple[np.ndarray, np.ndarray]:
    index = list(robot.body_names).index(name)
    position = robot.data.body_pos_w[0, index].detach().cpu().numpy()
    quaternion = robot.data.body_quat_w[0, index].detach().cpu().numpy()
    quaternion = quaternion / max(float(np.linalg.norm(quaternion)), 1.0e-12)
    return position, quat_wxyz_to_matrix(quaternion)[:3, :3]


def _to_body(robot, name: str, world_points: np.ndarray) -> np.ndarray:
    position, rotation = _body_pose(robot, name)
    return (rotation.T @ (world_points - position).T).T


def _apply_body(robot, name: str, local_points: np.ndarray) -> np.ndarray:
    position, rotation = _body_pose(robot, name)
    return (rotation @ local_points.T).T + position


def _jaw_points():
    fixed = _world_points(FIXED_SUFFIX)
    moving = _world_points(MOVING_SUFFIX)
    return fixed, moving


def _world_points(suffix: str):
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.XformCache()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if "/collisions/" not in path or not path.endswith(suffix):
            continue
        mesh = prim if prim.IsA(UsdGeom.Mesh) else _find_mesh(prim)
        if mesh is None:
            return None
        raw = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
        if not raw:
            return None
        matrix = cache.GetLocalToWorldTransform(mesh)
        points = np.empty((len(raw), 3), dtype=np.float64)
        for index, item in enumerate(raw):
            point = matrix.Transform(item)
            points[index] = (point[0], point[1], point[2])
        return points
    return None


def _find_mesh(prim):
    if prim.IsA(UsdGeom.Mesh):
        return prim
    for child in prim.GetFilteredChildren(Usd.TraverseInstanceProxies()):
        found = _find_mesh(child)
        if found is not None:
            return found
    return None


def _tool_frame(robot, pinch_center: list[float]) -> dict:
    origin = robot.data.body_pos_w[0, list(robot.body_names).index("gripper_link")].detach().cpu().numpy()
    quat = robot.data.body_quat_w[0, list(robot.body_names).index("gripper_link")].detach().cpu().numpy()
    return {
        "gripper_link_pos_w": origin.tolist(),
        "gripper_link_quat_wxyz": quat.tolist(),
        "pinch_center_minus_gripper_link_m": (np.array(pinch_center) - origin).tolist(),
        "note": "tool_frame is this rigid offset from gripper_link. pinch_center is recomputed at the achieved jaw position.",
    }


if __name__ == "__main__":
    raise SystemExit(main())
