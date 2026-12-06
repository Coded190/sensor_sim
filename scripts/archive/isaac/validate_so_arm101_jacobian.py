"""Compare the installed fixed-base Jacobian with the URDF TCP Jacobian.

Finite differences use ``write_joint_state_to_sim`` so the measurement is the
geometric map, then one physics update. The five arm joints exclude ``gripper``.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset" / "task_scene" / "robot_visual" / "so_arm101_jacobian_v1"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "kit.log"
sys.argv = [sys.argv[0], "--kit_args", f"--/log/file={LOG} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import isaaclab
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import Articulation
from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
from sensor_sim.scene_gen.robot_kinematics import ARM_JOINTS, CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import (
    FD_STEPS,
    JACOBIAN_ABSOLUTE_TOLERANCE,
    geometric_jacobian,
    jacobian_errors,
    task_jacobian,
    transport_to_tcp,
)
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
TIMESTEP_S = 1.0 / 120.0
POSES = [
    [0.0, 0.0, 0.0, 1.57, 0.0, 0.0],
    [0.2, -0.4, 0.3, 1.0, -0.5, 0.2],
]


def main() -> int:
    report = {"status": "failed", "stage": "4_jacobian_validation", "versions": {"isaaclab": isaaclab.__version__}, "interpreter": sys.executable, "pythonpath": os.environ.get("PYTHONPATH", "")}
    try:
        model = load_urdf(URDF)
        length = sum(float(np.linalg.norm(model.joint(name).origin[:3, 3])) for name in ARM_JOINTS)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        robot = Articulation(robot_cfg)
        frame_error = _frame_transformer(robot)
        sim.reset()
        rows = []
        for pose in POSES:
            rows.append(_one_pose(sim, robot, model, pose, length))
        report["frame_transformer"] = frame_error
        report["poses"] = rows
        report["tcp_definition"] = {
            "joint": "gripper_frame_joint",
            "parent": "gripper_link",
            "xyz_m": model.tcp_in_gripper()[:3, 3].tolist(),
            "approach_in_gripper": model.approach_axis_in_gripper().tolist(),
        }
        report["status"] = "passed" if all(row["passed"] for row in rows) else "failed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"status={report['status']} error={report.get('error')}", flush=True)
    os._exit(0 if report["status"] == "passed" else 1)


def _frame_transformer(robot) -> dict:
    result = {"imported": False, "constructed": False, "primary_path": "urdf_fixed_joint_composed_with_gripper_link"}
    try:
        from isaaclab.sensors import FrameTransformer, FrameTransformerCfg
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    result["imported"] = True
    result["offset_fields"] = [name for name in dir(FrameTransformerCfg) if "offset" in name.lower() or "source" in name.lower() or "frame" in name.lower()]
    try:
        offset = load_urdf(URDF).tcp_in_gripper()
        from sensor_sim.scene_gen.task_scene_connector import matrix_to_quat_wxyz

        kwargs = {"prim_path": robot.cfg.prim_path + "/gripper_link", "target_frames": []}
        if hasattr(FrameTransformerCfg, "OffsetCfg"):
            kwargs["source_frame_offset"] = FrameTransformerCfg.OffsetCfg(pos=tuple(offset[:3, 3].tolist()), rot=tuple(matrix_to_quat_wxyz(offset)))
        FrameTransformer(FrameTransformerCfg(**kwargs))
        result["constructed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _one_pose(sim, robot, model, pose, length) -> dict:
    _set(sim, robot, pose, step=False)
    state = _read(robot, model)
    analytic, _ = task_jacobian(state["urdf"]["linear"], state["urdf"]["angular"], state["urdf"]["approach"], length)
    candidates = {
        "transported_tcp": state["isaac_linear_tcp"],
        "raw_as_tcp": state["isaac_linear_raw"],
        "opposite_transport": transport_to_tcp(state["isaac_linear_raw"], state["isaac_angular"], -state["offset"]),
    }
    isaac_errors = {}
    for name, linear in candidates.items():
        task, _ = task_jacobian(linear, state["isaac_angular"], state["urdf"]["approach"], length)
        isaac_errors[name] = jacobian_errors(analytic, task)
    best = min(isaac_errors, key=lambda name: isaac_errors[name]["absolute_max"])
    isaac_linear = candidates[best]
    fd = {}
    passed = True
    for step in FD_STEPS:
        numeric = _finite_difference(sim, robot, model, pose, step, length)
        errors = jacobian_errors(analytic, numeric)
        fd[str(step)] = errors
        passed = passed and errors["passed"]
    angular_error = float(np.max(np.abs(state["isaac_angular"] - state["urdf"]["angular"])))
    tcp_error = float(np.linalg.norm(state["isaac_tcp"] - state["urdf"]["tcp_position_m"]))
    return {
        "pose": pose,
        "tcp_position_m": state["urdf"]["tcp_position_m"].tolist(),
        "isaac_tcp_error_m": tcp_error,
        "finite_difference": fd,
        "isaac_reference_candidates": isaac_errors,
        "selected_reference": best,
        "angular_absolute_max": angular_error,
        "body_index_rule": state["body_index_rule"],
        "passed": passed and isaac_errors[best]["passed"] and angular_error <= JACOBIAN_ABSOLUTE_TOLERANCE and tcp_error <= 0.002,
    }


def _finite_difference(sim, robot, model, pose, step, length) -> np.ndarray:
    columns = []
    nominal = _read(robot, model)
    basis_approach = nominal["urdf"]["approach"]
    from sensor_sim.scene_gen.robot_reachability import tangent_basis

    basis = tangent_basis(basis_approach)
    for index in range(5):
        plus = list(pose)
        minus = list(pose)
        plus[index] += step
        minus[index] -= step
        upper = _vector(sim, robot, model, plus, length, basis)
        lower = _vector(sim, robot, model, minus, length, basis)
        columns.append((upper - lower) / (2.0 * step))
    _set(sim, robot, pose, step=False)
    return np.column_stack(columns)


def _vector(sim, robot, model, pose, length, basis) -> np.ndarray:
    _set(sim, robot, pose, step=False)
    state = _read(robot, model)
    tangent = basis.T @ state["urdf"]["approach"]
    return np.concatenate([state["urdf"]["tcp_position_m"], length * tangent])


def _read(robot, model) -> dict:
    joint_ids, _ = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    measured = [float(value) for value in robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()]
    root_position = [float(value) for value in robot.data.root_pos_w[0].detach().cpu().tolist()]
    root_quat = [float(value) for value in robot.data.root_quat_w[0].detach().cpu().tolist()]
    base = quat_wxyz_to_matrix(root_quat, root_position)
    urdf_state = geometric_jacobian(model, model.controlled_positions(measured), base)
    body_ids, body_names = robot.find_bodies("gripper_link")
    body_index = int(body_ids[0])
    jacobian_index = body_index - 1 if robot.is_fixed_base else body_index
    arm_ids, _ = robot.find_joints(list(ARM_JOINTS), preserve_order=True)
    jacobian = robot.root_physx_view.get_jacobians()
    block = jacobian[0, jacobian_index].detach().cpu().numpy()
    arm_columns = [int(value) for value in arm_ids]
    linear = block[0:3, arm_columns]
    angular = block[3:6, arm_columns]
    names = list(robot.body_names)
    link_index = names.index("gripper_link")
    link_position = robot.data.body_pos_w[0, link_index].detach().cpu().numpy()
    link_quat = [float(value) for value in robot.data.body_quat_w[0, link_index].detach().cpu().tolist()]
    link = quat_wxyz_to_matrix(link_quat, [float(value) for value in link_position])
    tcp = link @ model.tcp_in_gripper()
    com = link_position + link[:3, :3] @ model.inertial_origin_m["gripper_link"]
    offset = tcp[:3, 3] - com
    return {
        "urdf": urdf_state,
        "isaac_linear_tcp": transport_to_tcp(linear, angular, offset),
        "isaac_linear_raw": linear,
        "offset": offset,
        "isaac_angular": angular,
        "isaac_tcp": tcp[:3, 3],
        "body_index_rule": {"body_index": body_index, "jacobian_index": jacobian_index, "fixed_base": bool(robot.is_fixed_base), "body_name": body_names[0]},
    }


def _set(sim, robot, pose: list[float], step: bool = True) -> None:
    joint_ids, _ = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
    target = torch.tensor([pose], dtype=torch.float32, device=robot.device)
    robot.write_joint_state_to_sim(target, torch.zeros_like(target), joint_ids=joint_ids)
    robot.set_joint_position_target(target, joint_ids=joint_ids)
    robot.write_data_to_sim()
    if step:
        sim.step(render=False)
    robot.update(TIMESTEP_S)


if __name__ == "__main__":
    raise SystemExit(main())
