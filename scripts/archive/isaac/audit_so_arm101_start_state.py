"""Record the SO-ARM101 configuration that the current spawn actually uses.

The imported ``SO_ARM101_CFG`` is deep-copied and is not written back. Joint
values are resolved by name into the controlled order. The 60 settling steps
resend the position target. They do not call ``write_joint_state_to_sim``.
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
REPORT_DIR = ROOT / "dataset" / "task_scene" / "reports"
URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
CONFIG_SOURCE = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/so_arm101.py")
TIMESTEP_S = 1.0 / 120.0
SETTLE_STEPS = 60
SETTLE_TOLERANCE_RAD = 0.02
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
FRAME_NAMES = (
    "base_link",
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_link",
    "gripper_link",
    "moving_jaw_so101_v1_link",
)


def _report_path() -> Path:
    for version in range(1, 100):
        path = REPORT_DIR / f"so_arm101_start_state_audit_v{version}.json"
        if not path.exists():
            return path
    raise RuntimeError("reason=audit_version_exhausted")


REPORT = _report_path()
LOG = REPORT.with_suffix(".kit.log")
sys.argv = [sys.argv[0], "--device", "cpu", "--kit_args", f"--/log/file={LOG} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import isaaclab
import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
from isaaclab.assets import Articulation
from sensor_sim.scene_gen.pad_surface import REFERENCE_JOINTS
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, deterministic_configurations, load_urdf
from sensor_sim.scene_gen.task_scene_connector import matrix_to_quat_wxyz, quat_wxyz_to_matrix


def main() -> int:
    original_positions = dict(SO_ARM101_CFG.init_state.joint_pos)
    report = {
        "status": "failed",
        "stage": "start_pose_spawn_audit",
        "schema_version": "so_arm101_start_state_audit_v1",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "versions": {"isaaclab": isaaclab.__version__},
        "timestep_s": TIMESTEP_S,
        "settle_steps": SETTLE_STEPS,
        "settle_tolerance_rad": SETTLE_TOLERANCE_RAD,
        "joint_names": list(JOINTS),
        "units": {"angle": "rad", "length": "m", "quaternion": "wxyz"},
        "inputs": {
            "urdf": str(URDF),
            "urdf_sha256": hashlib.sha256(URDF.read_bytes()).hexdigest(),
            "robot_config_source": str(CONFIG_SOURCE),
            "robot_config_sha256": hashlib.sha256(CONFIG_SOURCE.read_bytes()).hexdigest(),
            "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "settling_command_policy": "position_targets_are_rewritten_each_step; write_joint_state_to_sim_is_initialization_only",
    }
    exit_code = 1
    try:
        if list(JOINTS) != list(CONTROLLED_JOINTS):
            raise RuntimeError("reason=joint_order")
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        if dict(SO_ARM101_CFG.init_state.joint_pos) != original_positions:
            raise RuntimeError("reason=global_config_mutated")
        model = load_urdf(URDF)
        report["configured_before_spawn"] = _configured(robot_cfg, model)
        report["historical_configurations"] = _historical(model, robot_cfg)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        robot_cfg.prim_path = "/World/Robot"
        robot = Articulation(robot_cfg)
        sim.reset()
        report["simulation_device"] = str(getattr(sim, "device", "unknown"))
        report["imported_joint_names"] = list(robot.joint_names)
        report["imported_body_names"] = list(robot.body_names)
        report["runtime_limits"] = _runtime_limits(robot)
        configured = report["configured_before_spawn"]["joint_position_rad"]
        _initialize(sim, robot, configured)
        report["measured_after_reset"] = _measure(robot, model)
        for _ in range(SETTLE_STEPS):
            _command_targets(robot, configured)
            sim.step(render=False)
            robot.update(TIMESTEP_S)
        report["measured_after_settle"] = _measure(robot, model)
        errors = [
            abs(measured - commanded)
            for measured, commanded in zip(report["measured_after_settle"]["joint_position_rad"], configured, strict=True)
        ]
        report["settle_error_rad"] = errors
        report["settle_failures"] = [
            {"joint": name, "error_rad": error}
            for name, error in zip(JOINTS, errors, strict=True)
            if error > SETTLE_TOLERANCE_RAD
        ]
        missing = _missing(report)
        report["missing_measurements"] = missing
        if missing:
            report["status"] = "failed"
            report["reason"] = "required_measurement_missing"
            exit_code = 1
        elif report["settle_failures"]:
            report["status"] = "failed"
            report["reason"] = "settled_joint_outside_tolerance"
            exit_code = 1
        else:
            report["status"] = "passed"
            report["reason"] = "settled_joints_match_configured_pose"
            exit_code = 0
        print(
            f"event=spawn_audit status={report['status']} reason={report['reason']} "
            f"max_settle_error_rad={max(errors):.6f}",
            flush=True,
        )
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = "exception"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(f"event=spawn_audit status=failed error={report['error']}", flush=True)
        exit_code = 1
    finally:
        _flush(report)
        try:
            simulation_app.close()
        except Exception as exc:
            print(f"event=spawn_audit shutdown_error={type(exc).__name__}: {exc}", flush=True)
    return exit_code


def _configured(robot_cfg, model) -> dict:
    init = robot_cfg.init_state
    positions = []
    for name in JOINTS:
        if name not in init.joint_pos:
            raise RuntimeError(f"reason=configured_joint_missing name={name}")
        positions.append(float(init.joint_pos[name]))
    velocities = [_resolve_velocity(init.joint_vel, name) for name in JOINTS]
    return {
        "root_position_m": [float(value) for value in init.pos],
        "root_quaternion_wxyz": [float(value) for value in init.rot],
        "root_linear_velocity_m_s": [float(value) for value in init.lin_vel],
        "root_angular_velocity_rad_s": [float(value) for value in init.ang_vel],
        "joint_position_rad": positions,
        "joint_velocity_rad_s": velocities,
        "joint_position_targets_rad": None,
        "joint_position_target_note": "InitialStateCfg has no separate target field. This audit commands the configured joint positions after reset.",
        "raw_joint_pos": {name: float(value) for name, value in init.joint_pos.items()},
        "raw_joint_vel": {name: float(value) for name, value in init.joint_vel.items()},
        "urdf_limits": _urdf_limits(model),
        "actuators": _actuators(robot_cfg),
        "fixed_base_and_collision": _spawn_settings(robot_cfg),
        "soft_joint_pos_limit_factor": float(robot_cfg.soft_joint_pos_limit_factor),
    }


def _resolve_velocity(patterns: dict, name: str) -> float:
    if name in patterns:
        return float(patterns[name])
    for pattern, value in patterns.items():
        if pattern == ".*":
            return float(value)
    raise RuntimeError(f"reason=configured_velocity_missing name={name}")


def _urdf_limits(model) -> dict:
    rows = {}
    for name in JOINTS:
        joint = model.joint(name)
        rows[name] = {
            "lower_rad": joint.lower,
            "upper_rad": joint.upper,
            "effort": joint.effort,
            "velocity_rad_s": joint.velocity,
        }
    return rows


def _actuators(robot_cfg) -> dict:
    rows = {}
    for name, actuator in robot_cfg.actuators.items():
        rows[name] = {
            "class": type(actuator).__name__,
            "joint_names_expr": list(actuator.joint_names_expr),
            "stiffness": _plain(actuator.stiffness),
            "damping": _plain(actuator.damping),
            "effort_limit": _plain(actuator.effort_limit),
            "effort_limit_sim": _plain(actuator.effort_limit_sim),
            "velocity_limit": _plain(actuator.velocity_limit),
            "velocity_limit_sim": _plain(actuator.velocity_limit_sim),
        }
    return rows


def _spawn_settings(robot_cfg) -> dict:
    spawn = robot_cfg.spawn
    return {
        "fix_base": bool(spawn.fix_base),
        "activate_contact_sensors": bool(spawn.activate_contact_sensors),
        "collision_from_visuals": bool(spawn.collision_from_visuals),
        "merge_fixed_joints": bool(spawn.merge_fixed_joints),
        "collider_type": str(getattr(spawn, "collider_type", None)),
        "replace_cylinders_with_capsules": bool(spawn.replace_cylinders_with_capsules),
        "enabled_self_collisions": bool(spawn.articulation_props.enabled_self_collisions),
        "solver_position_iteration_count": int(spawn.articulation_props.solver_position_iteration_count),
        "solver_velocity_iteration_count": int(spawn.articulation_props.solver_velocity_iteration_count),
        "disable_gravity": bool(spawn.rigid_props.disable_gravity),
        "max_depenetration_velocity": float(spawn.rigid_props.max_depenetration_velocity),
    }


def _historical(model, robot_cfg) -> list[dict]:
    init = robot_cfg.init_state
    configurations = deterministic_configurations(model)
    return [
        {
            "source": "src/sensor_sim/scene_gen/pad_surface.py",
            "function": "REFERENCE_JOINTS",
            "purpose": "pad_mesh_test",
            "is_home_pose": False,
            "joint_position_rad": [float(value) for value in REFERENCE_JOINTS],
        },
        {
            "source": "src/sensor_sim/scene_gen/robot_kinematics.py",
            "function": "deterministic_configurations",
            "purpose": "fk_test_configurations",
            "is_home_pose": False,
            "joint_positions_rad": configurations,
        },
        {
            "source": "scripts/isaac/record_so_arm101_state.py",
            "function": "main loop over deterministic_configurations",
            "purpose": "recording",
            "is_home_pose": False,
            "joint_position_rad": configurations[0],
            "note": "The recording loop consumes deterministic_configurations in order. The first vector is a test pose, not a qualified ready posture.",
        },
        {
            "source": "isaac_so_arm101/robots/trs_so101/so_arm101.py",
            "function": "SO_ARM101_CFG.init_state",
            "purpose": "spawning",
            "is_home_pose": False,
            "root_position_m": [float(value) for value in init.pos],
            "root_quaternion_wxyz": [float(value) for value in init.rot],
            "joint_position_rad": [float(init.joint_pos[name]) for name in JOINTS],
        },
    ]


def _initialize(sim, robot, positions: list[float]) -> None:
    root_pose = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=robot.device)
    root_velocity = torch.zeros((1, 6), dtype=torch.float32, device=robot.device)
    robot.write_root_pose_to_sim(root_pose)
    robot.write_root_velocity_to_sim(root_velocity)
    joint_ids, names = robot.find_joints(list(JOINTS), preserve_order=True)
    if list(names) != list(JOINTS):
        raise RuntimeError(f"reason=joint_resolution names={names}")
    state = torch.tensor([positions], dtype=torch.float32, device=robot.device)
    robot.write_joint_state_to_sim(state, torch.zeros_like(state), joint_ids=joint_ids)
    robot.reset()
    _command_targets(robot, positions)
    sim.step(render=False)
    robot.update(TIMESTEP_S)


def _command_targets(robot, positions: list[float]) -> None:
    joint_ids, _ = robot.find_joints(list(JOINTS), preserve_order=True)
    target = torch.tensor([positions], dtype=torch.float32, device=robot.device)
    robot.set_joint_position_target(target, joint_ids=joint_ids)
    robot.write_data_to_sim()


def _measure(robot, model) -> dict:
    joint_ids, names = robot.find_joints(list(JOINTS), preserve_order=True)
    if list(names) != list(JOINTS):
        raise RuntimeError(f"reason=measurement_joint_order names={names}")
    position = [float(value) for value in robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()]
    velocity = [float(value) for value in robot.data.joint_vel[0, joint_ids].detach().cpu().tolist()]
    target = [float(value) for value in robot.data.joint_pos_target[0, joint_ids].detach().cpu().tolist()]
    root_position = [float(value) for value in robot.data.root_pos_w[0].detach().cpu().tolist()]
    root_quaternion = _quat(robot.data.root_quat_w[0].detach().cpu().tolist())
    root_linear = [float(value) for value in robot.data.root_lin_vel_w[0].detach().cpu().tolist()]
    root_angular = [float(value) for value in robot.data.root_ang_vel_w[0].detach().cpu().tolist()]
    base = quat_wxyz_to_matrix(root_quaternion, root_position)
    transforms = model.link_transforms(model.controlled_positions(position), base)
    return {
        "root_position_m": root_position,
        "root_quaternion_wxyz": root_quaternion,
        "root_linear_velocity_m_s": root_linear,
        "root_angular_velocity_rad_s": root_angular,
        "joint_position_rad": position,
        "joint_velocity_rad_s": velocity,
        "joint_position_target_rad": target,
        "frames": {name: _frame(name, robot, transforms, model) for name in FRAME_NAMES},
        "tcp_pose": _tcp(robot, transforms, model),
    }


def _frame(name: str, robot, transforms, model) -> dict:
    bodies = list(robot.body_names)
    if name in bodies:
        index = bodies.index(name)
        position = [float(value) for value in robot.data.body_pos_w[0, index].detach().cpu().tolist()]
        quaternion = _quat(robot.data.body_quat_w[0, index].detach().cpu().tolist())
        return {"kind": "link", "source": "rigid_body", "position_m": position, "quaternion_wxyz": quaternion}
    if any(joint.name == name for joint in model.joints):
        joint = model.joint(name)
        frame = transforms[joint.parent] @ joint.origin
        child = None
        if joint.child in bodies:
            index = bodies.index(joint.child)
            child = {
                "link": joint.child,
                "source": "rigid_body",
                "position_m": [float(value) for value in robot.data.body_pos_w[0, index].detach().cpu().tolist()],
                "quaternion_wxyz": _quat(robot.data.body_quat_w[0, index].detach().cpu().tolist()),
            }
        return {
            "kind": "joint_origin",
            "source": "urdf_joint_origin_at_measured_joints",
            "position_m": frame[:3, 3].tolist(),
            "quaternion_wxyz": matrix_to_quat_wxyz(frame),
            "child_link": child,
        }
    raise RuntimeError(f"reason=frame_missing name={name}")


def _tcp(robot, transforms, model) -> dict:
    bodies = list(robot.body_names)
    if "gripper_link" in bodies:
        index = bodies.index("gripper_link")
        position = [float(value) for value in robot.data.body_pos_w[0, index].detach().cpu().tolist()]
        quaternion = _quat(robot.data.body_quat_w[0, index].detach().cpu().tolist())
        gripper = quat_wxyz_to_matrix(quaternion, position)
        source = "measured_gripper_link_composed_with_gripper_frame_joint"
    else:
        gripper = transforms["gripper_link"]
        source = "urdf_gripper_link_composed_with_gripper_frame_joint"
    tcp = gripper @ model.tcp_in_gripper()
    return {
        "joint": "gripper_frame_joint",
        "source": source,
        "position_m": tcp[:3, 3].tolist(),
        "quaternion_wxyz": matrix_to_quat_wxyz(tcp),
        "approach_world": tcp[:3, 2].tolist(),
    }


def _runtime_limits(robot) -> dict:
    rows = {"actuators": {}}
    for name, actuator in robot.actuators.items():
        rows["actuators"][name] = {
            "joint_names": list(actuator.joint_names),
            "velocity_limit_sim": _tensor(actuator.velocity_limit_sim),
            "velocity_limit": _tensor(actuator.velocity_limit),
            "effort_limit_sim": _tensor(actuator.effort_limit_sim),
            "effort_limit": _tensor(actuator.effort_limit),
            "stiffness": _tensor(actuator.stiffness),
            "damping": _tensor(actuator.damping),
        }
    joint_ids, names = robot.find_joints(list(JOINTS), preserve_order=True)
    rows["articulation_joint_names"] = list(names)
    if hasattr(robot.data, "joint_velocity_limits"):
        limits = robot.data.joint_velocity_limits[0, joint_ids].detach().cpu().tolist()
        rows["articulation_joint_velocity_limits_rad_s"] = [float(value) for value in limits]
    if hasattr(robot.data, "default_joint_pos_limits"):
        limits = robot.data.default_joint_pos_limits[0, joint_ids].detach().cpu().tolist()
        rows["default_joint_pos_limits_rad"] = limits
    return rows


def _missing(report: dict) -> list[str]:
    missing = []
    configured = report.get("configured_before_spawn", {})
    for key in ("root_position_m", "root_quaternion_wxyz", "joint_position_rad", "urdf_limits", "actuators"):
        if key not in configured:
            missing.append(f"configured.{key}")
    for label in ("measured_after_reset", "measured_after_settle"):
        measured = report.get(label, {})
        for key in ("root_position_m", "joint_position_rad", "joint_position_target_rad", "frames", "tcp_pose"):
            if key not in measured:
                missing.append(f"{label}.{key}")
        if len(measured.get("joint_position_rad", [])) != 6:
            missing.append(f"{label}.joint_width")
    return missing


def _quat(values) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    if norm < 1e-12:
        raise RuntimeError("reason=quaternion_zero")
    array = array / norm
    if array[0] < 0.0:
        array = -array
    return [float(value) for value in array]


def _tensor(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return _plain(value)


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def _flush(report: dict) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(f"event=spawn_audit report={REPORT} bytes={REPORT.stat().st_size}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
