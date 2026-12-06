"""Trace the origin SO-ARM101 command for 0.5 s.

Process A uses gravity. Process B, selected with ``--zero-gravity``, is a
diagnostic comparison. Gains, damping, and effort limits are not changed.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
COMMAND = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0]
TIMESTEP_S = 1.0 / 120.0
STEPS = 60


def main() -> int:
    zero = "--zero-gravity" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("joint_settling_zero_gravity.json" if zero else "joint_settling_gravity.json")
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    report = {"status": "failed", "gravity": [0.0, 0.0, 0.0] if zero else [0.0, 0.0, -9.81]}
    try:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.assets import Articulation
        from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

        from sensor_sim.scene_gen.robot_kinematics import load_urdf

        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=tuple(report["gravity"]))
        )
        robot = Articulation(robot_cfg)
        sim.reset()
        joint_ids, names = robot.find_joints(list(JOINTS), preserve_order=True)
        report["joint_names"] = list(names)
        report["joint_order_matches"] = list(names) == list(JOINTS)
        report["actuators"] = _actuators(robot)
        report["urdf_shoulder_lift"] = _urdf_joint(load_urdf("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf"))
        _initialize(robot, sim, joint_ids)
        target_before = _vector(robot.data.joint_pos_target, joint_ids)
        report["limits"] = _limits(robot, joint_ids)
        report["bodies_at_reset"] = _bodies(robot)
        steps = []
        for index in range(STEPS):
            _command(robot, joint_ids)
            sim.step(render=False)
            robot.update(TIMESTEP_S)
            steps.append(_sample(robot, joint_ids, index))
        report["bodies_after_settle"] = _bodies(robot)
        target_after = _vector(robot.data.joint_pos_target, joint_ids)
        report["steps"] = steps
        report["target_before_rad"] = target_before
        report["target_after_rad"] = target_after
        report["target_unchanged"] = _close(target_before, target_after) and _close(target_after, COMMAND)
        report["final_error_rad"] = [abs(measured - command) for measured, command in zip(steps[-1]["position_rad"], COMMAND, strict=True)]
        report["causes"] = _causes(report, steps)
        report["status"] = "measured"
        report["reason"] = "trace_recorded"
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=joint_settling status={report['status']} path={path}", flush=True)
        app.close()
    return 0 if report["status"] == "measured" else 1


def _initialize(robot, sim, joint_ids) -> None:
    import torch

    pose = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=robot.device)
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=robot.device))
    state = torch.tensor([COMMAND], dtype=torch.float32, device=robot.device)
    robot.write_joint_state_to_sim(state, torch.zeros_like(state), joint_ids=joint_ids)
    robot.reset()
    _command(robot, joint_ids)


def _command(robot, joint_ids) -> None:
    import torch

    target = torch.tensor([COMMAND], dtype=torch.float32, device=robot.device)
    robot.set_joint_position_target(target, joint_ids=joint_ids)
    robot.write_data_to_sim()


def _sample(robot, joint_ids, index: int) -> dict:
    position = _vector(robot.data.joint_pos, joint_ids)
    velocity = _vector(robot.data.joint_vel, joint_ids)
    target = _vector(robot.data.joint_pos_target, joint_ids)
    effort = _optional(robot, "applied_torque", joint_ids) or _optional(robot, "computed_torque", joint_ids) or _optional(robot, "joint_effort", joint_ids)
    return {
        "step": index,
        "time_s": (index + 1) * TIMESTEP_S,
        "target_rad": target,
        "position_rad": position,
        "velocity_rad_s": velocity,
        "effort": effort,
        "root_position_m": _vector(robot.data.root_pos_w, None),
    }


def _causes(report: dict, steps: list[dict]) -> list[str]:
    causes = []
    if not report.get("joint_order_matches"):
        causes.append("joint_name_or_index_mismatch")
    if not report.get("target_unchanged"):
        causes.append("target_initialization")
    errors = report.get("final_error_rad") or []
    saturated = False
    for step in steps:
        effort = step.get("effort") or []
        if len(effort) > 1 and abs(abs(float(effort[1])) - 1.9) < 0.02:
            saturated = True
    if saturated:
        causes.append("shoulder_lift_effort_at_configured_limit")
    if len(errors) > 1 and errors[1] > 0.02:
        if report["gravity"][2] == 0.0:
            causes.append("error_remains_without_gravity")
        else:
            causes.append("gravity_enabled_deflection")
    limits = (report.get("limits") or {}).get("lower_upper_rad") or []
    if len(limits) > 1 and len(steps):
        position = steps[-1]["position_rad"][1]
        lower, upper = limits[1]
        if min(abs(position - lower), abs(position - upper)) < 0.01:
            causes.append("shoulder_lift_on_position_limit")
    if not causes:
        causes.append("within_tolerance")
    return causes


def _close(left, right, tolerance: float = 1e-4) -> bool:
    return len(left) == len(right) and all(abs(float(a) - float(b)) <= tolerance for a, b in zip(left, right, strict=True))


def _actuators(robot) -> dict:
    rows = {}
    for name, actuator in robot.actuators.items():
        rows[name] = {
            "joint_names": list(actuator.joint_names),
            "stiffness": _plain(getattr(actuator, "stiffness", None)),
            "damping": _plain(getattr(actuator, "damping", None)),
            "effort_limit": _plain(getattr(actuator, "effort_limit", None)),
            "velocity_limit": _plain(getattr(actuator, "velocity_limit", None)),
            "velocity_limit_sim": _plain(getattr(actuator, "velocity_limit_sim", None)),
        }
    return rows


def _urdf_joint(model) -> dict:
    joint = model.joint("shoulder_lift")
    return {
        "axis": joint.axis.tolist() if hasattr(joint.axis, "tolist") else list(joint.axis),
        "origin_translation_m": joint.origin[:3, 3].tolist(),
        "lower_rad": joint.lower,
        "upper_rad": joint.upper,
        "parent": joint.parent,
        "child": joint.child,
    }


def _limits(robot, joint_ids) -> dict:
    value = getattr(robot.data, "joint_pos_limits", None)
    if value is None:
        return {}
    tensor = value[0, joint_ids].detach().cpu().tolist()
    return {"lower_upper_rad": tensor}


def _bodies(robot) -> dict:
    names = [str(name) for name in robot.body_names]
    wanted = [name for name in names if "shoulder" in name or name in {"base_link", "upper_arm_link"}]
    positions = robot.data.body_pos_w[0].detach().cpu().tolist()
    return {name: positions[names.index(name)] for name in wanted if name in names}


def _vector(value, joint_ids):
    tensor = value[0] if joint_ids is None else value[0, joint_ids]
    return [float(item) for item in tensor.detach().cpu().tolist()]


def _optional(robot, name, joint_ids):
    value = getattr(robot.data, name, None)
    if value is None:
        return None
    try:
        return _vector(value, joint_ids)
    except Exception:
        return None


def _plain(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return value if isinstance(value, list) else str(value)


if __name__ == "__main__":
    raise SystemExit(main())
