"""Short in-limit quintic used as a controller diagnostic.

The arm is not dragged with ``write_joint_state_to_sim`` after the initial
reset. Velocity limits are read from the live articulation. The URDF value
is recorded and is not used as the operative limit by itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/stage6_tracking.json"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
START = [0.0, 0.2, -0.2, 0.8, 0.1, 1.26536425]
DELTA = [0.08, 0.0, 0.0, 0.0, 0.0, 0.0]
TIMESTEP_S = 1.0 / 120.0


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    report = {"status": "failed", "label": "controller_diagnostic_not_a_task_trajectory"}
    try:
        import copy

        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.assets import Articulation
        from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

        from sensor_sim.scene_gen.ready_trajectory import EVALUATION_ACCELERATION_RAD_S2, effective_velocity_limits, sample_quintic, segment_duration_s
        from sensor_sim.scene_gen.robot_kinematics import load_urdf

        model = load_urdf("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
        urdf_velocity = [float(model.joint(name).velocity) for name in JOINTS]
        goal = [value + offset for value, offset in zip(START, DELTA, strict=True)]
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.init_state.pos = (0.0, 0.0, 0.5)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        robot = Articulation(robot_cfg)
        sim.reset()
        joint_ids, names = robot.find_joints(list(JOINTS), preserve_order=True)
        if list(names) != list(JOINTS):
            raise RuntimeError(f"reason=joint_order names={names}")
        live = _live_velocity(robot, joint_ids)
        actuator = _actuator_velocity(robot)
        limits = effective_velocity_limits({"urdf": urdf_velocity, "actuator": actuator, "live_articulation": live})
        timing = segment_duration_s(DELTA, limits, EVALUATION_ACCELERATION_RAD_S2, TIMESTEP_S)
        samples = sample_quintic(START, goal, timing["steps"])
        _write_state(robot, joint_ids, START)
        robot.reset()
        rows = []
        for sample in samples:
            _command(robot, joint_ids, sample)
            sim.step(render=False)
            robot.update(TIMESTEP_S)
            measured = _vector(robot.data.joint_pos, joint_ids)
            velocity = _vector(robot.data.joint_vel, joint_ids)
            error = [abs(left - right) for left, right in zip(measured, sample, strict=True)]
            rows.append({"target_rad": sample, "measured_rad": measured, "velocity_rad_s": velocity, "error_rad": error})
        errors = np.asarray([row["error_rad"] for row in rows], dtype=np.float64)
        report.update(
            {
                "status": "measured",
                "reason": "tracking_recorded",
                "simulation_device": str(getattr(sim, "device", "cpu")),
                "root_position_m": [0.0, 0.0, 0.5],
                "urdf_velocity_rad_s": urdf_velocity,
                "live_velocity_rad_s": live,
                "actuator_velocity_rad_s": actuator,
                "operative_velocity_rad_s": limits,
                "evaluation_acceleration_rad_s2": EVALUATION_ACCELERATION_RAD_S2,
                "timing": timing,
                "samples": rows,
                "maximum_error_rad": float(errors.max()) if errors.size else None,
                "rms_error_rad": float(np.sqrt(np.mean(errors**2))) if errors.size else None,
                "per_joint_maximum_error_rad": errors.max(axis=0).tolist() if errors.size else [],
                "write_joint_state_after_reset": False,
            }
        )
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=tracking status={report['status']} reason={report['reason']}", flush=True)
        app.close()
    return 0 if report["status"] == "measured" else 1


def _write_state(robot, joint_ids, values) -> None:
    import torch

    pose = torch.tensor([[0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=robot.device)
    robot.write_root_pose_to_sim(pose)
    robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=robot.device))
    state = torch.tensor([values], dtype=torch.float32, device=robot.device)
    robot.write_joint_state_to_sim(state, torch.zeros_like(state), joint_ids=joint_ids)


def _command(robot, joint_ids, values) -> None:
    import torch

    target = torch.tensor([values], dtype=torch.float32, device=robot.device)
    robot.set_joint_position_target(target, joint_ids=joint_ids)
    robot.write_data_to_sim()


def _live_velocity(robot, joint_ids) -> list[float | None]:
    for name in ("joint_vel_limits", "joint_velocity_limits"):
        value = getattr(robot.data, name, None)
        if value is not None:
            return [float(item) for item in value[0, joint_ids].detach().cpu().tolist()]
    return [None] * len(JOINTS)


def _actuator_velocity(robot) -> list[float | None]:
    found = {name: None for name in JOINTS}
    for actuator in robot.actuators.values():
        limit = getattr(actuator, "velocity_limit_sim", None)
        if limit is None:
            limit = getattr(actuator, "velocity_limit", None)
        number = _first(limit)
        for name in actuator.joint_names:
            if name in found and number is not None:
                found[name] = number
    return [found[name] for name in JOINTS]


def _first(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        values = value.detach().cpu().flatten().tolist()
        return float(values[0]) if values else None
    if isinstance(value, dict):
        return _first(next(iter(value.values()), None))
    try:
        return float(value)
    except TypeError:
        return None


def _vector(value, joint_ids):
    return [float(item) for item in value[0, joint_ids].detach().cpu().tolist()]


if __name__ == "__main__":
    raise SystemExit(main())
