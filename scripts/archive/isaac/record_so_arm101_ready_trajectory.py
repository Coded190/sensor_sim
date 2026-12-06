"""Record the quintic ready trajectory from the qualified start state.

Without ``start_state.json`` this process writes a blocked report and does
not start Isaac. It does not fall back to ``SO_ARM101_CFG.init_state`` and
it does not overwrite ``so_arm101_nocontact_v1``.
"""

from __future__ import annotations

import json
from pathlib import Path

from sensor_sim.scene_gen.ready_trajectory import EVALUATION_ACCELERATION_RAD_S2, SCALE_FACTORS, scaled_waypoints
from sensor_sim.scene_gen.start_state import StartStateError, require_qualified_start_state

ROOT = Path("/home/cmoore/sensor_sim")
OUTPUT = ROOT / "dataset/task_scene/robot_state/so_arm101_ready_trajectory_v1"


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT / "record.json"
    if report_path.exists():
        raise SystemExit(f"reason=output_exists path={report_path}")
    try:
        start_state = require_qualified_start_state()
    except StartStateError as exc:
        report = {
            "status": "blocked",
            "reason": "start_state_not_qualified",
            "detail": str(exc),
            "isaac": "not_started",
            "contact": "not_measured",
            "acceleration_rad_s2": EVALUATION_ACCELERATION_RAD_S2,
            "acceleration_bound_is_evaluation_choice": True,
            "scale_factors": list(SCALE_FACTORS),
            "waypoint_pattern": "q0 ready; q1 ready+delta; q2 ready-mirror; q3 ready",
            "historical_record": str(ROOT / "dataset/task_scene/robot_state/so_arm101_nocontact_v1/record.json"),
            "historical_record_untouched": True,
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=ready_trajectory status=blocked reason=start_state_not_qualified isaac=not_started", flush=True)
        return 2
    return _record(start_state, report_path)


def _record(start_state: dict, report_path: Path) -> int:
    """Command the trajectory once a qualified pose exists.

    Velocity limits are read from the live articulation. This function is
    not called when the ready posture is blocked.
    """
    import copy
    import sys

    import torch
    from isaaclab.app import AppLauncher

    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    app = AppLauncher(headless=True, enable_cameras=False).app
    report = {"status": "blocked", "reason": "not_recorded", "contact": "not_measured"}
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

        from sensor_sim.scene_gen.ready_trajectory import effective_velocity_limits, sample_quintic, segment_duration_s
        from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS
        from sensor_sim.scene_gen.start_state import TIMESTEP_S, initialize_articulation

        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.init_state.pos = tuple(start_state["root_position_m"])
        robot_cfg.init_state.rot = tuple(start_state["root_quaternion_wxyz"])
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        robot = Articulation(robot_cfg)
        sim.reset()
        ready = [float(value) for value in start_state["joint_position_rad"]]
        settle = initialize_articulation(robot, sim, start_state, ready)
        limits = _limits(robot)
        velocity = effective_velocity_limits(limits)
        scale = SCALE_FACTORS[0]
        poses = scaled_waypoints(ready, scale)
        frames = []
        for start, end in zip(poses, poses[1:], strict=True):
            timing = segment_duration_s([right - left for left, right in zip(start, end, strict=True)], velocity)
            samples = sample_quintic(start, end, timing["steps"])
            for sample in samples[1:]:
                _command(robot, sample)
                sim.step(render=False)
                robot.update(TIMESTEP_S)
                frames.append(_frame(robot, sample))
        report = {
            "status": "recorded",
            "reason": "trajectory_commanded",
            "settle": settle,
            "velocity_limit_sources": limits,
            "effective_velocity_limit_rad_s": velocity,
            "scale": scale,
            "acceleration_rad_s2": EVALUATION_ACCELERATION_RAD_S2,
            "acceleration_bound_is_evaluation_choice": True,
            "joint_names": list(CONTROLLED_JOINTS),
            "frames": frames,
            "contact": "not_measured",
            "simulation_device": str(getattr(sim, "device", "unknown")),
        }
    except Exception as exc:
        report["status"] = "blocked"
        report["reason"] = "trajectory_failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        app.close()
    print(f"event=ready_trajectory status={report['status']} reason={report['reason']}", flush=True)
    return 0 if report["status"] == "recorded" else 2


def _limits(robot) -> dict[str, list[float | None]]:
    joint_ids, names = robot.find_joints(
        ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
        preserve_order=True,
    )
    sources: dict[str, list[float | None]] = {}
    actuator_values = [None] * len(names)
    for actuator in robot.actuators.values():
        for joint_name, limit in zip(actuator.joint_names, _as_list(getattr(actuator, "velocity_limit_sim", None)), strict=False):
            if joint_name in names:
                actuator_values[names.index(joint_name)] = limit
    sources["actuator_velocity_limit_sim"] = actuator_values
    if hasattr(robot.data, "joint_vel_limits"):
        tensor = robot.data.joint_vel_limits[0, joint_ids].detach().cpu().tolist()
        sources["articulation_joint_vel_limits"] = [float(value) for value in tensor]
    elif hasattr(robot.data, "joint_velocity_limits"):
        tensor = robot.data.joint_velocity_limits[0, joint_ids].detach().cpu().tolist()
        sources["articulation_joint_velocity_limits"] = [float(value) for value in tensor]
    return sources


def _as_list(value):
    if value is None:
        return []
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    return list(value)


def _command(robot, sample: list[float]) -> None:
    import torch

    joint_ids, _ = robot.find_joints(
        ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
        preserve_order=True,
    )
    target = torch.tensor(sample, dtype=torch.float32, device=robot.device).unsqueeze(0)
    robot.set_joint_position_target(target, joint_ids=joint_ids)
    robot.write_data_to_sim()


def _frame(robot, command: list[float]) -> dict:
    joint_ids, _ = robot.find_joints(
        ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
        preserve_order=True,
    )
    position = robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()
    velocity = robot.data.joint_vel[0, joint_ids].detach().cpu().tolist()
    return {
        "command_rad": [float(value) for value in command],
        "measured_position_rad": [float(value) for value in position],
        "measured_velocity_rad_s": [float(value) for value in velocity],
    }


if __name__ == "__main__":
    raise SystemExit(main())
