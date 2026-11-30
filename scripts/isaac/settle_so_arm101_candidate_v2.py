"""Settle one kinematic pre-grasp for 0.5 s under gravity.

The pose is loaded from the temporary candidate file. This process does not
write ``start_state.json``.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
CANDIDATE = ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/candidate.json"
OUT = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/candidate_settle.json"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
TIMESTEP_S = 1.0 / 120.0
STEPS = 60


def main() -> int:
    candidate = json.loads(CANDIDATE.read_text(encoding="utf-8"))["candidate"]
    command = [float(value) for value in candidate["best"]["joint_position_rad"]]
    root = [float(value) for value in candidate["root_position_m"]]
    quaternion = [float(value) for value in candidate["root_quaternion_wxyz"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    report = {"status": "failed", "command_rad": command, "root_position_m": root, "root_quaternion_wxyz": quaternion}
    try:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.assets import Articulation
        from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        robot = Articulation(robot_cfg)
        sim.reset()
        joint_ids, names = robot.find_joints(list(JOINTS), preserve_order=True)
        if list(names) != list(JOINTS):
            raise RuntimeError(f"reason=joint_order names={names}")
        pose = torch.tensor([root + quaternion], dtype=torch.float32, device=robot.device)
        robot.write_root_pose_to_sim(pose)
        robot.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=robot.device))
        state = torch.tensor([command], dtype=torch.float32, device=robot.device)
        robot.write_joint_state_to_sim(state, torch.zeros_like(state), joint_ids=joint_ids)
        robot.reset()
        for _ in range(STEPS):
            robot.set_joint_position_target(state, joint_ids=joint_ids)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(TIMESTEP_S)
        measured = [float(value) for value in robot.data.joint_pos[0, joint_ids].detach().cpu().tolist()]
        errors = [abs(left - right) for left, right in zip(measured, command, strict=True)]
        report.update(
            {
                "status": "passed" if max(errors) <= 0.02 else "failed",
                "reason": "settled_within_0.02_rad" if max(errors) <= 0.02 else "settled_joint_outside_tolerance",
                "measured_rad": measured,
                "error_rad": errors,
                "maximum_error_rad": max(errors),
                "simulation_device": str(getattr(sim, "device", "cpu")),
                "steps": STEPS,
                "timestep_s": TIMESTEP_S,
            }
        )
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"{type(exc).__name__}: {exc}"
    finally:
        OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=candidate_settle status={report['status']} reason={report.get('reason')}", flush=True)
        app.close()
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
