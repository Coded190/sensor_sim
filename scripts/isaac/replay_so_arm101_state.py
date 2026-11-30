"""Replay the no-contact record in a second Isaac process.

Tracking error is the difference between the commanded joint target and the
measured joint position. It is reported separately from the URDF FK error of
the measured joints.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
RECORD = ROOT / "dataset" / "task_scene" / "robot_state" / "so_arm101_nocontact_v1" / "record.json"
OUT = ROOT / "dataset" / "task_scene" / "robot_state" / "so_arm101_nocontact_v1"
if not RECORD.is_file():
    report = {"status": "blocked", "reason": "record_missing"}
    (OUT / "replay_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(2)

LOG = OUT / "replay_kit.log"
sys.argv = [sys.argv[0], "--device", "cpu", "--kit_args", f"--/log/file={LOG} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import Articulation
from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG
from sensor_sim.scene_gen.articulated_state import read_record
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
TIMESTEP_S = 1.0 / 120.0


def main() -> int:
    record = read_record(RECORD)
    indexes = [0, len(record["frames"]) // 2, len(record["frames"]) - 1]
    report = {"status": "failed", "stage": "6_second_process_replay", "frames": []}
    try:
        model = load_urdf(URDF)
        if model.sha256 != record["urdf_sha256"]:
            raise RuntimeError("reason=urdf_hash_mismatch")
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        robot = Articulation(robot_cfg)
        sim.reset()
        for index in indexes:
            frame = record["frames"][index]
            joint_ids, names = robot.find_joints(list(CONTROLLED_JOINTS), preserve_order=True)
            if list(names) != list(record["joint_names"]):
                raise RuntimeError("reason=joint_order")
            recorded = torch.tensor([frame["joint_position_rad"]], dtype=torch.float32, device=robot.device)
            robot.write_joint_state_to_sim(recorded, torch.zeros_like(recorded), joint_ids=joint_ids)
            robot.write_data_to_sim()
            robot.update(TIMESTEP_S)
            state_measured = np.array(robot.data.joint_pos[0, joint_ids].detach().cpu().tolist())
            root_position = [float(value) for value in robot.data.root_pos_w[0].detach().cpu().tolist()]
            root_quat = [float(value) for value in robot.data.root_quat_w[0].detach().cpu().tolist()]
            base = quat_wxyz_to_matrix(root_quat, root_position)
            fk = model.link_transforms(model.controlled_positions(state_measured.tolist()), base)
            tcp = fk["gripper_link"] @ model.tcp_in_gripper()
            names = list(robot.body_names)
            body_index = names.index("gripper_link")
            body_position = np.array(robot.data.body_pos_w[0, body_index].detach().cpu().tolist())
            recorded_body = np.array(frame["links"]["gripper_link"]["position_m"])
            target = torch.tensor([frame["joint_target_rad"]], dtype=torch.float32, device=robot.device)
            robot.set_joint_position_target(target, joint_ids=joint_ids)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(TIMESTEP_S)
            tracked = np.array(robot.data.joint_pos[0, joint_ids].detach().cpu().tolist())
            report["frames"].append(
                {
                    "frame_index": frame["frame_index"],
                    "tracking_error_rad": float(np.linalg.norm(tracked - np.array(frame["joint_target_rad"]))),
                    "fk_tcp_error_m": float(np.linalg.norm(tcp[:3, 3] - np.array(frame["tcp_pose"]["position_m"]))),
                    "body_position_error_m": float(np.linalg.norm(body_position - recorded_body)),
                }
            )
        tracking = max(item["tracking_error_rad"] for item in report["frames"])
        fk_error = max(item["fk_tcp_error_m"] for item in report["frames"])
        body_error = max(item["body_position_error_m"] for item in report["frames"])
        report["max_tracking_error_rad"] = tracking
        report["max_fk_tcp_error_m"] = fk_error
        report["max_body_position_error_m"] = body_error
        report["status"] = "passed" if fk_error <= 0.002 and body_error <= 0.002 else "failed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    (OUT / "replay_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"status={report['status']} error={report.get('error')}", flush=True)
    os._exit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
