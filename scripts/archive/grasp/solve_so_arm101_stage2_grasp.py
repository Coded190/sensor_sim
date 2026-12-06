"""Solve one geometric grasp from the preserved open pre-grasp.

The search stays at the saved mount. It does not move the can or rewrite
the start state.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.can_workspace import sample_joint_path
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.robot_reachability import solve_ik
from sensor_sim.scene_gen.start_state import URDF_PATH, _scene, joint_margins, scene_clearance
from sensor_sim.scene_gen.task_scene_connector import quat_wxyz_to_matrix

ROOT = Path("/home/cmoore/sensor_sim")
START = ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json"
TARGETS = ROOT / "dataset/task_scene/reports/so_arm101_blocker_resolution_v2/can_grasp_targets.json"
OUT = ROOT / "dataset/task_scene/reports/so_arm101_stage2_runtime_contact_v1/grasp_ik.json"
ALLOWED_ENDPOINT = ("gripper_link:can_0", "moving_jaw_so101_v1_link:can_0")


def main() -> int:
    start = json.loads(START.read_text(encoding="utf-8"))
    targets = json.loads(TARGETS.read_text(encoding="utf-8"))
    model = load_urdf(URDF_PATH)
    scene = _scene()
    base = quat_wxyz_to_matrix(start["root_quaternion_wxyz"], start["root_position_m"])
    seed = list(start["joint_position_rad"])
    names = ["top_1"] + [row["name"] for row in targets["candidates"] if row["name"] != "top_1" and row.get("pads_fit_around_can")]
    rows = {row["name"]: row for row in targets["candidates"]}
    attempts = []
    selected = None
    for name in names:
        target = rows[name]
        solved = solve_ik(model, np.asarray(target["geometric_grasp_tcp_m"]), np.asarray(target["approach"]), seed, damping=0.05, base=base)
        positions = dict(zip(CONTROLLED_JOINTS, solved["joint_position_rad"], strict=True))
        margins = joint_margins(model, positions)
        path = sample_joint_path(model, seed, solved["joint_position_rad"], base)
        samples = [_sample(model, base, scene, values, index == len(path) - 1) for index, values in enumerate(path)]
        attempt = {
            "grasp": name,
            "solved": solved["solved"],
            "reason": solved["reason"],
            "position_error_m": solved["position_error_m"],
            "approach_error_deg": solved["approach_error_deg"],
            "minimum_arm_margin": margins["minimum_arm_margin"],
            "margin_passed": bool(margins["minimum_arm_margin"] >= 0.10),
            "path_samples": len(path),
            "path_passed": all(item["passed"] for item in samples),
            "path_failures": [item for item in samples if not item["passed"]][:5],
            "joint_position_rad": solved["joint_position_rad"],
        }
        attempt["passed"] = bool(attempt["solved"] and attempt["margin_passed"] and attempt["path_passed"])
        attempts.append(attempt)
        if attempt["passed"]:
            selected = attempt
            break
    report = {
        "status": "passed" if selected else "failed",
        "reason": "grasp_path_ready" if selected else "no_grasp_at_saved_mount",
        "mount_id": start["selected_mount_id"],
        "seed_joint_position_rad": seed,
        "selected": selected,
        "attempts": attempts,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"event=grasp_ik status={report['status']} reason={report['reason']} attempts={len(attempts)}", flush=True)
    return 0 if report["status"] == "passed" else 1


def _sample(model, base, scene, values: list[float], endpoint: bool) -> dict:
    positions = dict(zip(CONTROLLED_JOINTS, values, strict=True))
    clearance = scene_clearance(model, positions, base, scene, None, True)
    pair = clearance["scene_pair"]
    distance = clearance["scene_distance_m"]
    allowed = endpoint and pair in ALLOWED_ENDPOINT
    passed = clearance["self_distance_m"] >= 0.001 and (distance >= 0.001 or allowed)
    return {"endpoint": endpoint, "scene_distance_m": distance, "scene_pair": pair, "self_distance_m": clearance["self_distance_m"], "passed": bool(passed)}


if __name__ == "__main__":
    raise SystemExit(main())
