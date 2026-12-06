"""Replay recorded ready-trajectory targets in a second process.

A missing record or a missing qualified start state writes a blocked report.
The replay commands the saved targets. It does not call
``write_joint_state_to_sim`` after the initial reset.
"""

from __future__ import annotations

import json
from pathlib import Path

from sensor_sim.scene_gen.start_state import StartStateError, require_qualified_start_state

ROOT = Path("/home/cmoore/sensor_sim")
RECORD = ROOT / "dataset/task_scene/robot_state/so_arm101_ready_trajectory_v1/record.json"
OUTPUT = ROOT / "dataset/task_scene/robot_state/so_arm101_ready_trajectory_v1/replay.json"


def main() -> int:
    if OUTPUT.exists():
        raise SystemExit(f"reason=output_exists path={OUTPUT}")
    try:
        start_state = require_qualified_start_state()
        record = json.loads(RECORD.read_text(encoding="utf-8"))
    except (StartStateError, OSError, json.JSONDecodeError) as exc:
        report = {
            "status": "blocked",
            "reason": "trajectory_not_recorded",
            "detail": f"{type(exc).__name__}: {exc}",
            "isaac": "not_started",
            "contact": "not_measured",
            "record_path": str(RECORD),
        }
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("event=ready_replay status=blocked reason=trajectory_not_recorded isaac=not_started", flush=True)
        return 2
    if record.get("status") != "recorded" or not record.get("frames"):
        report = {
            "status": "blocked",
            "reason": "trajectory_not_recorded",
            "record_status": record.get("status"),
            "isaac": "not_started",
            "contact": "not_measured",
        }
        OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("event=ready_replay status=blocked reason=trajectory_not_recorded", flush=True)
        return 2
    return _replay(start_state, record)


def _replay(start_state: dict, record: dict) -> int:
    import copy
    import sys

    from isaaclab.app import AppLauncher

    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    app = AppLauncher(headless=True, enable_cameras=False).app
    report = {"status": "blocked", "reason": "replay_failed", "contact": "not_measured"}
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation
        from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

        from sensor_sim.scene_gen.start_state import TIMESTEP_S, initialize_articulation
        from scripts.isaac.record_so_arm101_ready_trajectory import _command, _frame

        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.init_state.pos = tuple(start_state["root_position_m"])
        robot_cfg.init_state.rot = tuple(start_state["root_quaternion_wxyz"])
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TIMESTEP_S, device="cpu", gravity=(0.0, 0.0, -9.81)))
        robot = Articulation(robot_cfg)
        sim.reset()
        ready = [float(value) for value in start_state["joint_position_rad"]]
        initialize_articulation(robot, sim, start_state, ready)
        measured = []
        max_error = [0.0] * 6
        for frame in record["frames"]:
            command = frame["command_rad"]
            _command(robot, command)
            sim.step(render=False)
            robot.update(TIMESTEP_S)
            current = _frame(robot, command)
            errors = [abs(left - right) for left, right in zip(current["measured_position_rad"], command, strict=True)]
            max_error = [max(left, right) for left, right in zip(max_error, errors, strict=True)]
            measured.append(current)
        report = {
            "status": "replayed",
            "reason": "targets_commanded",
            "max_tracking_error_rad": max_error,
            "frames": measured,
            "contact": "not_measured",
            "serialization_note": "Tracking error is measured against the commanded target. It is separate from file serialization.",
        }
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        app.close()
    print(f"event=ready_replay status={report['status']} reason={report['reason']}", flush=True)
    return 0 if report["status"] == "replayed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
