"""Table interference checks. One case per process: a or b."""

from __future__ import annotations

import json
import sys
import traceback

import diagnose_so_arm101_pad_runtime_contact as diag

OUT = diag.ROOT / "dataset/task_scene/reports/so_arm101_grasp_alignment_v7"


def main() -> int:
    case = sys.argv[1] if len(sys.argv) > 1 else "a"
    OUT.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--headless", "--device", "cpu"]
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True).app
    import omni.kit.app

    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.sensors.physics", True)
    report = {"status": "failed", "case": case, "simulation_device": "cpu"}
    try:
        report.update(_run(case == "b"))
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        path = OUT / f"test_{case}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"event=table_v7 case={case} status={report.get('status')} contacts={report.get('robot_table_events')}", flush=True)
        app.close()
    return 0 if report.get("status") == "measured" else 1


def _run(spawn_can: bool) -> dict:
    import json
    import torch

    robot, sim, stage, _paths, _sensors = diag._robot_with_pieces(False, True, reset=False)
    diag._spawn_table()
    can = diag._spawn_can(True) if spawn_can else None
    watched = ["/World/Robot", "/World/Table"]
    diag._report_on(stage, watched)
    sim.reset()
    diag._report_on(stage, watched)
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    joints = list(start["joint_position_rad"])
    diag._write_state(robot, root, joints)
    callback = diag.Callback()
    subscription = diag._subscribe(callback)
    pairs = []
    for step in range(120):
        diag._command(robot, joints)
        callback.step = step
        sim.step(render=False)
        robot.update(diag.TIMESTEP_S)
        if can is not None:
            can.update(diag.TIMESTEP_S)
        for event in callback.raw:
            if event.get("step") != step:
                continue
            names = event.get("actor0", "") + event.get("actor1", "")
            if "Table" not in names or "Robot" not in names:
                continue
            pairs.append({"step": step, "actor0": event.get("actor0"), "actor1": event.get("actor1"), "collider0": event.get("collider0"), "collider1": event.get("collider1")})
    return {
        "status": "measured",
        "robot_table_events": len(pairs),
        "unique_pairs": sorted({f"{item['collider0']}|{item['collider1']}" for item in pairs})[:30],
        "subscription_retained": subscription is not None,
        "callback_invocations": callback.invocations,
        "can_spawned": spawn_can,
    }


if __name__ == "__main__":
    raise SystemExit(main())
