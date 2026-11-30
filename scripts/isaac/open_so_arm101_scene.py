"""Open the frozen table, can, and SO-ARM101 in an interactive viewport.

This script does not pass --headless. After the initial pose is written, the
timeline stays stopped. The Physics Inspector moves joints with its own
authoring simulation, and that simulation writes the new pose to USD. Fabric
must stay off, or the viewport keeps the pose from the physics buffer and the
inspector appears to do nothing.
"""

from __future__ import annotations

import json

import diagnose_so_arm101_pad_runtime_contact as diag


def main() -> int:
    import argparse

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Open the pick-can scene with a viewport.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = False
    app = AppLauncher(args).app
    import isaaclab.sim as sim_utils
    import torch

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=diag.TIMESTEP_S, device=args.device, use_fabric=False)
    )
    import copy

    from isaaclab.assets import Articulation
    from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

    robot_cfg = copy.deepcopy(SO_ARM101_CFG)
    robot_cfg.prim_path = "/World/Robot"
    robot = Articulation(robot_cfg)
    diag._spawn_table()
    diag._spawn_can(True)
    sim.reset()
    start = json.loads((diag.ROOT / "dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json").read_text())
    root = torch.tensor([[*start["root_position_m"], *start["root_quaternion_wxyz"]]], dtype=torch.float32)
    diag._write_state(robot, root, start["joint_position_rad"])
    import omni.timeline

    omni.timeline.get_timeline_interface().stop()
    print(
        "event=viewport_open headless=false timeline=stopped fabric=false "
        "reason=physics_inspector_writes_usd",
        flush=True,
    )
    print(f"event=can_usd path={diag.CAN_USD}", flush=True)
    print(f"event=table_usd path={diag.TABLE_USD}", flush=True)
    while app.is_running():
        app.update()
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
