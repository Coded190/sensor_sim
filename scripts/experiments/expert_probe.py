"""Run the scripted place_t expert in Isaac without sensors and report whether it covers the goal.

    uv run python -m sensor_sim.cli.launch scripts/experiments/expert_probe.py \
        --scene kitchen1 --episodes 5 --steps 150 --jitter-xy 0.02 --jitter-yaw 0.17 --out PROBE.json

Physics only: no renders, so an episode takes seconds. Writes per-episode
success, completion step and final coverage, plus a per-step trace, to
``--out``. Used to tune the expert before the pilot collect.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="kitchen1")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jitter-xy", type=float, default=0.02)
    parser.add_argument("--jitter-yaw", type=float, default=0.17)
    parser.add_argument("--config", type=Path, help="take the task and collect settings from this config instead")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--controls", type=Path, help="Use the first 16 expert starts as an action library on the next 16"
    )
    args = parser.parse_args()
    library = []
    if args.controls:
        library = json.loads(args.controls.read_text())["episodes"][:16]
        if args.seed != 20016 or args.episodes != 32 or [r["seed"] for r in library] != list(range(20000, 20016)):
            parser.error("expected two controls on development starts 20016 through 20031")

    from sensor_sim.config import load_config
    from sensor_sim.envs.closed_loop import clip_policy_action
    from sensor_sim.envs.factory import make_env, make_task
    from sensor_sim.envs.rollouts import approach_shoves, completion_step
    from sensor_sim.tasks.place_t.expert import pinch_world

    config = load_config(
        args.config,
        []
        if args.config
        else [
            f"task.start_jitter_xy_m={args.jitter_xy}",
            f"task.start_jitter_yaw_rad={args.jitter_yaw}",
        ],
    )
    task = make_task(config)
    env = make_env(config, args.scene)
    episodes = []
    try:
        for episode in range(args.episodes):
            seed = args.seed + (episode % 16 if library else episode)
            started = time.perf_counter()
            packet = env.reset(seed)
            reference = None
            if library:
                reference = (
                    library[0]
                    if episode < 16
                    else min(library, key=lambda r: np.linalg.norm(packet["state"] - r["trace"][0]["state"]))
                )
            rows = []
            disturb = approach_shoves(config, seed)
            for step in range(args.steps):
                label = clip_policy_action(task.expert_action(packet))
                action = label if disturb is None else clip_policy_action(disturb(step, packet, label))
                if reference:
                    action = np.asarray(reference["trace"][step]["action"])
                nxt = env.step(action)
                pose = env.predicate_pose()
                rows.append(
                    {
                        "step": step,
                        "action": action.tolist(),
                        "label": label.tolist(),
                        "state": packet["state"].tolist(),
                        "pinch": pinch_world(packet["hand_pose"]).tolist(),
                        "hand_y_yaw": float(np.arctan2(packet["hand_pose"][1, 1], packet["hand_pose"][0, 1])),
                        "t_position": packet["t_position"].tolist(),
                        "next_t_position": nxt["t_position"].tolist(),
                        "t_yaw": float(packet["t_yaw"]),
                        "next_t_yaw": float(nxt["t_yaw"]),
                        "touch_n": max(float(nxt["step_tee_force_n"]), float(nxt["step_finger_force_n"])),
                        **task.metrics(pose),
                    }
                )
                packet = nxt
            pose = env.predicate_pose()
            record = {
                "seed": seed,
                "start": packet.get("episode_start"),
                "source": reference["seed"] if reference else None,
                "success": int(task.success(pose)),
                "completion_step": completion_step(rows, task, pose),
                "t_start": rows[0]["t_position"],
                "t_start_yaw": rows[0]["t_yaw"],
                "goal": pose["goal"].tolist(),
                "goal_yaw": float(pose["goal_yaw"]),
                "wall_s": time.perf_counter() - started,
                **task.metrics(pose),
                "trace": rows,
            }
            episodes.append(record)
            print(
                f"event=expert_probe seed={seed} success={record['success']} "
                f"completion_step={record['completion_step']} coverage={record['coverage']:.3f} "
                f"position_error_mm={record['position_error_m'] * 1000:.1f} yaw_error_deg={record['yaw_error_deg']:.1f}",
                flush=True,
            )
    finally:
        env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    successes = [item["success"] for item in episodes]
    completions = [item["completion_step"] for item in episodes if item["completion_step"] is not None]
    summary = {
        "scene": args.scene,
        "steps": args.steps,
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "completion_step_max": max(completions, default=None),
        "episodes": episodes,
    }
    args.out.write_text(json.dumps(summary) + "\n", encoding="utf-8")
    print(f"event=expert_probe_done success_rate={summary['success_rate']:.2f} out={args.out}", flush=True)


if __name__ == "__main__":
    main()
