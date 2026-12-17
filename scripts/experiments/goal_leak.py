"""How far can a policy get that sees the goal and its own hand, but never the T?

    uv run python -m sensor_sim.cli.launch scripts/experiments/goal_leak.py OUT.jsonl

Use --offset to test 60000–60031 with eight blind strategies on the offset sampler.
The original sampler puts the T on the goal's stem axis, 100-125 mm behind the goal. The scripted expert runs here with the T
pose replaced by that rule. After the fingers reach the assumed T, the assumed T moves and turns with the hand. The
true T pose and the contact forces never reach the expert in the blind modes. Physics only, no rendering. The starts
come from the unused end of the training pool.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from sensor_sim.config import load_config
from sensor_sim.tasks.place_t.expert import pinch_world, stem_axis

CONFIG = Path("configs/experiments/kitchen1-raised.yaml")
STARTS = range(22500, 22532)
# Assumed distance from T to goal in metres. The sampler draws it uniformly from 0.100 to 0.125.
MODES = {"true_pose": None, "goal_middle": 0.1125, "goal_far": 0.125}
# Back face of the crossbar, 28 mm, plus the 8.8 mm half depth of the flush fingertips.
REACH_M = 0.0368
HEIGHT_M = 0.01


class AssumedT:
    """The T pose a sighted-goal, blind-T policy can keep track of."""

    def __init__(self, packet, distance):
        self.goal = np.asarray(packet["goal"], dtype=float)
        self.yaw = float(packet["goal_yaw"])
        self.position = self.goal.copy()
        self.position[:2] -= distance * stem_axis(self.yaw, packet.get("tee_rects"))
        self.touched = False

    def packet(self, packet):
        """The expert's packet with the assumed pose and contact instead of the measured ones."""
        hand = np.asarray(packet["hand_pose"], dtype=float)
        pinch = pinch_world(hand)
        axis = stem_axis(self.yaw, packet.get("tee_rects"))
        gap = float((self.position[:2] - pinch[:2]) @ axis) - REACH_M
        touching = gap <= 0 and abs(pinch[2] - self.position[2]) <= HEIGHT_M
        if touching:
            self.touched = True
            self.position[:2] -= gap * axis
            self.yaw = float(np.arctan2(hand[1, 1], hand[0, 1]))
        force = 1.0 if touching else 0.0
        peak = 1.0 if self.touched else 0.0
        return {
            **packet,
            "t_position": self.position.copy(),
            "t_yaw": self.yaw,
            "tee_force_peak_n": peak,
            "finger_force_peak_n": peak,
            "step_tee_force_n": force,
            "step_finger_force_n": force,
        }


def main():
    from sensor_sim.envs.closed_loop import clip_policy_action
    from sensor_sim.envs.factory import make_env, make_task

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offset", action="store_true")
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=["true_pose", "goal_middle", "goal_far", "center", "near", "left", "right", "left_turn", "right_turn"],
    )
    parser.add_argument("--lead-mm", type=float)
    parser.add_argument("--lookahead-mm", type=float)
    args = parser.parse_args()
    modes = MODES
    starts = STARTS
    if args.offset:
        starts = range(60000, 60032)
        modes = {
            **MODES,
            "center": 0.120,
            "near": 0.095,
            "left": 0.113,
            "right": 0.113,
            "left_turn": 0.113,
            "right_turn": 0.113,
        }
    if args.mode and set(args.mode) - modes.keys():
        parser.error("additional blind strategies require --offset")
    if args.mode:
        modes = {m: modes[m] for m in args.mode}
    if args.lead_mm is not None:
        from sensor_sim.tasks.place_t import expert

        expert.PUSH_LEAD_MAX_M = args.lead_mm / 1000.0
    if args.lookahead_mm is not None:
        from sensor_sim.tasks.place_t import expert

        expert.LOOKAHEAD_M = args.lookahead_mm / 1000.0
    config = load_config(CONFIG, ["task.sampler=kitchen1-offset-v4"] if args.offset else [])
    task = make_task(config)
    with closing(make_env(config, "kitchen1")) as env, args.out.open("x") as out:
        for mode, distance in modes.items():
            for seed in starts:
                packet = env.reset(seed)
                assumed = None if distance is None else AssumedT(packet, distance)
                if assumed is not None and mode.startswith(("left", "right")):
                    sign = 1 if mode.startswith("left") else -1
                    assumed.position[:2] += sign * 0.012 * np.array([np.cos(assumed.yaw), np.sin(assumed.yaw)])
                    if mode.endswith("turn"):
                        assumed.yaw += sign * 0.12
                for _ in range(125):
                    shown = packet if assumed is None else assumed.packet(packet)
                    packet = env.step(clip_policy_action(task.expert_action(shown)))
                pose = env.predicate_pose()
                metrics = {
                    k: float(v)
                    for k, v in task.metrics(pose).items()
                    if k in ("coverage", "position_error_m", "yaw_error_deg")
                }
                row = dict(mode=mode, seed=seed, success=int(task.success(pose)), **metrics)
                row["direction"] = packet["episode_start"]["direction"]
                print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
