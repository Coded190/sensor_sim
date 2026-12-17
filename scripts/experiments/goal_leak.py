"""How far can a policy get that sees the goal and its own hand, but never the T?

    uv run python -m sensor_sim.cli.launch scripts/experiments/goal_leak.py OUT.jsonl

The sampler puts the T on the goal's stem axis, 100-125 mm behind the goal. The scripted expert runs here with the T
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
    args = parser.parse_args()
    config = load_config(CONFIG, [])
    task = make_task(config)
    with closing(make_env(config, "kitchen1")) as env, args.out.open("x") as out:
        for mode, distance in MODES.items():
            for seed in STARTS:
                packet = env.reset(seed)
                assumed = None if distance is None else AssumedT(packet, distance)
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
