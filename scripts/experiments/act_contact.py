"""Compare first approach and commands near peak coverage to expert demonstrations."""

import json
import sys
from pathlib import Path

import numpy as np

from sensor_sim.eval.evaluate import arrival
from sensor_sim.robots.franka.control import hand_pose, panda_model
from sensor_sim.scenes.placement import load_placement
from sensor_sim.sim.base import room_pose


def expert(folder):
    model = panda_model()
    base = np.array(room_pose(load_placement("kitchen1"))["base"])
    transitions = json.loads((folder / "transitions.json").read_text())
    episodes = json.loads((folder / "collect_summary.json").read_text())["episodes"]
    assert len(episodes) == 52 and len(transitions) == 52 * 125
    rows = []
    for i, e in enumerate(episodes):
        seq = transitions[i * 125 : (i + 1) * 125]
        assert e["success"]
        for k, r in enumerate(seq):
            hand = hand_pose(model, np.array(r["state"][:7]), base)
            point = arrival(dict(hand_pose=hand, t_position=r["t_position"], t_yaw=r["t_yaw"]), k)
            if point:
                rows.append(abs(point["lateral_m"]) * 1000)
                break
    assert len(rows) == 52
    return dict(
        n=len(rows),
        arrival_mm=np.percentile(rows, [25, 50, 75]).tolist(),
        coverage=float(np.mean([e["coverage"] for e in episodes])),
    )


def policy(root):
    rows = []
    for view in ["left", "right"]:
        base = root / f"raised-plastic-{view}"
        for seed in range(3):
            tail = f"kitchen1/physical/stokes/act/seed{seed}"
            episodes = json.loads((base / "eval" / f"{tail}.json").read_text())["episodes"]
            with np.load(base / "traces" / f"{tail}.npz") as trace:
                action, coverage, contact, ids = [trace[name] for name in ("action", "coverage", "contact_n", "seed")]
            for i, e in enumerate(episodes):
                assert ids[i] == e["seed"]
                hit = np.flatnonzero(coverage[i] >= 0.8)
                if not len(hit):
                    continue
                tick = int(hit[0])
                yaw = e["start"]["goal_yaw"]
                lead = action[i, tick : tick + 4, :2] @ np.array([np.sin(yaw), -np.cos(yaw)])
                rows.append(
                    dict(
                        outcome=e["outcome"],
                        tick=tick,
                        lead_mm=float(lead.mean() * 1000),
                        replan=tick % 8 == 0,
                        additional=int(np.count_nonzero(contact[i, tick + 1 :] > 1e-4)),
                    )
                )
    for k in sorted({r["outcome"] for r in rows}):
        data = [r for r in rows if r["outcome"] == k]
        yield (
            k,
            dict(
                n=len(data),
                replan=sum(r["replan"] for r in data),
                **{key: float(np.median([r[key] for r in data])) for key in ("lead_mm", "tick", "additional")},
            ),
        )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(
        json.dumps(
            dict(expert=expert(root / "raised-plastic-left/episodes/kitchen1"), act=dict(policy(root))), indent=2
        )
    )
