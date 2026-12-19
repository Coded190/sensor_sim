"""Visibility at archived pre-action poses, paired across camera mounts."""

import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from act_framing import load_placement, mitsuba_snapshot, panda_model, pinch_world, room_pose
from wrist_masks import _BOUND, MOUNTS, build_session, config, masks, write_json


def run(root, out):
    base = room_pose(load_placement("kitchen1"))["base"]
    model = panda_model()
    rows = []
    for name, cam in [("legacy", MOUNTS["left"]), ("wide", (-0.32, -0.08, 0.08, 0.045, 0.0, 72.0))]:
        with (
            patch.dict(MOUNTS, {"left": cam}),
            closing(
                build_session("kitchen1", spp=1, sensors=config("left").sensors, frames_dir=out.parent / "frames")
            ) as s,
        ):
            for train in range(3):
                with np.load(root / f"runs/long-ta4/left/traces/kitchen1/physical/s0_rgb/act/seed{train}.npz") as z:
                    a = {
                        key: z[key]
                        for key in (
                            "state",
                            "pinch_m",
                            "t_m",
                            "t_yaw_rad",
                            "goal_m",
                            "goal_yaw_rad",
                            "replan",
                            "coverage",
                            "seed",
                        )
                    }
                for i, seed in enumerate(a["seed"]):
                    for j in np.flatnonzero(a["replan"][i]):
                        if j > 40 or a["coverage"][i, j] >= 0.05:
                            continue
                        snap = mitsuba_snapshot(model, a["state"][i, j, :7], base, a["t_m"][i, j], a["t_yaw_rad"][i, j])
                        if np.linalg.norm(pinch_world(snap["hand_pose"]) - a["pinch_m"][i, j]) > 1e-5:
                            raise ValueError("hand drift")
                        packet = dict(
                            mitsuba_snapshot=snap,
                            goal=a["goal_m"][i],
                            goal_yaw=a["goal_yaw_rad"][i],
                            episode_start={},
                            physics_step=int(j) * 25,
                            snapshot_id=str(len(rows)),
                        )
                        s.render(s._mount(packet), camera="rgb")
                        record = masks(_BOUND[id(s.render.rgb_scene)][0])
                        if abs(record["fov"] - cam[-1]) > 0.001:
                            raise ValueError("camera drift")
                        rows.append(dict(mount=name, train=train, seed=int(seed), step=int(j), **record))
                write_json(out, rows)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
