"""Check framing at saved replan poses. Geometry only, without occlusion or rendering."""

import argparse
import json
from pathlib import Path

import numpy as np

from sensor_sim.paths import data_root
from sensor_sim.robots.franka.control import mitsuba_snapshot, panda_model
from sensor_sim.scenes.goal_outline import goal_outline
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.scenes.placement import load_placement
from sensor_sim.scenes.reduced import WIDTH, adjust
from sensor_sim.sim.base import room_pose
from sensor_sim.tasks.place_t.expert import pinch_world


def required_fov(camera, vertices):
    origin = np.asarray(camera["origin_m"])
    forward = camera["target_m"] - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera["up"])
    right /= np.linalg.norm(right)
    delta = vertices - origin
    depth = delta @ forward
    span = np.maximum(abs(delta @ right), abs(delta @ np.cross(right, forward)))
    return 2 * np.degrees(np.arctan2(span, depth))


def transform(points, xyz, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + xyz


def raised_camera(camera, lift):
    """Translate the lens upward in world coordinates, keeping its previous aim point."""
    cam = dict(camera)
    cam["origin_m"] = np.asarray(camera["origin_m"]) + [0, 0, lift]
    return cam


def analyze(root, arm, view):
    room = load_placement("kitchen1")
    base = room_pose(room)["base"]
    tee = load_setup_tee(data_root(), "kitchen1")
    outline = goal_outline(dict(room, goal_position_m=[0, 0, 0], goal_yaw_rad=0, outline_width_m=WIDTH), tee)[
        "vertices"
    ]
    model = panda_model()
    results = []
    for seed in range(3):
        folder = root / "runs" / arm / view
        sub = Path(f"kitchen1/physical/s0_rgb/act/seed{seed}")
        rows = json.loads((folder / "eval" / sub.with_suffix(".json")).read_text())["episodes"]
        with np.load(folder / "traces" / sub.with_suffix(".npz")) as z:
            if (
                not np.array_equal(z["seed"], np.arange(70000, 70128))
                or [r["seed"] for r in rows] != z["seed"].tolist()
            ):
                raise ValueError("unpaired")
            a = {
                key: z[key]
                for key in ("state", "pinch_m", "t_m", "t_yaw_rad", "goal_m", "goal_yaw_rad", "replan", "coverage")
            }
        for i, row in enumerate(rows):
            goal = transform(outline, [*a["goal_m"][i, :2], 0], a["goal_yaw_rad"][i])
            for j in np.flatnonzero(a["replan"][i]):
                xyz = a["t_m"][i, j]
                yaw = a["t_yaw_rad"][i, j]
                snap = mitsuba_snapshot(model, a["state"][i, j, :7], base, xyz, yaw)
                if np.linalg.norm(pinch_world(snap["hand_pose"]) - a["pinch_m"][i, j]) > 1e-5:
                    raise ValueError("hand drift")
                cam = adjust(snap["wrist_camera"], view)
                t = required_fov(cam, transform(tee["vertices"], xyz, yaw))
                g = required_fov(cam, goal)
                points = np.vstack([transform(tee["vertices"], xyz, yaw), goal])
                alternatives = [required_fov(raised_camera(cam, lift), points).max() for lift in (0.10, 0.20)]
                results.append(
                    [
                        128 * seed + i,
                        j,
                        row["success"],
                        a["coverage"][i, j],
                        t.max(),
                        g.max(),
                        cam["fov_deg"],
                        *alternatives,
                    ]
                )
    x = np.asarray(results)
    report = {}
    for name, mask in [("reset", x[:, 1] == 0), ("early", (x[:, 1] <= 40) & (x[:, 3] < 0.05)), ("all", x[:, 1] >= 0)]:
        y = x[mask]
        fov = y[:, 6]

        def count(bad, ids=y[:, 0]):
            return int(len(np.unique(ids[bad])))

        report[name] = dict(
            frames=len(y),
            t_clipped=count(y[:, 4] > fov),
            goal_clipped=count(y[:, 5] > fov),
            either_by_direction=[count((y[:, 4:6].max(1) > fov) & (y[:, 0] % 4 == k)) for k in range(4)],
            behind_camera=count(y[:, 4:6].max(1) >= 180),
            clipped_65deg_by_lift_cm={
                lift: count(v > 65) for lift, v in zip((0, 10, 20), (y[:, 4:6].max(1), y[:, 7], y[:, 8]), strict=True)
            },
            required_fov_p95_p99_deg=np.percentile(y[:, 4:6].max(1), [95, 99]).tolist(),
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            {
                arm + "-" + view: analyze(args.root, arm, view)
                for arm, view in [("original", "left"), ("original", "right"), ("long-ta4", "left")]
            },
            indent=2,
        )
    )
