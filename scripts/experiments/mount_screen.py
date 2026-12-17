"""Score wrist mounts on development frames only: opened resets, expert approach and contact.

    uv run python scripts/experiments/mount_screen.py TRACES.json OUT.jsonl --spp 32 --mount=-0.18,-0.12,0.06,0.04,-0.045,60

The registered score takes the median over the whole T silhouette. ``top`` scores the visible top face alone, because
sidewalls reflect the counter and carry almost no polarization. It is a diagnostic. ``raised_gate.py`` never reads it.
"""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
from directional_screen import episode_data
from kitchen1_screen import geometry_range
from scipy.ndimage import binary_dilation, binary_erosion
from verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.envs.factory import make_env
from sensor_sim.paths import data_root
from sensor_sim.scenes import reduced
from sensor_sim.scenes.goal_outline import goal_outline
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.scenes.placement import load_placement

CONFIG = Path("configs/experiments/kitchen1-raised.yaml")
OPENED = range(26000, 26128)  # used up by an earlier mount sweep, so development from now on
TOP_Z_M = 0.0055


def region_score(pol, repeat, region, ring):
    if not region.any() or not ring.any():
        return None
    gap = np.linalg.norm(np.median(pol[region], 0) - np.median(pol[ring], 0))
    noise = np.sqrt(np.mean((pol - repeat)[region] ** 2) / 2)
    return float(gap / noise) if noise else 0.0


def goal_in_view(camera, points, hidden):
    look = np.subtract(camera["target_m"], camera["origin_m"])
    look /= np.linalg.norm(look)
    right = np.cross(look, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    rel = np.asarray(points) - camera["origin_m"]
    depth = rel @ look
    limit = np.tan(np.radians(camera["fov_deg"] / 2)) * depth
    framed = (depth > 0) & (abs(rel @ right) < limit) & (abs(rel @ np.cross(right, look)) < limit)
    return float(framed.mean() * (1 - hidden))


def measure(session, packet, seed, render_seed):
    session.begin_episode(seed)
    session.render.seed = render_seed
    got = session.measure_pair(packet, versions=("physical",), sensors=("rgb", "polarization", "itof"))["physical"]
    images = got["policy"]["images"]
    depth = np.asarray(got["itof"]["depth_m"])
    depth = depth.reshape(128, depth.shape[0] // 128, 128, -1).mean((1, 3))
    return np.moveaxis(images["rgb"], 0, -1), np.moveaxis(images["polarization"][1:], 0, -1), depth


def frames(renderer, traces):
    cfg = load_config(CONFIG)
    with closing(make_env(cfg, "kitchen1", backend="fake")) as env:
        for seed in OPENED:
            p = env.reset(seed)
            yield "reset", seed, p, p["goal"], p["goal_yaw"]
    for e in json.loads(traces.read_text())["episodes"]:
        ep, spline, steps = episode_data(e)
        for name, step in zip(("reset", "approach", "contact", "push", "end"), steps, strict=True):
            yield name, e["seed"], renderer.packet(ep, spline, step), e["goal"], e["goal_yaw"]


def run(traces, out, mounts, spp):
    tee = load_setup_tee(data_root(), "kitchen1")
    vertices = np.asarray(tee["vertices"])
    top_faces = [f for f in tee["faces"] if (vertices[list(f)][:, 2] > TOP_Z_M).all()]
    room = load_placement("kitchen1")
    with out.open("x") as file:
        for mount in mounts:
            reduced.MOUNTS["left"] = mount
            # The renderer fixes the field of view when it builds the scene, so each mount needs its own.
            renderer = SensorReplay(
                load_config(CONFIG, ["sensors.challenge=raised-plastic-left", f"sensors.spp={spp}"])
            )
            rows = []
            for stage, seed, packet, goal, goal_yaw in frames(renderer, traces):
                snap = renderer.session.view_packet(packet)["mitsuba_snapshot"]
                cam = snap["wrist_camera"]
                rgb, pol, depth = measure(renderer.session, packet, seed, 0)
                _, repeat, _ = measure(renderer.session, packet, seed + 100000, 100000)
                near = geometry_range(cam, snap["t_matrix"], vertices, tee["faces"], (128, 128))
                mask = np.isfinite(near)
                ring = binary_dilation(mask, iterations=8) & ~binary_dilation(mask, iterations=2)
                top = geometry_range(cam, snap["t_matrix"], vertices, top_faces, (128, 128)) <= near + 1e-6
                top &= mask & (depth >= near - 0.004)
                outline = goal_outline(
                    dict(room, goal_position_m=goal, goal_yaw_rad=goal_yaw, outline_width_m=reduced.WIDTH), tee
                )
                drawn = np.isfinite(geometry_range(cam, np.eye(4), outline["vertices"], outline["faces"], (128, 128)))
                green = (rgb[..., 1] > 1.35 * np.maximum(rgb[..., 0], rgb[..., 2])) & (rgb[..., 1] > 0.1)
                hidden = 1.0 if not drawn.any() else float((drawn & ~binary_dilation(green)).sum() / drawn.sum())
                inside = binary_erosion(mask, iterations=2)
                contrast = None
                if inside.any():
                    a, b = np.median(rgb[inside], 0), np.median(rgb[ring], 0)
                    contrast = float(np.linalg.norm(a - b) / np.linalg.norm(b))
                row = dict(
                    mount=mount,
                    spp=spp,
                    stage=stage,
                    seed=seed,
                    inside=int(inside.sum()),
                    registered=region_score(pol, repeat, inside, ring),
                    top=region_score(pol, repeat, binary_erosion(top), ring),
                    goal=goal_in_view(cam, outline["vertices"], hidden),
                    contrast=contrast,
                )
                rows.append(row)
                print(json.dumps(row), file=file, flush=True)
            renderer.close()
            report(mount, spp, rows)


def report(mount, spp, rows):
    print("MOUNT", *mount, "spp", spp, flush=True)
    for stage in dict.fromkeys(r["stage"] for r in rows):
        got = [r for r in rows if r["stage"] == stage]
        scores = {k: np.array([r[k] or 0 for r in got]) for k in ("registered", "top")}
        print(
            f"  {stage:9}n {len(got)}",
            *[f"| {k} pass {(v > 3).sum()} min {v.min():.2f} median {np.median(v):.2f}" for k, v in scores.items()],
            f"| goal seen min {min(r['goal'] for r in got):.2f} median {np.median([r['goal'] for r in got]):.2f}",
            f"| RGB contrast median {np.median([r['contrast'] or 0 for r in got]):.3f}",
            f"| pixels min {min(r['inside'] for r in got)}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--mount", action="append", required=True)
    args = parser.parse_args()
    run(args.traces, args.out, [tuple(map(float, m.split(","))) for m in args.mount], args.spp)
