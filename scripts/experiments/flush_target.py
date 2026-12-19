"""Controlled two-location polarization task on pre-contact wrist replays."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from directional_screen import capture, configure, episode_data
from verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.scenes.reduced import oblique
from sensor_sim.sensors.polarization import camera_rays

CENTERS = (-2.335, -2.265)
Y = 0.084
Z = 0.002889


def tiles():
    xs = [-2.54, *[x + d for x in CENTERS for d in (-0.02, 0.02)], -2.01]
    ys = [-0.26, Y - 0.02, Y + 0.02, 0.46]
    for i, (a, b) in enumerate(zip(xs, xs[1:], strict=False)):
        for j, (c, d) in enumerate(zip(ys, ys[1:], strict=False)):
            site = (i - 1) // 2 if j == 1 and i in (1, 3) else None
            yield site, [(a + b) / 2, (c + d) / 2, Z], [(b - a) / 2, (d - c) / 2, 1]


def install(wrist, label):
    import mitsuba as mi

    configure(wrist, "matte")
    transform = mi.ScalarTransform4f
    for scene in (wrist.scene, wrist.rgb_scene, wrist.rgb_scene_right, wrist.rgb_scene_approximate):
        for i, (site, center, scale) in enumerate(tiles()):
            angle = 90.0 if site == label else 0.0
            scene[f"sheet{i}"] = dict(
                type="rectangle",
                to_world=transform.translate(center) @ transform.scale(scale),
                bsdf=dict(type="polarizer", theta=angle),
            )


def masks(camera):
    rays = camera_rays(camera, 128, 128)[0]
    origin = np.array(camera["origin_m"])
    plane = origin + rays * ((Z - origin[2]) / rays[:, :, 2:3])
    return np.stack([(abs(plane[:, :, 0] - x) < 0.016) & (abs(plane[:, :, 1] - Y) < 0.016) for x in CENTERS])


def run(args):
    cfg = load_config(Path("configs/experiments/kitchen1-directional.yaml"))
    if args.trace:
        records = json.loads(args.trace.read_text())["episodes"]
        if [e["seed"] for e in records] != list(range(20000, 20032)):
            raise ValueError("expected development traces")
    else:
        from sensor_sim.envs.factory import make_env

        env = make_env(cfg, "kitchen1", backend="fake")
        try:
            records = [dict(seed=i, packet=env.reset(i)) for i in range(25000, 25128)]
        finally:
            env.close()
    args.output.mkdir(exist_ok=False)
    for label in (0, 1, -1):
        renderer = SensorReplay(cfg)
        try:
            install(renderer.session.render, label)
            for e in records:
                if args.trace:
                    ep, spline, steps = episode_data(e)
                    packets = [renderer.packet(ep, spline, step) for step in steps[:2]]
                else:
                    packets = [e["packet"]]
                for view in ("nominal", "oblique"):
                    for stage, packet in enumerate(packets):
                        p = deepcopy(packet)
                        snapshot = p["mitsuba_snapshot"]
                        t = np.array(snapshot["t_matrix"])
                        t[2, 3] -= 4
                        snapshot["t_matrix"] = t.tolist()
                        cam = snapshot["wrist_camera"]
                        if view == "oblique":
                            cam = snapshot["wrist_camera"] = oblique(cam)
                        seed = e["seed"]
                        rgb, pol, _, s0 = capture(renderer, p, seed)
                        rgb2, pol2, *_ = capture(renderer, p, seed + 100000)
                        name = f"{seed}-{view}-{stage}-{label}"
                        np.savez_compressed(
                            args.output / f"{name}.npz", rgb=rgb, pol=pol, rgb2=rgb2, pol2=pol2, s0=s0, roi=masks(cam)
                        )
                        print(name, flush=True)
        finally:
            renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
