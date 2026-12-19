"""Count first-hit pixels on the live RGB camera at five stages per saved push."""

import json
import sys
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np
from scripts.experiments.fidelity_replay import STAGES, packets
from visible_t import apply_look, config

from sensor_sim.scenes.reduced import MOUNTS
from sensor_sim.sensors.mitsuba.backend import _BOUND
from sensor_sim.sensors.mitsuba.wrist import build_session
from sensor_sim.utils.files import write_json


def masks(scene):
    mi.set_variant("cuda_ad_rgb")
    sensor = scene.sensors()[0]
    i = dr.arange(mi.UInt32, 128 * 128)
    uv = mi.Point2f((i % 128 + 0.5) / 128, (i // 128 + 0.5) / 128)
    ray, _ = sensor.sample_ray(0, 0.5, uv, mi.Point2f(0.5))
    hit = scene.ray_intersect(ray)
    shapes = {s.id(): s for s in scene.shapes()}
    counts = {}
    for key in ("dyn_t_stem", "goal_outline"):
        counts[key] = int(np.sum(np.array(hit.instance == shapes[key])))
    return dict(**counts, grad_enabled=dr.grad_enabled(hit.t), fov=float(np.array(mi.traverse(sensor)["x_fov"]).item()))


def main(bank, out):
    spec = json.loads((bank / "bank.json").read_text())["splits"]["train_pool"]
    rows = {r["seed"]: r for r in spec["attempts"]}
    data = []
    for view, old in list(MOUNTS.items()):
        for lift, fov in [(0, old[-1]), (0.20, 65.0)]:
            MOUNTS[view] = (*old[:2], old[2] + lift, *old[3:5], fov)
            s = build_session(
                "kitchen1",
                spp=32,
                sensors=config(view, "sensors.max_depth=8").sensors,
                frames_dir=out.parent / "frames",
            )
            try:
                for j, seed in enumerate(spec["kept"][:8]):
                    apply_look(s.render, j)
                    s.begin_episode(seed)
                    for stage, p in zip(STAGES, packets(bank, rows[seed]), strict=True):
                        x = s.measure_pair(p, versions=("physical",), sensors=("rgb", "polarization"))["physical"][
                            "policy"
                        ]["images"]
                        if not all(np.isfinite(a).all() for a in x.values()):
                            raise ValueError("nonfinite")
                        r = masks(_BOUND[id(s.render.rgb_scene)][0])
                        if abs(r["fov"] - fov) > 0.001:
                            raise ValueError("fov")
                        data.append(dict(view=view, lift=lift, seed=seed, stage=stage, **r))
                        print(data[-1], flush=True)
            finally:
                s.close()
                MOUNTS[view] = old
    write_json(out, data, indent=2)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
