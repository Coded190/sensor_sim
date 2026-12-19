"""Paired sensor-only development screen. No training or qualification IDs."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from directional_screen import episode_data
from kitchen1_screen import geometry_range
from scipy.ndimage import binary_dilation, binary_erosion
from verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.paths import data_root
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.scenes.provenance import scene_provenance
from sensor_sim.sensors.measurements import grab_jobs

RECIPES = (("physical", 32), ("approximate", 32), ("approximate", 1))


def run(trace, folder):
    episodes = json.loads(trace.read_text())["episodes"]
    if [e["seed"] for e in episodes] != list(range(20000, 20032)) or any(
        e["start"]["version"] != "kitchen1-shared-v2" for e in episodes
    ):
        raise ValueError("expected shared development traces")
    folder.mkdir(exist_ok=False)
    tee = load_setup_tee(data_root(), "kitchen1")
    with (folder / "measurements.jsonl").open("x") as out:
        for version, spp in RECIPES:
            cfg = load_config(
                Path("configs/experiments/kitchen1-raised.yaml"),
                [
                    "task.development_starts=true",
                    "task.sampler=kitchen1-shared-v2",
                    f"sensors.spp={spp}",
                    f"policy.version={version}",
                ],
            )
            identity = scene_provenance(cfg, "kitchen1")
            identity.update(stack=version, trace=hashlib.sha256(trace.read_bytes()).hexdigest())
            token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            (folder / f"{version}-{spp}.json").write_text(json.dumps(identity))
            r = SensorReplay(cfg)
            try:
                s = r.session
                for e in episodes:
                    ep, spline, steps = episode_data(e)
                    for stage, step in enumerate(steps[:3]):
                        p = r.packet(ep, spline, step)
                        snap = s.view_packet(p)["mitsuba_snapshot"]
                        mask = np.isfinite(
                            geometry_range(
                                snap["wrist_camera"], snap["t_matrix"], tee["vertices"], tee["faces"], (128, 128)
                            )
                        )
                        inside = binary_erosion(mask, iterations=2)
                        ring = binary_dilation(mask, iterations=8) & ~binary_dilation(mask, iterations=2)
                        args = dict(versions=(version,), sensors=("rgb", "polarization"))
                        jobs = [(camera, n) for _, camera, n, _ in grab_jobs(p, spp=s.spp, **args)]
                        if not jobs or any(n != spp for _, n in jobs):
                            raise ValueError("sampling mismatch")
                        draws = []
                        times = []
                        for seed in [0, 100000]:
                            s.begin_episode(e["seed"] + seed)
                            s.render.seed = seed
                            t = time.perf_counter()
                            images = s.measure_pair(p, **args)[version]["policy"]["images"]
                            times.append((time.perf_counter() - t) * 1000)
                            draws.append(np.concatenate([images["rgb"], images["polarization"]]))
                        a, b = draws
                        if a.shape != (6, 128, 128) or not np.isfinite(draws).all():
                            raise ValueError("invalid sensor output")
                        name = f"{version}-{spp}-{e['seed']}-{stage}"
                        np.save(folder / name, a)
                        pol = a[4:]
                        gap = noise = None
                        if inside.any() and ring.any():
                            gap = float(np.linalg.norm(np.median(pol[:, inside], 1) - np.median(pol[:, ring], 1)))
                            noise = float(np.sqrt(np.mean((pol[:, inside] - b[4:, inside]) ** 2) / 2))
                        row = dict(
                            version=version,
                            spp=spp,
                            identity=token,
                            seed=e["seed"],
                            stage=stage,
                            step=step,
                            jobs=jobs,
                            ms=times,
                            inside=int(inside.sum()),
                            gap=gap,
                            noise=noise,
                            sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                        )
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
            finally:
                r.close()


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
