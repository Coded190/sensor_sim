"""Offline development diagnostic. Leave the registered optical gate unchanged."""

import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from directional_screen import episode_data
from kitchen1_screen import geometry_range
from scipy.ndimage import binary_dilation, binary_erosion
from verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.paths import data_root
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.sensors.measurements import _fit_map
from sensor_sim.sensors.policy_inputs import polarization_input


def probe(trace, folder):
    folder.mkdir()
    tee = load_setup_tee(data_root(), "kitchen1")
    record = json.loads(trace.read_text())["episodes"][26]
    assert record["seed"] == 20026
    ep, spline, steps = episode_data(record)
    cfg = load_config(Path("configs/experiments/kitchen1-raised.yaml"))
    renderer = SensorReplay(cfg)
    s = renderer.session
    try:
        for step in steps[:3]:
            packet = renderer.packet(ep, spline, step)
            snap = s.view_packet(packet)["mitsuba_snapshot"]
            faces = tee["faces"]
            depths = np.stack(
                [
                    geometry_range(
                        snap["wrist_camera"], snap["t_matrix"], tee["vertices"], faces[i : i + 2], (128, 128)
                    )
                    for i in range(0, len(faces), 2)
                ]
            )
            ref = depths.min(0)
            mask = np.isfinite(ref)
            inside = binary_erosion(mask, iterations=2)
            ring = binary_dilation(mask, iterations=8) & ~binary_dilation(mask, iterations=2)
            for hide in (False, True):
                p = deepcopy(packet)
                links = p["mitsuba_snapshot"]["link_matrices"]
                moved = []
                if hide:
                    for name, m in links.items():
                        if "finger" in name or "hand" in name:
                            m[2][3] -= 4
                            moved.append(name)
                    assert moved
                raw = []
                latency = []
                for j in range(12):
                    s.begin_episode(20026 + 100000 * j)
                    s.render.seed = 100000 * j
                    tic = time.perf_counter()
                    result = s.measure_pair(p, versions=("physical",), sensors=("rgb", "polarization", "itof"))[
                        "physical"
                    ]
                    raw.append(_fit_map(np.stack([result["polarization"]["stokes"][k] for k in ("s0", "s1", "s2")])))
                    latency.append(time.perf_counter() - tic)
                depth = result["itof"]["depth_m"].reshape(128, 2, 128, 2).mean((1, 3))
                pol = np.stack([polarization_input(a)[1:] for a in raw]).transpose(0, 2, 3, 1)
                visible = mask & (depth >= ref - 0.003)
                labels = depths.argmin(0)
                groups = {"gate": inside, "visible_gate": inside & visible, "ring": ring}
                for i in np.unique(labels[mask]):
                    groups[str(i)] = visible & (labels == i)
                for name, r in groups.items():
                    if not r.any():
                        continue
                    gaps = np.linalg.norm(np.median(pol[:, r], axis=1) - np.median(pol[:, ring], axis=1), axis=-1)
                    noise = np.sqrt(np.var(pol[:, r], axis=0, ddof=1).mean())
                    print(
                        json.dumps(
                            dict(
                                step=step,
                                hidden=moved,
                                region=name,
                                pixels=int(r.sum()),
                                occluded=int((mask & ~visible).sum()),
                                gap=float(gaps.mean()),
                                sd=float(noise),
                                first=float(gaps[0]),
                                pair_noise=float(np.sqrt(np.mean((pol[0, r] - pol[1, r]) ** 2) / 2)),
                            )
                        ),
                        flush=True,
                    )
                np.savez_compressed(
                    folder / f"{step}-{int(hide)}.npz",
                    raw=raw,
                    latency=latency,
                    labels=labels,
                    visible=visible,
                    inside=inside,
                    ring=ring,
                )
    finally:
        renderer.close()


if __name__ == "__main__":
    probe(Path(sys.argv[1]), Path(sys.argv[2]))
