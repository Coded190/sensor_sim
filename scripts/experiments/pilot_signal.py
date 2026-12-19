"""Measure the sensor cue on the exact observations used by each RQ2 fit."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from sensor_sim.paths import data_root
from sensor_sim.robots.franka.control import mitsuba_snapshot, panda_model
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.scenes.placement import load_placement
from sensor_sim.scenes.reduced import adjust
from sensor_sim.sensors.film_control import geometry_range
from sensor_sim.sim.base import room_pose


def run(root):
    model = panda_model()
    base = np.asarray(room_pose(load_placement("kitchen1"))["base"])
    tee = load_setup_tee(data_root(), "kitchen1")
    for spp, stack in [(32, "physical"), (32, "approximate"), (1, "approximate")]:
        folder = root / str(spp) / "episodes/kitchen1"
        rows = json.loads((folder / "transitions.json").read_text())
        with np.load(folder / "observations.npz") as z:
            pol = z[stack + "_polarization"]
            rgb = z[stack + "_rgb"]
        for j in range(4):
            episode = rows[j * 125 : (j + 1) * 125]
            touch = next(k for k, r in enumerate(episode) if r["hand_contact_n"] > 0.001)
            for step in [0, touch // 2, touch]:
                i = j * 125 + step
                r = rows[i]
                snap = mitsuba_snapshot(model, np.array(r["state"][:7]), base, np.array(r["t_position"]), r["t_yaw"])
                cam = adjust(snap["wrist_camera"], "left")
                mask = np.isfinite(geometry_range(cam, snap["t_matrix"], tee["vertices"], tee["faces"], (128, 128)))
                inside = binary_erosion(mask, iterations=2)
                ring = binary_dilation(mask, iterations=8) & ~binary_dilation(mask, iterations=2)

                def contrast(data, inside=inside, ring=ring):
                    if not inside.any() or not ring.any():
                        return None
                    return float(np.linalg.norm(np.median(data[:, inside], 1) - np.median(data[:, ring], 1)))

                yield dict(
                    seed=r["seed"],
                    spp=spp,
                    stack=stack,
                    step=step,
                    pixels=int(inside.sum()),
                    gap=contrast(pol[i, 1:].astype(float)),
                    rgb=contrast(rgb[i].astype(float)),
                )


if __name__ == "__main__":
    print(json.dumps(list(run(Path(sys.argv[1]))), indent=2))
