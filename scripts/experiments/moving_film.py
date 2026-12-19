"""Development replay on recorded four-direction pushes, including contact occlusion."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scripts.experiments.verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.envs.timing import CONTROL_TICKS
from sensor_sim.paths import data_root
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.sensors.film_control import geometry_range


def run(root, out):
    folder = root / "32/episodes/kitchen1"
    transitions = json.loads((folder / "transitions.json").read_text())
    starts = json.loads((folder / "collect_summary.json").read_text())["episodes"]
    tee = load_setup_tee(data_root(), "kitchen1")
    for cell in ("film-control", "retarder-control"):
        for view in ("left", "right"):
            cfg = load_config(
                Path("configs/experiments/kitchen1-raised.yaml"),
                [
                    f"sensors.challenge={cell}-{view}",
                    "sensors.analyzer_gain=10000",
                    "sensors.polarization_sensor=ideal",
                ],
            )
            r = SensorReplay(cfg)
            s = r.session
            try:
                for j, info in enumerate(starts):
                    rows = transitions[j * 125 : (j + 1) * 125]
                    assert [row["seed"] for row in rows] == [20000 + j] * 125
                    start = info["start"]
                    ep = dict(
                        goal_m=start["goal"],
                        goal_yaw_rad=start["goal_yaw"],
                        state=np.array([a["state"] for a in rows]),
                        t_m=np.array([a["t_position"] for a in rows]),
                        t_yaw_rad=np.array([a["t_yaw"] for a in rows]),
                    )
                    spline = CubicSpline(np.arange(len(rows)) * CONTROL_TICKS, ep["state"][:, :7])
                    touch = next(k for k, a in enumerate(rows) if a["hand_contact_n"] > 0.001)
                    s.begin_episode(info["seed"])
                    for stage, k in zip(
                        ["reset", "approach", "contact", "push", "finish"],
                        [0, touch // 2, touch, touch + 10, 124],
                        strict=True,
                    ):
                        p = r.packet(ep, spline, k)
                        snap = s.view_packet(p)["mitsuba_snapshot"]
                        ref = geometry_range(
                            snap["wrist_camera"], snap["t_matrix"], tee["vertices"], tee["faces"], (128, 128)
                        )
                        mask = np.isfinite(ref)
                        images = s.measure_pair(p, versions=("physical",), sensors=("rgb", "polarization"))["physical"][
                            "policy"
                        ]["images"]
                        assert all(np.isfinite(a).all() for a in images.values())
                        pol = images["polarization"]
                        from scipy.ndimage import binary_dilation

                        ring = binary_dilation(mask, iterations=6) & ~binary_dilation(mask, iterations=2)
                        gap = (
                            float(np.linalg.norm(np.median(pol[1:, mask], 1) - np.median(pol[1:, ring], 1)))
                            if mask.any() and ring.any()
                            else None
                        )
                        print(
                            json.dumps(
                                dict(
                                    cell=cell,
                                    view=view,
                                    seed=info["seed"],
                                    step=k,
                                    stage=stage,
                                    pixels=int(mask.sum()),
                                    gap=gap,
                                )
                            ),
                            file=out,
                            flush=True,
                        )
            finally:
                r.close()


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as out:
        run(Path(sys.argv[1]), out)
