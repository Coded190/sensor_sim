"""Development gate for the reduced-contrast push task, with the production sensor session."""

import json
import sys
from pathlib import Path

import numpy as np
from directional_screen import episode_data
from kitchen1_screen import geometry_range
from raised_gate import screen_identity
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.paths import data_root
from sensor_sim.scenes.goal_outline import goal_outline
from sensor_sim.scenes.layout import load_setup_tee
from sensor_sim.scenes.placement import load_placement
from sensor_sim.scenes.reduced import PAIRED, WIDTH
from sensor_sim.sensors.measurements import _fit_map
from sensor_sim.sensors.policy_inputs import polarization_input


def screen(trace, output, starts=range(27000, 27128)):
    config = load_config(Path("configs/experiments/kitchen1-raised.yaml"))
    if trace:
        records = json.loads(trace.read_text())["episodes"]
        if [e["seed"] for e in records] != list(range(20000, 20032)):
            raise ValueError("expected development traces")
        if any(e["start"]["version"] != config.task.sampler for e in records):
            raise ValueError("sampler mismatch")
    else:
        from contextlib import closing

        from raised_gate import require_screen

        from sensor_sim.envs.factory import make_env
        from sensor_sim.sim.directional import SHARED

        if config.task.sampler != SHARED or config.task.development_starts:
            raise ValueError("reserved resets need shared production config")
        identities = {
            c: screen_identity(
                load_config(Path("configs/experiments/kitchen1-raised.yaml"), [f"sensors.challenge={c}"])
            )
            for c in PAIRED
        }
        # The 26000 block was opened by an earlier mount sweep. It only previews the miss rate.
        if starts.start != 26000:
            require_screen(output.with_name("paired-dev.jsonl"), resets=False, identities=identities)
        cfg = config
        records = []
        with closing(make_env(cfg, "kitchen1", backend="fake")) as env:
            for seed in starts:
                p = env.reset(seed)
                records.append(dict(seed=seed, packet=p, goal=p["goal"], goal_yaw=p["goal_yaw"]))
    tee = load_setup_tee(data_root(), "kitchen1")
    room = load_placement("kitchen1")
    with output.open("x") as out:
        for cell in PAIRED:
            cfg = load_config(Path("configs/experiments/kitchen1-raised.yaml"), [f"sensors.challenge={cell}"])
            identity = screen_identity(cfg)
            renderer = SensorReplay(cfg)
            try:
                session = renderer.session
                for e in records:
                    seed = e["seed"]
                    if trace:
                        ep, spline, steps = episode_data(e)
                        packets = [renderer.packet(ep, spline, step) for step in steps[:2]]
                    else:
                        packets = [e["packet"]]
                    outline = goal_outline(
                        dict(room, goal_position_m=e["goal"], goal_yaw_rad=e["goal_yaw"], outline_width_m=WIDTH), tee
                    )
                    for stage, p in enumerate(packets):
                        snap = session.view_packet(p)["mitsuba_snapshot"]
                        cam = snap["wrist_camera"]
                        session.begin_episode(seed)
                        session.render.seed = cfg.seed
                        m = session.measure_pair(p, versions=("physical",), sensors=("rgb", "polarization", "itof"))[
                            "physical"
                        ]
                        images = m["policy"]["images"]
                        raw = np.stack([m["polarization"]["stokes"][k] for k in ("s0", "s1", "s2")])
                        if not np.isfinite(raw).all() or not np.array_equal(
                            polarization_input(_fit_map(raw)), images["polarization"]
                        ):
                            raise ValueError("invalid Stokes reduction")
                        rgb = np.moveaxis(images["rgb"], 0, -1)
                        pol = np.moveaxis(images["polarization"][1:], 0, -1)
                        session.begin_episode(seed + 100000)
                        session.render.seed = 100000
                        measurement = session.measure_pair(
                            p, versions=("physical",), sensors=("rgb", "polarization", "itof")
                        )["physical"]
                        repeat = np.moveaxis(measurement["policy"]["images"]["polarization"][1:], 0, -1)
                        green = (rgb[:, :, 1] > 1.35 * np.maximum(rgb[:, :, 0], rgb[:, :, 2])) & (rgb[:, :, 1] > 0.1)
                        goal = np.isfinite(
                            geometry_range(cam, np.eye(4), outline["vertices"], outline["faces"], (128, 128))
                        )
                        mask = np.isfinite(
                            geometry_range(cam, snap["t_matrix"], tee["vertices"], tee["faces"], (128, 128))
                        )
                        inside = binary_erosion(mask, iterations=2)
                        ring = binary_dilation(mask, iterations=8) & ~binary_dilation(mask, iterations=2)
                        if not inside.any() or not ring.any():
                            print(
                                json.dumps(
                                    dict(
                                        cell=cell,
                                        identity=identity,
                                        seed=seed,
                                        stage=stage,
                                        goal_pixels=int(goal.sum()),
                                        goal_miss=int((distance_transform_edt(~green)[goal] > 1).sum()),
                                        inside=int(inside.sum()),
                                        contrast=None,
                                        gap=None,
                                        noise=None,
                                        failure="empty_region",
                                    )
                                ),
                                file=out,
                                flush=True,
                            )
                            continue
                        a, b = [np.median(rgb[r], 0) for r in (inside, ring)]
                        gap = np.linalg.norm(np.median(pol[inside], 0) - np.median(pol[ring], 0))
                        noise = np.sqrt(np.mean((pol - repeat)[inside] ** 2) / 2)
                        row = dict(
                            cell=cell,
                            identity=identity,
                            seed=seed,
                            stage=stage,
                            goal_pixels=int(goal.sum()),
                            goal_miss=int((distance_transform_edt(~green)[goal] > 1).sum()),
                            inside=int(inside.sum()),
                            contrast=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
                            gap=float(gap),
                            noise=float(noise),
                        )
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
            finally:
                renderer.close()


if __name__ == "__main__":
    if sys.argv[1] == "--preview":
        screen(None, Path(sys.argv[2]), range(26000, 26128))
    else:
        screen(None if sys.argv[1] == "--resets" else Path(sys.argv[1]), Path(sys.argv[2]))
