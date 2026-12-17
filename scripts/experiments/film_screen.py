"""Counterfactual target presence, fixed camera, hand, goal and noise."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from scripts.experiments.verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.envs.factory import make_env
from sensor_sim.sensors.analyzer import noisy_film
from sensor_sim.sensors.film_control import encode, geometry_range
from sensor_sim.sensors.measurements import _fit_map
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES
from sensor_sim.sensors.polarization import stokes_from_film
from sensor_sim.sensors.policy_inputs import polarization_input


def run(out):
    for view in ("left", "right"):
        cfg = load_config(
            Path("configs/experiments/kitchen1-raised.yaml"),
            ["task.sampler=kitchen1-offset-v4", f"sensors.challenge=film-control-{view}"],
        )
        env = make_env(cfg, "kitchen1", backend="fake")
        replay = SensorReplay(cfg)
        s = replay.session
        try:
            for i in range(60000, 60032):
                packet = s.view_packet(env.reset(i))
                absent = deepcopy(packet)
                hidden = np.eye(4)
                hidden[:3, 3] = [-2.3, 0.084, -4]
                absent["mitsuba_snapshot"]["t_matrix"] = hidden.tolist()

                def capture(p, seed, s=s):
                    s.begin_episode(seed)
                    s.render.seed = seed
                    rgb = s.render(p, camera="rgb")["rgb"]
                    return rgb, s.render(p, camera="polarization")

                def stack(products):
                    raw = stokes_from_film(products["stokes"], CHANNEL_NAMES)
                    return _fit_map(np.stack([raw[k] for k in ("s0", "s1", "s2")]))

                snap = packet["mitsuba_snapshot"]
                camera = snap["wrist_camera"]
                tee = s.render.film_control
                truth = geometry_range(camera, snap["t_matrix"], tee["vertices"], tee["faces"], (128, 128))
                # Compare to the complete geometric silhouette, including occluded pixels.
                mask = np.isfinite(truth)
                if i == 60000:
                    capture(absent, i)  # warm up the compiled renderer
                repeated, _ = capture(absent, i)
                rgb, actual = capture(packet, i)
                ref, base = capture(absent, i)
                a, b = stack(actual), stack(base)
                # Exact paired comparison using one set of background paths.
                paired = encode(base, camera, snap["t_matrix"], tee)
                assert np.array_equal(paired["stokes"][..., :6], base["stokes"][..., :6])
                assert np.isfinite(rgb).all() and np.isfinite(a).all() and mask.any()
                scores = []
                for gain in [None, 1000, 10000, 100000]:
                    film = actual if gain is None else dict(actual, stokes=noisy_film(actual["stokes"], gain, i))
                    pred = polarization_input(stack(film))[0] > 0.3
                    scores.append(float(np.sum(mask & pred) / max(1, np.sum(mask | pred))))
                print(
                    json.dumps(
                        dict(
                            seed=i,
                            view=view,
                            repeat=float(abs(repeated - ref).max()),
                            rgb=float(abs(rgb - ref).max()),
                            s0=float(abs(a[0] - b[0]).max()),
                            shared_exact=True,
                            pixels=int(mask.sum()),
                            iou=scores,
                        )
                    ),
                    file=out,
                    flush=True,
                )
        finally:
            replay.close()
            env.close()


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as output:
        run(output)
