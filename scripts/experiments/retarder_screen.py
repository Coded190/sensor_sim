"""Native retarder on the moving Kitchen1 T. Compare present, absent and repeated absent."""

import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
from scripts.experiments.verify_run import SensorReplay

from sensor_sim.config import load_config
from sensor_sim.envs.factory import make_env
from sensor_sim.sensors.measurements import _fit_map
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES
from sensor_sim.sensors.polarization import stokes_from_film
from sensor_sim.sensors.policy_inputs import polarization_input


def read(session, p, seed):
    session.begin_episode(seed)
    session.render.seed = seed
    rgb = session.render(p, camera="rgb")["rgb"]
    raw = stokes_from_film(session.render(p, camera="polarization")["stokes"], CHANNEL_NAMES)
    a = _fit_map(np.stack([raw[k] for k in ("s0", "s1", "s2")]))
    return rgb, a[0], polarization_input(a)[1:]


def run(out):
    for view in ("left", "right"):
        cfg = load_config(
            Path("configs/experiments/kitchen1-raised.yaml"),
            ["task.sampler=kitchen1-offset-v4", f"sensors.challenge=retarder-control-{view}"],
        )
        env = make_env(cfg, "kitchen1", backend="fake")
        replay = SensorReplay(cfg)
        s = replay.session
        try:
            for i in range(60000, 60032):
                p = s.view_packet(env.reset(i))
                blank = deepcopy(p)
                blank["mitsuba_snapshot"]["t_matrix"][2][3] = -4.0
                if i == 60000:
                    read(s, blank, i)
                rgb0, _, _ = read(s, blank, i)
                rgb, a, u = read(s, p, i)
                ref, b, v = read(s, blank, i)
                gap = np.linalg.norm(u - v, axis=0)
                assert np.isfinite(gap).all()
                print(
                    json.dumps(
                        dict(
                            seed=i,
                            view=view,
                            rgb=float(abs(rgb - ref).max()),
                            repeat=float(abs(rgb0 - ref).max()),
                            s0=float(abs(a - b).max()),
                            pixels=int((gap > 0.3).sum()),
                            peak=float(gap.max()),
                        )
                    ),
                    file=out,
                    flush=True,
                )
        finally:
            replay.close()
            env.close()


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        run(out)
