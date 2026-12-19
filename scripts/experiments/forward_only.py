"""Compare repeated forward sensor products with and without gradient suspension."""

import json
import sys
from contextlib import closing, nullcontext
from pathlib import Path

import drjit as dr
import numpy as np
from scripts.experiments.fidelity_replay import packets
from visible_t import config

from sensor_sim.sensors.mitsuba.backend import _BOUND
from sensor_sim.sensors.mitsuba.wrist import build_session


def main(bank, out):
    row = json.loads((bank / "bank.json").read_text())["splits"]["train_pool"]["attempts"][0]
    frames = packets(bank, row)
    with closing(
        build_session("kitchen1", sensors=config("left").sensors, spp=32, frames_dir=out.parent / "frames")
    ) as s:

        def sequence(suspend):
            with dr.suspend_grad() if suspend else nullcontext():
                s.begin_episode(row["seed"])
                result = []
                for p in frames:
                    x = s.measure_pair(p, versions=("physical",), sensors=("rgb", "polarization"))["physical"][
                        "policy"
                    ]["images"]
                    result.append(np.stack([x["rgb"], x["polarization"]]))
                return np.stack(result)

        a = sequence(False)
        bound = [_BOUND[id(sc)][0] for sc in (s.render.rgb_scene, s.render.scene)]
        b = sequence(True)
        c = sequence(False)
        assert all(
            _BOUND[id(sc)][0] is obj for sc, obj in zip((s.render.rgb_scene, s.render.scene), bound, strict=True)
        )
        report = dict(
            repeat=np.max(abs(a - c), axis=(0, 2, 3, 4)).tolist(),
            suspended=np.max(abs(a - b), axis=(0, 2, 3, 4)).tolist(),
        )
        out.write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
