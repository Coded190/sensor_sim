"""Evaluate the longer visible RGB fits with more frequent decisions, one Isaac process per cell."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import act_followup as act
from act_followup import RunLayout, file_hash, link, write_json

from sensor_sim.training.jobs import weights_hash

base_paths = act.paths


def paths(root, cell):
    cfg, source, trained, ck, path = base_paths(root, cell)
    h = cell[-1]
    if h == 8:
        return cfg, source, trained, ck, path
    run = RunLayout(root / "runs" / f"long-ta{h}" / "left")
    return cfg, source, run, ck, run.root / path.relative_to(trained.root)


def cells():
    for h in (4, 2):
        for seed in range(3):
            yield ("long", "left", "s0_rgb", seed, h)


def run(root, worker):
    plan = list(cells())
    if worker is not None:
        cell = plan[worker]
        _, _, run, _, _ = paths(root, cell)
        run.root.mkdir(parents=True, exist_ok=True)
        link(run.root / "checkpoints", root / "runs/long/left/checkpoints")
        with patch.object(act, "paths", paths):
            act.worker(root, cell, "eval")
        return
    with (root / "horizons.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        act.verify_data(root, "withdraw")
        config = dict(
            driver=file_hash(Path(__file__)),
            base=file_hash(Path(act.__file__)),
            code=act.code_hash(),
            cells=list(map(list, plan)),
            weights=[weights_hash(paths(root, c)[3]) for c in plan],
        )
        pin = root / "horizons-plan.json"
        if pin.exists() and json.loads(pin.read_text()) != config:
            raise ValueError("horizon plan mismatch")
        write_json(pin, config)
        for i, cell in enumerate(plan):
            path = paths(root, cell)[-1]
            stamp = path.with_suffix(".eval.ok")
            if not stamp.exists():
                with (root / f"horizon-{i}.log").open("a") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "sensor_sim.cli.launch",
                            str(Path(__file__).resolve()),
                            str(root),
                            "--worker",
                            str(i),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=(lock.fileno(),),
                        check=True,
                    )
            row = json.loads(stamp.read_text())
            if row != dict(cell=list(cell), weights=config["weights"][i], output=file_hash(path)):
                raise ValueError("horizon output mismatch")
            print("verified", cell, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--worker", type=int, choices=range(6))
    args = parser.parse_args()
    try:
        run(args.root.resolve(), args.worker)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
