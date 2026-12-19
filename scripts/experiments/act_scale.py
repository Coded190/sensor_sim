"""Plan nested demonstration counts and review learning on whole validation episodes."""

import argparse
import json
from pathlib import Path

import numpy as np


def next_quartets(bank, target):
    """Reserve the old expert-validation intervals and keep the existing training prefix."""
    splits = bank["splits"]
    old = splits["train_pool"]
    previous = old["kept"]
    if (len(previous), target) not in [(104, 208), (208, 416)]:
        raise ValueError("expand one stage at a time")
    exclude = set(range(62500, 62628)) | set(range(62700, 62828))
    if len(set(previous)) != len(previous) or exclude.intersection(previous):
        raise ValueError("invalid training prefix")
    for key in ("probe_validation", "probe_test"):
        if set(previous).intersection(splits[key]["kept"]):
            raise ValueError("split overlap")
        exclude.update(splits[key]["kept"])
    exclude.update(previous)
    exclude.update(r["seed"] for r in old["attempts"])
    candidates = [list(range(i, i + 4)) for i in range(62000, 63000, 4) if not exclude.intersection(range(i, i + 4))]
    return dict(prefix=previous, needed=target - len(previous), candidates=candidates)


def validate_run(root, seed, steps):
    from act_screen import check, layout
    from visible_t import study

    from sensor_sim.policies.factory import load_policy
    from sensor_sim.scenes import provenance
    from sensor_sim.training.log import dataset_identity
    from sensor_sim.training.probe import Probe
    from sensor_sim.training.trainer import _load_folder, _samples

    job = ("rgb", seed, 4, steps, "left")
    if not check(root, job, "fit"):
        raise ValueError("missing verified checkpoint")
    c, source, run, ck, _ = layout(root, *job)
    folder = run.probe_validation("kitchen1")
    if (
        dataset_identity(folder)["sha256"]
        != json.loads((source / "audit.json").read_text())["probe_validation"]["data"]
    ):
        raise ValueError("validation drift")
    with study(source.parent):
        path = folder / "collect_summary.json"
        provenance.require_provenance(
            provenance.scene_provenance(c, "kitchen1"), json.loads(path.read_text())["provenance"], path, required=True
        )
    rows, archive = _load_folder(folder, "kitchen1")
    ids = sorted({r["seed"] for r in rows})
    split = json.loads((ck / "metrics.json").read_text())["split"]
    if len(ids) != 8 or set(ids).intersection(split["training"] + split["validation"]):
        raise ValueError("validation overlap")
    p = load_policy(ck)
    with archive:
        data = p.episode_dataset(archive, _samples(p, rows), version="physical")
    return Probe("validation", data, rows, count=len(rows)).measure(p, sensitivity=False)


def decision(reports):
    def xy(r, phase):
        v = r[phase]["mae"]
        return (v["x_mm"] + v["y_mm"]) / 2

    differences = {phase: [xy(b, phase) - xy(a, phase) for a, b in reports] for phase in ("all", "approach", "push")}
    return dict(
        delta_mm=differences,
        consider_100k=len(reports) == 3
        and all(np.isfinite(row).all() and max(row) < 0 for row in differences.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--target", type=int, choices=(208, 416))
    a = parser.parse_args()
    if a.target:
        print(json.dumps(next_quartets(json.loads((a.root / "bank.json").read_text()), a.target)))
    else:
        rows = [[validate_run(a.root, seed, steps) for steps in (25000, 50000)] for seed in range(3)]
        print(json.dumps(dict(reports=rows, **decision(rows)), allow_nan=False))
