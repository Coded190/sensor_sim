"""Exploratory comparisons. Pair within starts and resample shared quartets across fixed seeds."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from act_followup import MODES, cells, paths

from sensor_sim.tasks.place_t.task import COVERAGE_THRESHOLD
from sensor_sim.utils.files import write_json


def coverage_outcomes(rows, before):
    """Trace steps precede each action. Only the evaluation includes the terminal pose."""
    final = np.asarray([r["coverage"] for r in rows], float)
    success = np.asarray([r["success"] for r in rows])
    if before.ndim != 2 or len(before) != len(rows) or not before.shape[1]:
        raise ValueError("invalid trace")
    if not all(np.all((x >= 0) & (x <= 1)) for x in (before, final)):
        raise ValueError("invalid coverage")
    if not np.array_equal(final >= COVERAGE_THRESHOLD, success):
        raise ValueError("success drift")
    success = success.astype(bool)
    ever = success | (before.max(1) >= COVERAGE_THRESHOLD)
    return final, success, ever


def contrast(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if d.shape != (3, 128) or not np.isfinite(d).all():
        raise ValueError("expected 128 paired starts for each seed")
    groups = d.mean(0).reshape(32, 4).mean(1)
    draws = groups[np.random.default_rng(18).integers(32, size=(10000, 32))].mean(1)
    return dict(
        mean_pp=float(d.mean()), per_seed_pp=d.mean(1).tolist(), interval_pp=np.percentile(draws, [2.5, 97.5]).tolist()
    )


def report(root, stages):
    data = {}
    curves = {}
    starts = None
    means = {}
    breakdown = {}
    for stage in stages:
        if stage == "horizons":
            import visible_horizons

            plan = visible_horizons.cells()
            resolve = visible_horizons.paths
        else:
            plan = cells(stage)
            resolve = paths
        for cell in plan:
            arm, view, mode, seed, horizon = cell
            c, source, run, ck, path = resolve(root, cell)
            label = f"{arm}-{view}-{mode}-{horizon}"
            cases = [(label, path, horizon)]
            if arm == "frozen" and horizon == 4:
                cases.append((f"{arm}-{view}-{mode}-8", source / path.relative_to(run.root), 8))
            if arm != "frozen":
                rows = map(json.loads, (ck / "train_log.jsonl").read_text().splitlines())
                curves[f"{label}-{seed}"] = [
                    dict(step=r["step"], train=r["train"]["all"]["mae"], heldout=r["heldout"]["all"]["mae"])
                    for r in rows
                    if r["kind"] == "probe"
                ]
            for key, p, h in cases:
                d = json.loads(p.read_text())
                rows = d["episodes"]
                ids = [r["seed"] for r in rows]
                poses = [r["start"] for r in rows]
                if (
                    ids != list(range(70000, 70128))
                    or d["n_action_steps"] != h
                    or d["condition"] != mode
                    or d["study"]["train_seed"] != seed
                ):
                    raise ValueError(f"unpaired {p}")
                if starts is None:
                    starts = poses
                elif poses != starts:
                    raise ValueError(f"pose drift {p}")
                trace = p.parents[5] / "traces" / p.relative_to(p.parents[4]).with_suffix(".npz")
                with np.load(trace) as z:
                    if not np.array_equal(z["seed"], ids):
                        raise ValueError("trace order")
                    final, success, ever = coverage_outcomes(rows, z["coverage"])
                    values = np.stack(
                        [
                            100 * success,
                            100 * final,
                            100 * ever,
                            100 * (ever & ~success),
                            [1000 * r["position_error_m"] for r in rows],
                            [r["yaw_error_deg"] for r in rows],
                        ],
                        axis=-1,
                    )
                data.setdefault(key, []).append(values)
                summary = breakdown.setdefault(key, dict(failures=Counter(), per_seed={}, by_look={}))
                summary["failures"].update(r["outcome"] for r in rows if not r["success"])
                summary["per_seed"][seed] = dict(success=int(success.sum()), total=len(rows))
                if arm != "frozen":
                    meta = json.loads((source.parent / "study.json").read_text())
                    for r in rows:
                        look = meta["palette"][meta["looks"][str(r["seed"])]][0]
                        group = summary["by_look"].setdefault(look, dict(success=0, total=0))
                        group["total"] += 1
                        group["success"] += int(r["success"])
    if "primary" in stages:
        for mode in MODES:
            views = [data[f"original-{view}-{mode}-8"] for view in ("left", "right")]
            data[f"original-both-{mode}-8"] = np.mean(views, axis=0)
    for k, v in data.items():
        means[k] = dict(
            zip(
                ["success_pct", "coverage_pct", "reached_pct", "lost_pct", "position_mm", "yaw_deg"],
                np.mean(v, axis=(0, 1)).tolist(),
                strict=True,
            )
        )
    contrasts = {}

    def compare(a, b):
        if a in data and b in data:
            contrasts[a + " minus " + b] = contrast(np.array(data[a])[:, :, 0], np.array(data[b])[:, :, 0])

    for h in (2, 4):
        compare(f"long-left-s0_rgb-{h}", "long-left-s0_rgb-8")
    compare("long-left-s0_rgb-2", "long-left-s0_rgb-4")
    for mode in MODES:
        compare(f"frozen-left-{mode}-2", f"frozen-left-{mode}-4")
        for h in (2, 4):
            compare(f"frozen-left-{mode}-{h}", f"frozen-left-{mode}-8")
        compare(f"original-left-{mode}-8", "state-left-s0_rgb-8")
    for view in ("left", "right", "both"):
        compare(f"original-{view}-stokes-8", f"original-{view}-s0_rgb-8")
    for a, b in [
        ("original", "fixed"),
        ("withdraw52", "original"),
        ("withdraw104", "withdraw52"),
        ("long", "withdraw104"),
    ]:
        compare(a + "-left-s0_rgb-8", b + "-left-s0_rgb-8")
    write_json(
        root / "visible-results.json",
        dict(means=means, paired_success=contrasts, learning_curves=curves, breakdown=breakdown),
        indent=2,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stages", nargs="+", choices=("primary", "stopping", "fixed", "withdraw", "horizons"))
    a = p.parse_args()
    report(a.root, a.stages)
