"""Compare the recorded ACT transfer and the independent sensor replay. Never fit a policy."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scripts.experiments.fidelity_replay import digest
from scripts.experiments.fidelity_stats import holm, noninferiority
from scripts.experiments.paired_act import paired

from sensor_sim.training.jobs import weights_hash
from sensor_sim.utils.files import write_json


def frontier(points):
    """Minimize cost and error. Retain tied labels."""
    if not np.isfinite(list(points.values())).all():
        raise ValueError("nonfinite")
    return [
        k for k, (c, e) in points.items() if not any(a <= c and b <= e and (a < c or b < e) for a, b in points.values())
    ]


def replay(root):
    manifest = json.loads((root / "manifest.json").read_text())
    data = {}
    times = {}
    total = 0
    for name in manifest["jobs"]:
        info = json.loads((root / (name + ".json")).read_text())
        path = root / (name + ".npz")
        if digest(path) != info["sha256"]:
            raise ValueError("output drift")
        total += info["seconds"]
        with np.load(path) as z:
            data[name] = z["images"]
        times[name] = info["ms"][1:]
    rows = {}
    for name in data:
        if not name.startswith("left-"):
            continue
        key = name[5:]
        pairs = [v + "-" + key for v in ("left", "right")]
        delta = np.stack([np.abs(data[n] - data[n.split("-")[0] + "-development"]) for n in pairs])
        mae = delta.mean((0, 1, 3, 4, 5))
        ms = np.ravel([times[n] for n in pairs])
        rows[key] = dict(
            rgb_mae=float(mae[0]),
            pol_mae=float(mae[1]),
            max_abs=float(delta.max()),
            median_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms, 95)),
        )
    return dict(
        seconds=total,
        cases=rows,
        frontier={
            m: frontier({k: (r["median_ms"], r[m]) for k, r in rows.items() if k != "repeat"})
            for m in ("rgb_mae", "pol_mae")
        },
    )


def align(rows, ids):
    index = {e["seed"]: e for e in rows}
    if len(index) != len(rows) or set(index) != set(ids):
        raise ValueError("missing or duplicated pair")
    return [index[i] for i in ids]


def compare(new, old, ids):
    result = paired(new, old, ids, shared=True, seed=17)
    result["noninferiority_sensitivity_pp"] = {str(m): result["interval"][0] > -m for m in (2.5, 5)}
    result["noninferiority"] = {str(m): noninferiority(new, old, ids, m) for m in (2.5, 5)}
    return result


def family(results, margin):
    """Holm across the named comparisons of one family at one margin. Exploratory unless preregistered."""
    return holm({name: r["noninferiority"][str(margin)]["p"] for name, r in results.items()}, alpha=0.025)


METRICS = ("success_pp", "coverage_pp", "position_mm", "yaw_deg", "sensor_ms")
IDS = range(70000, 70128)


def frozen(source, target, mode):
    """Paired deltas of 128/32 against 256/64 for the same frozen checkpoints."""
    values, hashes, failures = outcomes(source, target, mode)
    results = {}
    for j, k in enumerate(METRICS):
        a, b = values[:, :, 1, :, j], values[:, :, 0, :, j]
        r = (
            compare(a, b, IDS)
            if not j
            else {
                key: val
                for key, val in paired(a, b, IDS, shared=True, seed=17).items()
                if key in ("mean", "interval", "per_seed")
            }
        )
        results[k] = r
    return dict(weights=hashes, failures=failures, deltas=results)


def outcomes(source, target, mode):
    """Array (seed, view, [256/64, 128/32], start, metric) after every hash, layout and pose check."""
    ids = IDS
    cells = []
    hashes = {}
    failures = [Counter(), Counter()]
    for seed in range(3):
        for view in ("left", "right"):
            cell = Path(f"retarder-control-{view}")
            sub = Path("kitchen1/physical") / mode / "act"
            ck = source / cell / "checkpoints" / sub / f"seed{seed}" / "final"
            m = json.loads((ck / "metrics.json").read_text())
            sha = weights_hash(ck)
            if sha != m["weights_sha256"] or m["input_layout"] != 5:
                raise ValueError("weights/layout")
            hashes[f"{view}-{seed}"] = sha
            pair = []
            starts = None
            for i, (base, suffix, px, spp) in enumerate(
                ((source, "", 256, 64), (target, "-render_128px_32spp", 128, 32))
            ):
                path = base / cell / "eval" / sub / f"seed{seed}{suffix}.json"
                d = json.loads(path.read_text())
                prov = d["provenance"]
                t = prov["target"]
                settings = t["observations"]["settings"]
                if (
                    prov["source"] != m["provenance"]
                    or t["scene_sha256"] != prov["source"]["scene_sha256"]
                    or (settings["film_px"], settings["spp"]) != (px, spp)
                    or d["condition"] != mode
                    or d["study"]["train_seed"] != seed
                    or d["study"]["challenge"] != cell.name
                    or d["study"]["dropped"]
                    or d["study"]["modality_dropout"] != 0
                    or d["sensor_version"] != "physical"
                    or d["policy"] != "act"
                ):
                    raise ValueError(f"transfer mismatch {path}")
                rows = align(d["episodes"], ids)
                poses = [r["start"] for r in rows]
                if starts is not None and poses != starts:
                    raise ValueError("pose drift")
                starts = poses
                failures[i].update(r["outcome"] for r in rows if not r["success"])
                pair.append(
                    [
                        [
                            100 * r["success"],
                            100 * r["coverage"],
                            1000 * r["position_error_m"],
                            r["yaw_error_deg"],
                            1000 * np.median(r["sensor_seconds"]),
                        ]
                        for r in rows
                    ]
                )
            cells.append(pair)
    return np.array(cells).reshape(3, 2, 2, len(ids), 5), hashes, failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("pilot", "source", "target", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    summary = replay(args.pilot)
    print(summary, flush=True)
    transfer = {mode: frozen(args.source, args.target, mode) for mode in ("s0_rgb", "stokes")}
    success = {mode: t["deltas"]["success_pp"] for mode, t in transfer.items()}
    write_json(
        args.out,
        dict(replay=summary, transfer=transfer, holm_exploratory={str(m): family(success, m) for m in (2.5, 5)}),
        indent=2,
    )
