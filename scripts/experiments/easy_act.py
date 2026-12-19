"""Dry-run the historical easy RGB regression, or verify its three fresh fits and evaluations."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from sensor_sim.config import load_config
from sensor_sim.runs import RunLayout
from sensor_sim.training.jobs import verify_evaluation, verify_training

CONFIG = Path("configs/experiments/push-t-kitchen1-prelim.yaml")
OVERRIDES = ("collect.versions=[physical]", "collect.conditions=[s0_rgb]", "require_scene_provenance=true")
HISTORICAL = [17, 20, 19]


def command(root):
    overrides = [part for setting in OVERRIDES for part in ("--set", setting)]
    return [
        sys.executable,
        str(Path(__file__).with_name("grid.py")),
        "--config",
        str(CONFIG),
        "--run-dir",
        str(root),
        "--policies",
        "act",
        "--versions",
        "physical",
        "--conditions",
        "s0_rgb",
        "--studies",
        "seeds",
        "--stages",
        "collect,train,eval",
        "--stop-on-failure",
        *overrides,
    ]


def summarize(records):
    outcomes = []
    for seed, d in enumerate(records):
        rows = d["episodes"]
        if (
            d["study"]["train_seed"] != seed
            or d["study"]["demos"] != 50
            or d["condition"] != "s0_rgb"
            or d["sensor_version"] != "physical"
            or d["policy"] != "act"
            or d["eval_mode"] != "sync"
            or d["n_action_steps"] != 8
            or d["steps"] != 125
            or [r["seed"] for r in rows] != list(range(10000, 10030))
            or any(r["success"] not in (0, 1) or not r["view_matched"] for r in rows)
        ):
            raise ValueError("easy ACT protocol drift")
        outcomes.append([r["success"] for r in rows])
    if len(outcomes) != 3:
        raise ValueError("three training seeds required")
    # Resample starts together across the fixed training seeds.
    rates = np.mean(outcomes, axis=0) * 100
    draws = rates[np.random.default_rng(18).integers(30, size=(10000, 30))].mean(1)
    return dict(
        historical_per_seed=HISTORICAL,
        current_per_seed=list(map(sum, outcomes)),
        current_pct=float(rates.mean()),
        current_interval_pct=np.percentile(draws, [2.5, 97.5]).tolist(),
        descriptive_delta_pp=float(rates.mean() - 100 * sum(HISTORICAL) / 90),
    )


def seed_config(seed):
    # Grid leaves train.seed at its inherited default for the first fit.
    settings = [*OVERRIDES, "policy.condition=s0_rgb"]
    if seed:
        settings.append(f"train.seed={seed}")
    return load_config(CONFIG, settings)


def verify(root):
    run = RunLayout(root)
    records = []
    for seed in range(3):
        c = seed_config(seed)
        key = ("kitchen1", "physical", "s0_rgb", "act")
        folder = run.checkpoint(*key, c.checkpoint_key) / "final"
        verify_training(c, run, "kitchen1", folder, json.loads((folder / "metrics.json").read_text()))
        record = json.loads(run.eval_file(*key, c.eval_key).read_text())
        verify_evaluation(c, "kitchen1", folder, record)
        records.append(record)
    return summarize(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        subprocess.run(command(args.root) + ([] if args.execute else ["--dry-run"]), check=True)
    if args.verify or args.execute:
        print(json.dumps(verify(args.root), indent=2))
