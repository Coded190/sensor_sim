"""Summarize six finished delay jobs. No inferential decision rule was registered."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from sensor_sim.utils.files import write_json

if __package__:
    from scripts.experiments.delay_outage import CONDITIONS, RECIPES, STARTS
    from scripts.experiments.rq1_analysis import DIRECTIONS, SEEDS, VIEWS
else:
    from delay_outage import CONDITIONS, RECIPES, STARTS
    from rq1_analysis import DIRECTIONS, SEEDS, VIEWS


def summarize(rows):
    return dict(
        n=len(rows),
        successes=sum(r["success"] for r in rows),
        success=mean(r["success"] for r in rows),
        coverage=mean(r["coverage"] for r in rows),
    )


def report(folder, weights):
    result = {}
    for view in VIEWS:
        cell = f"raised-plastic-{view}"
        for train in SEEDS:
            path = folder / f"{view}-seed{train}.jsonl"
            expected = {
                (recipe, name, start)
                for recipe in RECIPES
                for name, (_, pattern) in CONDITIONS.items()
                if recipe != "rgb" or pattern == "none"
                for start in STARTS
            }
            for line in path.read_text().splitlines():
                row = json.loads(line)
                recipe, name, start = row["recipe"], row["condition"], row["seed"]
                key = recipe, name, start
                if (
                    key not in expected
                    or row["cell"] != cell
                    or row["train_seed"] != train
                    or row["direction"] != DIRECTIONS[start % 4]
                    or row["weights"] != weights[cell, train, recipe]
                    or row["success"] not in (0, 1)
                    or not math.isfinite(row["coverage"])
                    or not 0 <= row["coverage"] <= 1
                ):
                    raise ValueError(f"bad or duplicate rollout {path} {key}")
                expected.remove(key)
                result.setdefault(f"{recipe}/{name}", []).append(row)
            if expected:
                raise ValueError(f"incomplete {path}")
    return {
        key: dict(
            overall=summarize(rows), by_seed=[summarize([r for r in rows if r["train_seed"] == s]) for s in SEEDS]
        )
        for key, rows in result.items()
    }


def checkpoint_hashes(root):
    from sensor_sim.training.jobs import weights_hash

    weights = {}
    for view in VIEWS:
        cell = f"raised-plastic-{view}"
        for train in SEEDS:
            for recipe, (condition, dropout) in RECIPES.items():
                key = f"seed{train}" + (f"-dropout{dropout}" if dropout else "")
                folder = root / cell / "checkpoints/kitchen1/physical" / condition / "act" / key / "final"
                value = weights_hash(folder)
                if value != json.loads((folder / "metrics.json").read_text())["weights_sha256"]:
                    raise ValueError(f"changed weights {folder}")
                weights[cell, train, recipe] = value
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(
        args.output, dict(descriptive=True, conditions=report(args.folder, checkpoint_hashes(args.runs))), indent=2
    )
