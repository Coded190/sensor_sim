"""Apply the registered RQ1 comparison to the finished evaluations of one material.

    uv run python scripts/experiments/rq1_analysis.py PLAN/dry-run.json ROOT --material plastic --output FILE

All thirty evaluations must exist and match the plan. Otherwise nothing is reported, so there is no partial look.
``primary`` decides the study. Everything under ``secondary`` is descriptive and has no correction for multiplicity.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from sensor_sim.utils.files import write_json

if __package__:
    from scripts.experiments.paired_act import compare, paired
else:
    from paired_act import compare, paired

ROLES = {
    "rgb": ("s0_rgb", 0.0, []),
    "intact": ("stokes", 0.0, []),
    "dropout": ("stokes", 0.3, []),
    "missing": ("stokes", 0.0, ["polarization"]),
    "dropout_missing": ("stokes", 0.3, ["polarization"]),
}
VIEWS = ("left", "right")
SEEDS = (0, 1, 2)
DIRECTIONS = ("away", "right", "toward", "left")
# Metric and the sign that makes a larger value better.
METRICS = {"success": 1, "coverage": 1, "position_error_m": -1, "yaw_error_deg": -1}


def settings(job):
    """The overrides of a plan job as a dictionary."""
    return dict(item.split("=", 1) for item in job["overrides"])


def pick(jobs, cell, seed, role):
    condition, dropout, dropped = ROLES[role]
    found = []
    for job in jobs:
        if job["stage"] != "eval" or job["cell"] != cell:
            continue
        s = settings(job)
        if (
            s["train.seed"] == str(seed)
            and s["policy.condition"] == condition
            and float(s["policy.options.modality_dropout"]) == dropout
            and json.loads(s["eval.drop_sensors"]) == dropped
        ):
            found.append(job)
    if len(found) != 1:
        raise ValueError(f"expected one job cell={cell} seed={seed} role={role} found={len(found)}")
    return found[0]


def check(record, plan, cell, seed, role):
    """Refuse a record that is not the planned evaluation."""
    condition, dropout, dropped = ROLES[role]
    study = record["study"]
    episodes = record["episodes"]
    wrong = [
        name
        for name, ok in (
            ("starts", [e["seed"] for e in episodes] == plan["eval_ids"]),
            (
                "directions",
                [e["start"]["direction"] for e in episodes] == [DIRECTIONS[i % 4] for i in plan["eval_ids"]],
            ),
            ("condition", record["condition"] == condition),
            ("version", record["sensor_version"] == "physical"),
            ("policy", record["policy"] == "act"),
            ("seed", study["train_seed"] == seed),
            ("demos", study["demos"] == plan["config"]["collect"]["episodes"]),
            ("dropout", study["modality_dropout"] == dropout),
            ("dropped", study["dropped"] == dropped),
            ("challenge", study["challenge"] == cell),
            ("steps", record["steps"] == plan["config"]["eval"]["steps"]),
            ("mode", record["eval_mode"] == "sync"),
            ("plan", bool(record.get("plan"))),
            *(
                (f"{side}_{key}", record["provenance"][side][key] == value)
                for side in ("source", "target")
                for key, value in plan["cells"][cell].items()
            ),
        )
        if not ok
    ]
    if wrong:
        raise ValueError(f"evaluation mismatch cell={cell} seed={seed} role={role} fields={wrong}")


def load(plan, root, material):
    """Arrays of shape (seed, view, start) for each role and metric."""
    jobs = {
        (role, seed, view): pick(plan["jobs"], f"raised-{material}-{view}", seed, role)
        for role in ROLES
        for seed in SEEDS
        for view in VIEWS
    }
    absent = [job["output"] for job in jobs.values() if not (root / job["output"]).is_file()]
    if absent:
        raise ValueError(f"incomplete: {len(absent)} of {len(jobs)} evaluations are absent")
    size = (len(SEEDS), len(VIEWS), len(plan["eval_ids"]))
    arrays = {role: {m: np.full(size, np.nan) for m in METRICS} for role in ROLES}
    outcomes = {role: {} for role in ROLES}
    for (role, seed, view), job in jobs.items():
        record = json.loads((root / job["output"]).read_text())
        check(record, plan, job["cell"], seed, role)
        at = (SEEDS.index(seed), VIEWS.index(view))
        for metric in METRICS:
            arrays[role][metric][at] = [e[metric] for e in record["episodes"]]
        for e in record["episodes"]:
            outcomes[role][e["outcome"]] = outcomes[role].get(e["outcome"], 0) + 1
    return arrays, outcomes


def restore_splits(record):
    """Restore tuple-valued sampler ranges after JSON decoding for the live verifier."""
    for side in ("source", "target"):
        splits = record["provenance"][side]["scene"]["sampler"]["splits"]
        for key, bounds in splits.items():
            if not isinstance(bounds, list) or len(bounds) != 2 or any(type(x) is not int for x in bounds):
                raise ValueError(f"invalid sampler range {key}")
            splits[key] = tuple(bounds)


def verify(plan, root, material):
    """Recompute every plan hash from the weights, scene and code on disk."""
    from rq1_queue import CONFIG

    from sensor_sim.config import load_config
    from sensor_sim.training.jobs import verify_evaluation

    for role in ROLES:
        for seed in SEEDS:
            for view in VIEWS:
                job = pick(plan["jobs"], f"raised-{material}-{view}", seed, role)
                record = json.loads((root / job["output"]).read_text())
                config = load_config(CONFIG, job["overrides"])
                restore_splits(record)
                verify_evaluation(config, "kitchen1", root / job["checkpoint"] / "final", record)


def analyse(arrays, outcomes, starts) -> dict[str, Any]:
    success = {role: arrays[role]["success"] for role in ROLES}
    tests = compare(success, starts, shared=True)
    direction = np.asarray(starts) % 4
    better = {}
    for metric, sign in METRICS.items():
        if metric != "success":
            a, b = (sign * arrays[role][metric] for role in ("intact", "rgb"))
            better[metric] = {k: v for k, v in paired(a, b, starts, shared=True).items() if k != "gain"}
    return dict(
        primary=tests["primary"],
        registered={k: v for k, v in tests.items() if k != "primary"},
        secondary=dict(
            success_by_seed_view={
                role: {view: a[:, i].mean(1).tolist() for i, view in enumerate(VIEWS)} for role, a in success.items()
            },
            success_by_direction={
                role: {d: float(a[..., direction == i].mean()) for i, d in enumerate(DIRECTIONS)}
                for role, a in success.items()
            },
            gain_by_view={
                view: float((success["intact"] - success["rgb"])[:, i].mean()) for i, view in enumerate(VIEWS)
            },
            medians={role: {m: float(np.median(a)) for m, a in arrays[role].items()} for role in ROLES},
            intact_minus_rgb_larger_is_better=better,
            outcomes=outcomes,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--material", choices=("plastic", "matte"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    arrays, outcomes = load(plan, args.root, args.material)
    verify(plan, args.root, args.material)
    result = dict(material=args.material, starts=len(plan["eval_ids"]), **analyse(arrays, outcomes, plan["eval_ids"]))
    write_json(args.output, result, indent=2)
    print(json.dumps(result["primary"], indent=2))
