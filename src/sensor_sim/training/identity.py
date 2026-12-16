"""Trajectory membership and compatibility for training and job reuse."""

import hashlib
import json
from itertools import groupby
from pathlib import Path

from sensor_sim.errors import ClosedLoopError

ACT_SEMANTICS = "act-masked-actions-v2"


def trajectory_ids(rows: list[dict]) -> list[int] | None:
    """Simulation seeds follow the trajectory across sensor rerenders and episode renumbering."""
    ids = []
    for _, group in groupby(rows, key=lambda row: row.get("episode", 0)):
        seeds = {row.get("seed") for row in group}
        if None in seeds:
            return None
        if len(seeds) != 1 or type(seed := seeds.pop()) is not int or seed in ids:
            raise ClosedLoopError("reason=invalid_trajectory_seeds")
        ids.append(seed)
    return ids


def split_identity(rows: list[dict], heldout: Path) -> dict:
    train = trajectory_ids(rows)
    path = heldout / "transitions.json"
    validation = trajectory_ids(json.loads(path.read_text())) if path.is_file() else []
    if path.is_file():
        if train is None or not validation:
            raise ClosedLoopError("reason=unverifiable_split")
        if set(train).intersection(validation):
            raise ClosedLoopError("reason=overlapping_trajectories")
    split = {"training": train, "validation": validation}
    return {
        **split,
        "status": "verified" if validation else "no_validation" if train else "unverifiable",
        "sha256": hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest(),
    }


def check_act_checkpoint(metrics: dict, path: Path) -> None:
    if metrics.get("training_semantics") != ACT_SEMANTICS:
        raise ClosedLoopError(f"reason=act_training_version_mismatch use a fresh run for {path}")
