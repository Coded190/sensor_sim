"""Keep paired capture off until the specified optical checks have passed."""

import json
import math
from pathlib import Path

from sensor_sim.scenes.reduced import PAIRED


def require_screen(path: Path, *, resets: bool):
    starts = range(27000, 27128) if resets else range(20000, 20032)
    expected = {(cell, seed, stage) for cell in PAIRED for seed in starts for stage in range(1 if resets else 2)}
    failures = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (r["cell"], r["seed"], r["stage"])
        if key not in expected:
            raise ValueError(f"unexpected or duplicate frame {key}")
        expected.remove(key)
        if (
            not all(
                r[k] is not None and math.isfinite(r[k]) and r[k] >= 0
                for k in ("inside", "goal_pixels", "goal_miss", "gap", "noise", "contrast")
            )
            or not r["inside"]
            or not r["goal_pixels"]
            or (not r["stage"] and r["goal_miss"])
            or ("plastic" in r["cell"] and r["gap"] <= 3 * r["noise"])
            or ("matte" in r["cell"] and (r["gap"] or r["noise"]))
        ):
            failures.append(key)
    if expected or failures:
        raise ValueError(f"screen rejected missing={len(expected)} failed={failures}")


def screen_hashes(folder):
    import hashlib

    if folder is None:
        raise ValueError("production requires both paired screen files")
    result = {}
    for suffix in ("dev", "resets"):
        path = folder / f"paired-{suffix}.jsonl"
        require_screen(path, resets=suffix == "resets")
        result[suffix] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result
