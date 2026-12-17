"""Keep paired capture off until the specified optical checks have passed."""

import hashlib
import json
import math
from pathlib import Path

from sensor_sim.scenes.reduced import PAIRED


def screen_identity(cfg):
    from sensor_sim.scenes.provenance import scene_provenance

    p = scene_provenance(cfg, "kitchen1")
    return dict(
        sampler=cfg.task.sampler,
        scene=p["scene_sha256"],
        observations=p["observations_sha256"],
        screen=hashlib.sha256(Path(__file__).with_name("raised_screen.py").read_bytes()).hexdigest(),
    )


def require_screen(path: Path, *, resets: bool, identities=None):
    starts = range(27000, 27128) if resets else range(20000, 20032)
    expected = {(cell, seed, stage) for cell in PAIRED for seed in starts for stage in range(1 if resets else 2)}
    failures = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (r["cell"], r["seed"], r["stage"])
        if key not in expected:
            raise ValueError(f"unexpected or duplicate frame {key}")
        if identities is not None and r.get("identity") != identities[r["cell"]]:
            raise ValueError(f"screen identity mismatch {key}")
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

    if folder is None:
        raise ValueError("production requires both paired screen files")
    from sensor_sim.config import load_config
    from sensor_sim.sim.directional import SHARED

    identities = {}
    for cell in PAIRED:
        cfg = load_config(Path("configs/experiments/kitchen1-raised.yaml"), [f"sensors.challenge={cell}"])
        if cfg.task.sampler != SHARED or cfg.task.development_starts:
            raise ValueError("production needs qualified shared resets")
        identities[cell] = screen_identity(cfg)
    result = {}
    for suffix in ("dev", "resets"):
        path = folder / f"paired-{suffix}.jsonl"
        require_screen(path, resets=suffix == "resets", identities=identities)
        result[suffix] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result
