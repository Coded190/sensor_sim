"""Render frozen Isaac packets in four cells. Never start policy training."""

import argparse
import fcntl
import hashlib
import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np
from raised_bank import CONFIG, PRODUCTION_COUNTS, Replay, complete_quartet, digest, identity

from sensor_sim.config import load_config
from sensor_sim.envs.capture import capture_plan
from sensor_sim.envs.factory import make_sensor_session
from sensor_sim.envs.rollouts import _collect
from sensor_sim.envs.timing import CONTROL_TICKS
from sensor_sim.runs import RunLayout
from sensor_sim.scenes.provenance import require_provenance, scene_provenance
from sensor_sim.scenes.reduced import PAIRED
from sensor_sim.training.log import dataset_identity
from sensor_sim.utils.files import write_json


def audit(cfg, folder, seeds):
    path = folder / "collect_summary.json"
    summary = json.loads(path.read_text())
    require_provenance(scene_provenance(cfg, "kitchen1"), summary["provenance"], path, required=True)
    rows = json.loads((folder / "transitions.json").read_text())
    if (
        summary["dataset_sha256"] != dataset_identity(folder)["sha256"]
        or [e["seed"] for e in summary["episodes"]] != list(seeds)
        or (cfg.collect.require_success and not all(e["success"] for e in summary["episodes"]))
        or len(rows) != len(seeds) * 125
    ):
        raise ValueError("archive identity drift")
    for i, row in enumerate(rows):
        if (
            row["seed"] != seeds[i // 125]
            or row["physics_step"] != i % 125 * CONTROL_TICKS
            or row["next_physics_step"] - row["physics_step"] != CONTROL_TICKS
            or not row["view_matched"]
        ):
            raise ValueError("misaligned sample")
    trace = [
        [r[k] for k in ("seed", "state", "t_position", "t_yaw", "action", "label", "next_t_position", "next_t_yaw")]
        for r in rows
    ]
    with np.load(folder / "observations.npz") as archive:
        if set(archive.files) != set(capture_plan(cfg)["derived"]):
            raise ValueError("incomplete archive")
        for key in archive.files:
            x = archive[key]
            if len(x) != len(rows) or not np.isfinite(x).all():
                raise ValueError(key)
            if key == "physical_polarization" and not np.allclose(
                x[:, 0], np.minimum(1, np.hypot(x[:, 1], x[:, 2])), atol=1e-6
            ):
                raise ValueError("polarization channels")
    return dict(
        trace=hashlib.sha256(json.dumps(trace, allow_nan=False).encode()).hexdigest(),
        data=summary["dataset_sha256"],
        archive=digest(folder / "observations.npz"),
        frames=len(rows),
    )


def execute(bank, root, dev, screens=None):
    from raised_gate import screen_hashes

    frozen = json.loads((bank / "bank.json").read_text())
    if not dev and frozen.get("screens") != screen_hashes(screens):
        raise ValueError("screen drift")
    if frozen["identity"] != identity(dev):
        raise ValueError("bank mismatch")
    splits = (
        {"screen_dev": "train"}
        if dev
        else {"train_pool": "train", "probe_validation": "probe_validation", "probe_test": "heldout"}
    )
    plan = dict(
        bank=digest(bank / "bank.json"),
        driver=digest(Path(__file__)),
        collector=digest(Path("src/sensor_sim/envs/rollouts.py")),
        cells=list(PAIRED),
        splits=splits,
    )
    path = root / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("queue drift")
    write_json(path, plan, indent=2)
    report = {}
    for key, split in splits.items():
        spec = frozen["splits"][key]
        seeds = tuple(spec["kept"])
        if len(seeds) != {**PRODUCTION_COUNTS, "screen_dev": 2}[key]:
            raise ValueError("split size")
        if not dev:
            rows = {r["seed"]: r for r in spec["attempts"]}
            for i in range(0, len(seeds), 4):
                block = list(seeds[i : i + 4])
                if complete_quartet([rows[j] for j in block], training=split == "train") != block:
                    raise ValueError("invalid training quartet")
        reference = None
        for cell in PAIRED:
            start = time.monotonic()
            run = RunLayout(root / cell)
            args = [
                f"sensors.challenge={cell}",
                f"task.development_starts={str(dev).lower()}",
                f"collect.split={split}",
                f"collect.episodes={len(seeds)}",
                f"collect.require_success={str(split == 'train').lower()}",
            ]
            cfg = load_config(CONFIG, args)
            folder = getattr(run, "episodes" if split == "train" else split)("kitchen1")
            if not (folder / "collect_summary.json").exists():
                env = Replay(bank, spec["attempts"])
                with closing(make_sensor_session(cfg, "kitchen1", run=run, job=f"collect-{split}")) as session:
                    _collect(cfg, run, "kitchen1", env, session, frozen_seeds=seeds)
            record = audit(cfg, folder, seeds)
            if reference and record["trace"] != reference:
                raise ValueError("unpaired trajectory")
            reference = record["trace"]
            report[f"{cell}/{split}"] = record
            write_json(root / "progress.json", report, indent=2)
            print(f"event=audit cell={cell} split={split} seconds={time.monotonic() - start:.2f}", flush=True)
    write_json(root / "verified.json", report, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--screens", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.bank / "queue.lock").open("a") as lock, (args.root / "queue.lock").open("a") as dest:
        for file in (lock, dest):
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.bank, args.root, args.dev, args.screens)
