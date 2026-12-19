"""Single-GPU, measurement-only Kitchen1 replay. Dry run unless --execute is supplied."""

import argparse
import fcntl
import gzip
import hashlib
import json
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from sensor_sim import presets
from sensor_sim.config import load_config, to_dict
from sensor_sim.registry import load_registry, registry_root, validate
from sensor_sim.scenes.provenance import scene_provenance
from sensor_sim.utils.files import atomic_path, write_json

CONFIG = Path("configs/experiments/kitchen1-control.yaml")
RULES = registry_root() / "parameter_constraints.yaml"
STAGES = ("reset", "approach", "contact", "push", "finish")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve(value, registry, rules):
    """Shared preset rules: src/sensor_sim/presets.py."""
    return presets.resolve(value, registry, rules)


def config(view, case):
    return load_config(
        CONFIG, [f"sensors.challenge=raised-plastic-{view}", "sensors.save_stokes=false", *presets.overrides(case)]
    )


def decode(d):
    return np.asarray(d["array"], dtype=d["dtype"]) if set(d) == {"array", "dtype"} else d


def packets(bank, row):
    path = bank / f"{row['seed']}.json.gz"
    if digest(path) != row["sha256"]:
        raise ValueError("trace drift")
    with gzip.open(path, "rt") as f:
        seq = json.load(f, object_hook=decode)["packets"]
    if seq[0]["episode_start"]["seed"] != row["seed"]:
        raise ValueError("seed drift")
    touch = next(i for i, p in enumerate(seq) if p.get("step_tee_force_n", 0) > 0.001)
    return [seq[i] for i in (0, touch // 2, touch, touch + 10, 124)]


def measure(cfg, case, starts, out):
    """Render every packet. After the first one, read back the loaded settings and stop on any mismatch."""
    from sensor_sim.sensors.mitsuba.readback import effective, mismatches
    from sensor_sim.sensors.mitsuba.wrist import build_session

    px, spp, v, _ = case
    s = build_session("kitchen1", spp=spp, sensors=cfg.sensors, frames_dir=out / "frames")
    try:
        times = []
        images = []
        state = None
        for seed, states in starts.items():
            s.begin_episode(seed)
            for p in states:
                t = time.perf_counter()
                result = s.measure_pair(p, versions=(v,), sensors=("rgb", "polarization"))
                times.append((time.perf_counter() - t) * 1000)
                batch = result[v]["policy"]["images"]
                images.append(np.stack([batch[k] for k in ("rgb", "polarization")]))
                if state is None:
                    state = effective(s)
                    if errors := mismatches(state, cfg.sensors):
                        raise ValueError(f"readback: {errors}")
        return np.array(images), times, state
    finally:
        s.close()


def run(args):
    registry = load_registry()
    if errors := validate(registry):
        raise ValueError(errors)
    rules = yaml.safe_load(RULES.read_text())
    if set(rules) != {"schema", "presets", "pilot"} or rules["schema"] != 1 or not rules["pilot"]:
        raise ValueError("invalid replay schema")
    bank = args.bank
    meta = json.loads((bank / "bank.json").read_text())
    split = meta["splits"]["train_pool"]
    rows = {r["seed"]: r for r in split["attempts"]}
    starts = {k: packets(bank, rows[k]) for k in split["kept"][:4]}
    if len(starts) != 4:
        raise ValueError("four distinct starts required")
    jobs = {}
    for view in ("left", "right"):
        for name, spec in rules["pilot"].items():
            if not name.isidentifier():
                raise ValueError(name)
            case = resolve(spec, registry, rules)
            cfg = config(view, case)
            jobs[view + "-" + name] = dict(
                kind="profile", view=view, case=case, config=to_dict(cfg), target=scene_provenance(cfg, "kitchen1")
            )

    def command(*cmd):
        return subprocess.check_output(cmd, text=True).strip()

    manifest = dict(
        jobs=jobs,
        source=meta["identity"],
        bank=digest(bank / "bank.json"),
        starts=[rows[k] for k in starts],
        stages=STAGES,
        worktree=command("git", "status", "--short", "--", "src", "configs/registry", str(Path(__file__).resolve())),
        commit=command("git", "rev-parse", "HEAD"),
        sources={
            str(p): digest(p)
            for p in [Path(__file__), CONFIG, *registry_root().glob("*.yaml"), *Path("src/sensor_sim").rglob("*.py")]
        },
        python=platform.python_version(),
        gpu=command("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
    )
    print("profile", len(jobs), "jobs", len(jobs) * 20, "observations", list(jobs), flush=True)
    print("command", sys.argv, "wall limit", args.seconds, "seconds", flush=True)
    if not args.execute:
        return
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    with (out / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        m = out / "manifest.json"
        if m.exists() and json.loads(m.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError("resume mismatch")
        write_json(m, manifest)
        stop = out / "CANCELLED"

        def cancel(*_):
            stop.touch()
            raise SystemExit(130)

        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
            signal.signal(signum, cancel)
        signal.alarm(args.seconds)
        for name, j in jobs.items():
            if stop.exists():
                raise SystemExit("cancelled")
            path = out / (name + ".npz")
            record = path.with_suffix(".json")
            if record.exists():
                if digest(path) != json.loads(record.read_text())["sha256"]:
                    raise ValueError("output drift")
                continue
            print(name, flush=True)
            t = time.monotonic()
            images, times, loaded = measure(config(j["view"], j["case"]), j["case"], starts, out)
            if not np.isfinite(images).all():
                raise ValueError("nonfinite")
            with atomic_path(path) as tmp, tmp.open("wb") as f:
                np.savez_compressed(f, images=images)
            write_json(record, dict(sha256=digest(path), seconds=time.monotonic() - t, ms=times, loaded=loaded))
        signal.alarm(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--seconds", type=int, default=1200)
    a = p.parse_args()
    if a.seconds <= 0:
        sys.exit("positive wall budget required")
    run(a)
