"""Run the registered fits and evaluations from a qualified plan, one at a time.

    uv run python scripts/experiments/rq1_queue.py PLAN/dry-run.json ROOT --material plastic

``ROOT`` is the output of ``raised_capture.py``. A finished output is kept, so the same command resumes. Each job runs
in its own process and gets a log. A failed job is tried once more, then the queue stops. It never skips a failure,
because a missing role breaks the pairing. No outcome is read here.
"""

import argparse
import fcntl
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from sensor_sim.utils.files import write_json

CONFIG = "configs/experiments/kitchen1-raised.yaml"


def ordered(jobs, material):
    """Fits before evaluations. Within a block of cells and roles the order is shuffled, so drift hits no role."""
    rng = random.Random(411)
    chosen = [j for j in jobs if j["stage"] in ("train", "eval") and j["cell"].startswith(f"raised-{material}-")]
    result = []
    for stage in ("train", "eval"):
        for seed in (0, 1, 2):
            block = [j for j in chosen if j["stage"] == stage and f"train.seed={seed}" in j["overrides"]]
            rng.shuffle(block)
            result += block
    if len(result) != len(chosen) or not result:
        raise ValueError("unplaced job")
    return result


def output(root, job):
    """The file a job writes last. Plan paths start with the cell, which is also its run folder."""
    return root / job["output"] if job["stage"] == "eval" else root / job["checkpoint"] / "final" / "metrics.json"


def command(root, job):
    entry = Path(sys.executable).with_name("sensor-sim")
    args = [entry, job["stage"], "--config", CONFIG, "--run-dir", root / job["cell"]]
    for item in job["overrides"]:
        args += ["--set", item]
    return [str(a) for a in args]


def run(plan_path, root, material, stages):
    plan = json.loads(plan_path.read_text())
    if plan["status"] != "qualified":
        raise ValueError("the plan has no passed optical screens")
    if not (root / "verified.json").is_file():
        raise ValueError("the demonstrations are not sealed")
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    record = root / f"queue-{material}.json"
    done = json.loads(record.read_text()) if record.is_file() else []
    jobs = [j for j in ordered(plan["jobs"], material) if j["stage"] in stages]
    for n, job in enumerate(jobs):
        target = output(root, job)
        if target.is_file():
            continue
        name = "-".join([job["stage"], *target.relative_to(root).with_suffix("").parts]).replace("/", "-")
        for attempt in (0, 1):
            started = time.time()
            with (logs / f"{name}-{attempt}.log").open("w") as log:
                code = subprocess.run(command(root, job), stdout=log, stderr=subprocess.STDOUT).returncode
            ok = code == 0 and target.is_file()
            done.append(
                dict(job=name, attempt=attempt, started=started, seconds=time.time() - started, code=code, ok=ok)
            )
            write_json(record, done, indent=2)
            print(
                f"event=queue n={n + 1}/{len(jobs)} job={name} ok={int(ok)} s={time.time() - started:.0f}", flush=True
            )
            if ok:
                break
        else:
            raise SystemExit(f"reason=job_failed job={name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--material", choices=("plastic", "matte"), required=True)
    parser.add_argument("--stages", nargs="+", choices=("train", "eval"), default=("train", "eval"))
    args = parser.parse_args()
    with (args.root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.plan, args.root, args.material, args.stages)
