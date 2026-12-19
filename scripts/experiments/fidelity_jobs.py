"""Run a declared fidelity plan one job at a time. Dry run unless --execute.

    uv run python -m scripts.experiments.fidelity_jobs PLAN.json ROOT            # preview jobs, commands, estimates
    uv run python -m scripts.experiments.fidelity_jobs PLAN.json ROOT --execute

PLAN.json is ``{"schema": 1, "jobs": [...]}``. Each job declares ``name``, ``kind`` (render, collect, train, evaluate,
profile or analyze), ``argv`` and optionally ``deps``, ``inputs``, ``outputs``, ``checkpoint``, ``estimate_s``,
``gpu_mib``, ``timeout_s``, ``env``, ``cwd``, ``marker`` (a child's own cancellation file) and ``provenance``
(``{"config", "scene", "overrides"}``: the checkpoint's scene and observation digests must match that config).

Before anything runs, the plan is rejected if a kind is unknown, a measurement plan contains a training or collection
job (they need --allow-training), a command's sensor-sim subcommand does not match its kind, a dependency is unknown or
cyclic, an input is missing, a checkpoint's weights differ from its metrics.json, or its recorded provenance differs
from the job's config under the job's own environment. Each job runs in its own process
group with a log. A job killed by a signal is treated as transient and retried (--retries); a nonzero exit stops the
queue. Finished jobs record output hashes and are skipped on resume; a changed output or plan is refused.

SIGTERM, SIGINT or the --seconds wall limit writes ROOT/CANCELLED, stops the running job's whole process group,
and records whether any process of that group remains or still holds GPU memory. Later runs refuse to start until
--clear-cancel archives the marker (and each job's declared ``marker``).
"""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from scripts.experiments.grid import gpu_process_mib, gpus, group_pids, terminate

from sensor_sim.utils.files import write_json

KINDS = ("render", "collect", "train", "evaluate", "profile", "analyze")
TRAINING = ("collect", "train")
SUBCOMMANDS = {
    "render": {"sensors"},
    "collect": {"collect"},
    "train": {"train"},
    "evaluate": {"eval"},
    "profile": {"profile", "sensors"},
    "analyze": {"report"},
}
TRAINING_SCRIPTS = ("grid.py", "rq1_queue.py", "train_smolvla.py", "kitchen1_grid.sh")
FIELDS = {"name", "kind", "argv", "deps", "inputs", "outputs", "checkpoint", "estimate_s", "gpu_mib", "timeout_s"}
FIELDS |= {"env", "marker", "cwd", "provenance"}
# Run with the job's own environment, so a job pinned to an older worktree is checked against that code.
PROVENANCE_CHECK = """
import json, sys
from pathlib import Path
from sensor_sim.config import load_config
from sensor_sim.scenes.provenance import require_provenance, scene_provenance
config, checkpoint, scene, *overrides = sys.argv[1:]
metrics = Path(checkpoint) / "metrics.json"
stored = json.loads(metrics.read_text()).get("provenance")
require_provenance(scene_provenance(load_config(config, overrides), scene), stored, metrics, required=True)
"""


class Cancelled(Exception):
    pass


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def subcommand(argv):
    """The sensor-sim subcommand of a command line, or None."""
    for i, token in enumerate(argv):
        if Path(token).name == "sensor-sim" or (token == "sensor_sim" and i and argv[i - 1] == "-m"):
            rest = [t for t in argv[i + 1 :] if not t.startswith("-")]
            return rest[0] if rest else None
    return None


def check_checkpoint(path: Path) -> str:
    from sensor_sim.training.jobs import weights_hash

    metrics = path / "metrics.json"
    if not metrics.is_file():
        raise ValueError(f"missing checkpoint {path}")
    expected = json.loads(metrics.read_text()).get("weights_sha256")
    try:
        actual = weights_hash(path)
    except OSError as error:
        raise ValueError(f"incomplete checkpoint {path}: {error}") from error
    if not expected or actual != expected:
        raise ValueError(f"checkpoint weights {actual} differ from metrics.json {expected} at {path}")
    return actual


def validate(plan, *, allow_training=False):
    """Ordered jobs after every static check. Nothing is launched and no GPU is touched."""
    if not isinstance(plan, dict) or plan.get("schema") != 1 or not plan.get("jobs"):
        raise ValueError("plan needs schema 1 and jobs")
    jobs = {}
    for job in plan["jobs"]:
        name = job.get("name", "")
        if not str(name).replace("-", "_").isidentifier() or name in jobs:
            raise ValueError(f"invalid or duplicate job name {name!r}")
        if extra := set(job) - FIELDS:
            raise ValueError(f"{name}: unknown field(s) {sorted(extra)}")
        kind = job.get("kind")
        if kind not in KINDS:
            raise ValueError(f"{name}: kind {kind!r} not in {KINDS}")
        if kind in TRAINING and not allow_training:
            raise ValueError(f"{name}: {kind} job in a measurement plan; pass --allow-training to permit it")
        argv = job.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(t, str) for t in argv):
            raise ValueError(f"{name}: argv must be a list of strings")
        sub = subcommand(argv)
        if sub is not None and sub not in SUBCOMMANDS[kind]:
            raise ValueError(f"{name}: sensor-sim {sub} does not match kind {kind}")
        if kind not in TRAINING and any(Path(t).name in TRAINING_SCRIPTS for t in argv):
            raise ValueError(f"{name}: {kind} job runs a training script")
        if kind == "evaluate" and not job.get("checkpoint"):
            raise ValueError(f"{name}: evaluate needs a checkpoint")
        jobs[name] = dict(job)
    order, state = [], {}

    def visit(name, trail):
        if state.get(name) == "done":
            return
        if state.get(name) == "open":
            raise ValueError(f"dependency cycle {' -> '.join([*trail, name])}")
        state[name] = "open"
        for dep in jobs[name].get("deps", []):
            if dep not in jobs:
                raise ValueError(f"{name}: unknown dependency {dep}")
            visit(dep, [*trail, name])
        state[name] = "done"
        order.append(jobs[name])

    for name in jobs:
        visit(name, [])
    produced = {o for j in jobs.values() for o in j.get("outputs", [])}
    for job in order:
        for item in job.get("inputs", []):
            if item not in produced and not Path(item).exists():
                raise ValueError(f"{job['name']}: missing input {item}")
        if job.get("checkpoint"):
            job["weights_sha256"] = check_checkpoint(Path(job["checkpoint"]))
        if spec := job.get("provenance"):
            check_provenance(job, spec)
    return order


def check_provenance(job, spec):
    if not job.get("checkpoint"):
        raise ValueError(f"{job['name']}: provenance needs a checkpoint")
    argv = [sys.executable, "-c", PROVENANCE_CHECK, spec["config"], job["checkpoint"], spec["scene"]]
    env = {**os.environ, **job.get("env", {})}
    done = subprocess.run(
        [*argv, *spec.get("overrides", [])], env=env, cwd=job.get("cwd"), capture_output=True, text=True
    )
    if done.returncode:
        reason = (done.stderr.strip().splitlines() or ["unknown"])[-1]
        raise ValueError(f"{job['name']}: provenance check failed: {reason}")


def outputs(job):
    result = {}
    for item in job.get("outputs", []):
        p = Path(item)
        if p.is_file():
            result[item] = digest(p)
        elif p.is_dir():
            result[item] = {str(x.relative_to(p)): digest(x) for x in p.rglob("*") if x.is_file()}
        else:
            return None
    return result


class Runner:
    def __init__(self, plan_path, root, args):
        self.plan = json.loads(Path(plan_path).read_text())
        self.order = validate(self.plan, allow_training=args.allow_training)
        self.root = Path(root)
        self.args = args
        self.child = None
        self.seen = set()

    def preview(self):
        total = 0.0
        for job in self.order:
            total += job.get("estimate_s", 0)
            deps = ",".join(job.get("deps", [])) or "-"
            print(f"job={job['name']} kind={job['kind']} deps={deps} estimate_s={job.get('estimate_s', '?')}")
            print("  command", " ".join(job["argv"]))
        print(f"jobs={len(self.order)} estimate_s={total:.0f} wall_limit_s={self.args.seconds}", flush=True)

    def cancel(self, signum, _frame):
        raise Cancelled(signal.Signals(signum).name)

    def stop_child(self, reason):
        record = dict(reason=reason, time=time.time(), job=None)
        if self.child is not None:
            process, job = self.child
            record["job"] = job["name"]
            self.seen.update(group_pids(process.pid))
            terminate([process])
            time.sleep(1.0)
            record["remaining_pids"] = group_pids(process.pid)
            record["gpu_pids"] = sorted(set(gpu_process_mib()) & (self.seen | {process.pid}))
            record["clean"] = not record["remaining_pids"] and not record["gpu_pids"]
        write_json(self.root / "CANCELLED", record)
        return record

    def free_mib(self):
        rows = gpus()
        return max(r["total"] - r["used"] for r in rows) if rows else 0.0

    def run_job(self, job):
        logs = self.root / "logs"
        logs.mkdir(exist_ok=True)
        env = {**os.environ, **job.get("env", {})}
        need = job.get("gpu_mib", 0)
        waited = 0
        while need and self.free_mib() < need:
            if waited >= self.args.gpu_wait:
                raise RuntimeError(f"{job['name']}: {need} MiB GPU budget not free after {waited} s")
            time.sleep(10)
            waited += 10
        attempts = []
        for attempt in range(1, self.args.retries + 2):
            started = time.monotonic()
            with (logs / f"{job['name']}.{attempt}.log").open("w") as log:
                process = subprocess.Popen(
                    job["argv"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=job.get("cwd"),
                    start_new_session=True,
                )
                self.child = (process, job)
                deadline = started + job.get("timeout_s", self.args.seconds)
                timed_out = False
                while process.poll() is None:
                    self.seen.update(group_pids(process.pid))
                    if time.monotonic() > deadline:
                        timed_out = True
                        terminate([process])
                        break
                    time.sleep(0.5)
                self.child = None
            code = process.returncode
            attempts.append(dict(code=code, seconds=time.monotonic() - started))
            if timed_out:
                raise RuntimeError(f"{job['name']}: exceeded timeout_s; not retried")
            if code == 0:
                return attempts
            if code > 0:
                raise RuntimeError(f"{job['name']}: exit {code}; see logs/{job['name']}.{attempt}.log")
            print(f"event=transient job={job['name']} signal={-code} attempt={attempt}", flush=True)
        raise RuntimeError(f"{job['name']}: killed by a signal {len(attempts)} times")

    def execute(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker = self.root / "CANCELLED"
            if self.args.clear_cancel:
                for m in [marker, *(Path(j["marker"]) for j in self.order if j.get("marker"))]:
                    if m.exists():
                        m.rename(m.with_name(f"{m.name}.{int(time.time())}"))
            if marker.exists():
                raise SystemExit(f"cancelled earlier: {marker.read_text()}; pass --clear-cancel to resume")
            manifest = self.root / "plan.json"
            if manifest.exists() and json.loads(manifest.read_text()) != self.plan:
                raise ValueError("resume mismatch: plan changed")
            write_json(manifest, self.plan)
            done_dir = self.root / "done"
            done_dir.mkdir(exist_ok=True)
            previous = {n: signal.signal(n, self.cancel) for n in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM)}
            signal.alarm(self.args.seconds)
            try:
                for job in self.order:
                    record = done_dir / f"{job['name']}.json"
                    if job.get("checkpoint") and check_checkpoint(Path(job["checkpoint"])) != job["weights_sha256"]:
                        raise ValueError("checkpoint drift before launch")
                    inputs = outputs({"outputs": job.get("inputs", [])})
                    if inputs is None:
                        raise ValueError(f"{job['name']}: missing input before launch")
                    if record.exists():
                        previous_job = json.loads(record.read_text())
                        if previous_job.get("weights_sha256") != job.get("weights_sha256"):
                            raise ValueError("checkpoint drift since completion")
                        if previous_job.get("inputs", {}) != inputs:
                            raise ValueError("input drift since completion")
                        if outputs(job) != previous_job["outputs"]:
                            raise ValueError(f"{job['name']}: output drift since it finished")
                        continue
                    print(f"event=start job={job['name']} kind={job['kind']}", flush=True)
                    attempts = self.run_job(job)
                    result = outputs(job)
                    if result is None:
                        raise RuntimeError(f"{job['name']}: exited 0 without all outputs")
                    write_json(
                        record,
                        dict(
                            kind=job["kind"],
                            attempts=attempts,
                            estimate_s=job.get("estimate_s"),
                            actual_s=sum(a["seconds"] for a in attempts),
                            outputs=result,
                            inputs=inputs,
                            weights_sha256=job.get("weights_sha256"),
                        ),
                    )
            except Cancelled as reason:
                signal.alarm(0)
                record = self.stop_child(str(reason))
                print(f"event=cancelled {json.dumps(record)}", flush=True)
                raise SystemExit(130) from None
            finally:
                signal.alarm(0)
                for n, handler in previous.items():
                    signal.signal(n, handler)
        rows = [json.loads((done_dir / f"{j['name']}.json").read_text()) | {"name": j["name"]} for j in self.order]
        summary = dict(
            jobs=rows,
            estimate_s=sum(r["estimate_s"] or 0 for r in rows),
            actual_s=sum(r["actual_s"] for r in rows),
        )
        write_json(self.root / "summary.json", summary, indent=2)
        print(f"event=done estimate_s={summary['estimate_s']:.0f} actual_s={summary['actual_s']:.0f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plan", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--allow-training", action="store_true")
    p.add_argument("--clear-cancel", action="store_true")
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--seconds", type=int, default=3600, help="wall limit of the whole queue")
    p.add_argument("--gpu-wait", type=int, default=600, help="seconds to wait for a job's GPU budget")
    a = p.parse_args()
    if a.seconds <= 0 or a.retries < 0:
        sys.exit("positive wall limit and nonnegative retries required")
    try:
        runner = Runner(a.plan, a.root, a)
    except ValueError as error:
        sys.exit(f"rejected before scheduling: {error}")
    runner.preview()
    if a.execute:
        runner.execute()
