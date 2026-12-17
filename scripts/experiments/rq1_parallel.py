"""Run the whole RQ1 wave with several jobs at once. Replaces the one-at-a-time queues.

    uv run python scripts/experiments/rq1_parallel.py PLAN/dry-run.json BANK RUNS --controls DIR --delay DIR --probes DIR

One training job already fills the GPU, so fits run one at a time. Evaluations mostly wait on physics, so several run
beside it. A job starts when its inputs exist and its memory fits. Plastic comes first, then controls, the delay test
and matte. The jobs and their settings are those of the one-at-a-time queues. Only the timing columns change, because
jobs share the GPU. Finished outputs are kept, so the same command resumes. A failed job is tried three times. Then
the jobs that need it are skipped, the rest go on, and the command ends with an error.
"""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sensor_sim.utils.files import write_json

if __package__:
    from scripts.experiments import rq1_controls as controls
    from scripts.experiments.delay_outage import CONDITIONS, RECIPES, STARTS
    from scripts.experiments.rq1_queue import command, ordered, output
else:
    import rq1_controls as controls
    from delay_outage import CONDITIONS, RECIPES, STARTS
    from rq1_queue import command, ordered, output

HERE = Path(__file__).resolve().parent
# GPU memory in MiB. Measured: 2,400 per evaluation and about 3,300 for a two-image fit.
MIB = {"fit": 3700, "eval": 2700, "cpu": 0, "probe": 3000}
BUDGET_MIB = 14600
LIMIT = {"fit": 1, "eval": 5, "cpu": 1, "probe": 1}
ATTEMPTS = 3
STAGGER_S = 10.0
DELAY_ROWS = len(STARTS) * sum(r != "rgb" or p == "none" for r in RECIPES for _, p in CONDITIONS.values())


@dataclass
class Job:
    name: str
    kind: str
    argv: list[str]
    done: Callable[[], bool]
    needs: tuple[str, ...] = ()
    attempts: int = 0
    failed: bool = False


def launcher(script, *args):
    return [str(a) for a in (sys.executable, "-m", "sensor_sim.cli.launch", HERE / script, *args)]


def production(plan, root, material):
    """The fits and evaluations of one material, in the order of the one-at-a-time queue."""
    fits = {}
    jobs = []
    for job in ordered(plan["jobs"], material):
        target = output(root, job)
        if job["stage"] == "train":
            name = f"fit/{job['checkpoint']}"
            fits[job["checkpoint"]] = name
            jobs.append(Job(name, "fit", command(root, job), target.is_file))
        else:
            needs = (fits[job["checkpoint"]],)
            jobs.append(Job(f"eval/{job['output']}", "eval", command(root, job), target.is_file, needs))
    return jobs


def control_jobs(plan, root, out):
    jobs = []
    for action in ("fit", "eval"):
        for seed in controls.SEEDS:
            for control, (condition, _, views) in controls.CONTROLS.items():
                for view in views:
                    if (action, control) == ("fit", "swapped"):
                        continue
                    run = controls.layout(root, out, control, view)
                    config = controls.settings(control, view, seed)
                    folder = controls.checkpoint(run, config)
                    script = [HERE / "rq1_controls.py", action, root, out, "--job", control, view, seed]
                    if action == "fit":
                        argv = [str(a) for a in (sys.executable, *script)]
                        jobs.append(
                            Job(f"fit/{control}/{view}/{seed}", "fit", argv, (folder / "final/metrics.json").is_file)
                        )
                        continue
                    path = run.eval_file("kitchen1", "physical", condition, "act", config.eval_key)
                    need = f"fit/{control}/{view}/{seed}"
                    if control == "swapped":
                        need = f"fit/raised-plastic-{view}/{folder.relative_to(run.root)}"
                    argv = [str(a) for a in (sys.executable, "-m", "sensor_sim.cli.launch", *script)]

                    def done(path=path, control=control):
                        return controls.finished(path, control)

                    jobs.append(Job(f"eval/{control}/{view}/{seed}", "eval", argv, done, (need,)))
    return jobs


def delay_jobs(plan, root, out):
    jobs = []
    for seed in (0, 1, 2):
        for view in ("left", "right"):
            cell = f"raised-plastic-{view}"
            rows = out / f"{view}-seed{seed}.jsonl"
            needs = tuple(
                f"fit/{j['checkpoint']}"
                for j in plan["jobs"]
                if j["stage"] == "train" and j["cell"] == cell and f"train.seed={seed}" in j["overrides"]
            )

            def done(rows=rows):
                return rows.is_file() and len(rows.read_text().splitlines()) == DELAY_ROWS

            argv = launcher("delay_outage.py", root, rows, "--cell", cell, "--seeds", seed)
            jobs.append(Job(f"delay/{view}/{seed}", "eval", argv, done, needs))
    return jobs


def build(args) -> list[Job]:
    plan = json.loads(args.plan.read_text())
    if plan["status"] != "qualified":
        raise ValueError("the plan has no passed optical screens")
    if not (args.runs / "verified.json").is_file():
        raise ValueError("the demonstrations are not sealed")
    plastic = production(plan, args.runs, "plastic")
    matte = production(plan, args.runs, "matte")
    python = [sys.executable]

    def analysis(material, jobs):
        path = args.runs / f"analysis-{material}.json"
        argv = [*python, HERE / "rq1_analysis.py", args.plan, args.runs, "--material", material, "--output", path]
        needs = tuple(j.name for j in jobs if j.kind == "eval")
        return Job(f"analysis/{material}", "cpu", [str(a) for a in argv], path.is_file, needs)

    extra = control_jobs(plan, args.runs, args.controls)
    report = [*python, HERE / "rq1_controls.py", "report", args.runs, args.controls, "--plan", args.plan]
    probe = args.probes / "policies-plastic.json"
    cells = ["--cells", "raised-plastic-left", "raised-plastic-right", "--roles", "rgb", "intact", "dropout"]
    return [
        *plastic,
        analysis("plastic", plastic),
        Job(
            "probe/policies",
            "probe",
            [str(a) for a in (*python, HERE / "rq1_pose_probe.py", args.bank, args.runs, probe, *cells)],
            probe.is_file,
            tuple(j.name for j in plastic if j.kind == "fit"),
        ),
        *extra,
        Job(
            "analysis/controls",
            "cpu",
            [str(a) for a in report],
            (args.controls / "controls.json").is_file,
            tuple(j.name for j in (*plastic, *extra) if j.kind == "eval"),
        ),
        *delay_jobs(plan, args.runs, args.delay),
        *matte,
        analysis("matte", matte),
    ]


def startable(jobs, running, finished):
    """The first job in order that has its inputs and fits beside the running ones."""
    used = sum(MIB[j.kind] for j in running)
    broken = {j.name for j in jobs if j.failed}
    for job in jobs:
        if job in running or job.name in finished or job.failed:
            continue
        if broken.intersection(job.needs):
            job.failed = True
            broken.add(job.name)
            print(f"event=skip job={job.name} reason=failed_input", flush=True)
            continue
        if not finished.issuperset(job.needs):
            continue
        if sum(j.kind == job.kind for j in running) >= LIMIT[job.kind] or used + MIB[job.kind] > BUDGET_MIB:
            continue
        return job
    return None


def schedule(jobs, logs, record, lock=None, poll=2.0, stagger=STAGGER_S):
    if len({j.name for j in jobs}) != len(jobs):
        raise ValueError("duplicate job")
    unknown = {n for j in jobs for n in j.needs} - {j.name for j in jobs}
    if unknown:
        raise ValueError(f"unknown inputs: {sorted(unknown)[:3]}")
    logs.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = json.loads(record.read_text()) if record.is_file() else []
    finished = {j.name for j in jobs if j.done()}
    active: dict[str, tuple[Job, subprocess.Popen, float, Any]] = {}
    last = -stagger
    try:
        while True:
            for name, (job, process, started, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[name]
                ok = code == 0 and job.done()
                job.failed = not ok and job.attempts >= ATTEMPTS
                if ok:
                    finished.add(name)
                seconds = round(time.time() - started, 1)
                rows.append(dict(job=name, attempt=job.attempts, started=started, seconds=seconds, code=code, ok=ok))
                write_json(record, rows, indent=1)
                print(
                    f"event=job n={len(finished)}/{len(jobs)} job={name} ok={int(ok)} s={seconds:.0f} "
                    f"at={time.strftime('%H:%M')}",
                    flush=True,
                )
            job = startable(jobs, [a[0] for a in active.values()], finished)
            if job is None and not active:
                break
            if job is not None and time.monotonic() - last >= stagger:
                job.attempts += 1
                log = (logs / f"{job.name.replace('/', '-')}-{job.attempts}.log").open("w")
                # The child holds the lock too, so no second scheduler starts while one of its jobs still runs.
                keep = () if lock is None else (lock.fileno(),)
                process = subprocess.Popen(
                    job.argv, stdout=log, stderr=subprocess.STDOUT, pass_fds=keep, start_new_session=True
                )
                active[job.name] = (job, process, time.time(), log)
                last = time.monotonic()
                continue
            time.sleep(poll)
    finally:
        for _, process, _, log in active.values():
            process.kill()
            process.wait()
            log.close()
    missing = [j.name for j in jobs if j.name not in finished]
    if missing:
        raise SystemExit(f"reason=jobs_failed count={len(missing)} first={missing[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("runs", type=Path)
    for name in ("controls", "delay", "probes"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--list", action="store_true", help="print the jobs and stop")
    args = parser.parse_args()
    for folder in (args.controls, args.delay, args.probes):
        folder.mkdir(parents=True, exist_ok=True)
    with (args.runs / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = build(args)
        if args.list:
            for job in jobs:
                print(job.kind, job.name, "<-", len(job.needs), "done" if job.done() else "")
        else:
            schedule(jobs, args.runs / "logs", args.runs / "parallel.json", lock)
