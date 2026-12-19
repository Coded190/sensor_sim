"""Run the audited visible-T screen from its isolated checkout, with verified inputs."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import act_followup as follow
from visible_t import config, study

from sensor_sim.runs import RunLayout
from sensor_sim.training.jobs import file_hash, verify_evaluation, verify_training, weights_hash
from sensor_sim.utils.files import write_json

ARMS = ("rgb", "legacy", "approach", "tokens", "qu", "gated", "shuffled", "frozen")


def layout(root, arm, seed, horizon, steps, view):
    source = root / ("legacy" if arm == "legacy" else "wide") / view
    mode = "s0_rgb" if arm in ("rgb", "legacy", "approach") else "stokes"
    opts = [f"policy.condition={mode}", f"eval.conditions=[{mode}]", f"train.seed={seed}", f"train.steps={steps}"]
    if arm == "approach":
        opts.append("policy.options.approach_steps=40")
    if mode == "stokes":
        opts.append("policy.options.fusion=" + arm)
    if arm == "frozen":
        _, _, _, rgb, _ = layout(root, "rgb", seed, 4, steps, view)
        sha = weights_hash(rgb)
        if sha != json.loads((rgb / "metrics.json").read_text())["weights_sha256"]:
            raise ValueError("RGB drift")
        opts.extend([f"policy.options.rgb_source={rgb}", f"policy.options.rgb_sha256={sha}"])
    c = config(view, *opts)
    base = root / "runs" / str(steps) / arm / view
    run = RunLayout(base / f"ta{horizon}")
    key = ("kitchen1", "physical", mode, "act")
    ck = RunLayout(base / "ta4").checkpoint(*key, c.checkpoint_key) / "final"
    return c, source, run, ck, run.eval_file(*key, c.eval_key)


def work(root, job, kind):
    arm, seed, horizon, steps, view = job
    paths = layout(root, *job)
    c, source, run, ck, path = paths
    if horizon != 4:
        follow.link(run.root / "checkpoints", run.root.parent / "ta4/checkpoints")
    with patch.object(follow, "paths", lambda *_: paths):
        follow.worker(root, ("freeze_rgb" if arm == "frozen" else arm, view, c.policy.condition, seed, horizon), kind)


def plan():
    for seed in range(3):
        for arm in ARMS:
            for kind in ("fit", "eval"):
                yield (arm, seed, 4, 25000, "left"), kind
        for h in (8, 2):
            yield ("rgb", seed, h, 25000, "left"), "eval"
    for seed in range(3):
        for kind in ("fit", "eval"):
            yield ("rgb", seed, 4, 50000, "left"), kind


def check(root, job, kind):
    c, source, run, ck, path = layout(root, *job)
    stamp = path.with_suffix("." + kind + ".ok")
    if not stamp.exists():
        return False
    with study(source.parent):
        metrics = json.loads((ck / "metrics.json").read_text())
        verify_training(c, run, "kitchen1", ck, metrics)
        expected = dict(
            cell=["freeze_rgb" if job[0] == "frozen" else job[0], job[4], c.policy.condition, job[1], job[2]],
            weights=weights_hash(ck),
            output=file_hash(path if kind == "eval" else ck / "metrics.json"),
        )
        if json.loads(stamp.read_text()) != expected:
            raise ValueError("artifact drift")
        if kind == "eval":
            d = json.loads(path.read_text())
            verify_evaluation(c, "kitchen1", ck, d)
            if d["n_action_steps"] != job[2] or len(d["episodes"]) != 128:
                raise ValueError("protocol drift")
    return True


def run(root):
    with (root / "screen.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        until = time.monotonic() + 7200
        while not all((root / a / "left/audit.json").is_file() for a in ("legacy", "wide")):
            if time.monotonic() > until:
                raise TimeoutError("missing verified capture")
            time.sleep(15)

        def inputs(a):
            audit = json.loads((root / a / "left/audit.json").read_text())
            meta = json.loads((root / a / "study.json").read_text())
            return [meta["looks"], meta["bank"], *[audit[k]["trace"] for k in ("train", "probe_validation", "heldout")]]

        if inputs("legacy") != inputs("wide"):
            raise ValueError("camera pairing drift")

        def launch(job, kind):
            if check(root, job, kind):
                return
            while True:
                free = int(
                    subprocess.check_output(
                        ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
                    )
                )
                if free >= (6200 if kind == "fit" else 4100):
                    break
                time.sleep(20)
            print(job, kind, flush=True)
            _, _, run, _, _ = layout(root, *job)
            run.root.mkdir(exist_ok=True, parents=True)
            cmd = [sys.executable]
            if kind == "eval":
                cmd += ["-m", "sensor_sim.cli.launch"]
            cmd += [str(Path(__file__).resolve()), str(root), "--worker", kind, json.dumps(job)]
            with (run.root / f"{kind}-{job[1]}.log").open("a") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
            if not check(root, job, kind):
                raise ValueError("incomplete job")
            if kind == "eval":
                summary(root)

        # One fit at a time. Queue evaluations only after their checkpoint is verified.
        with ThreadPoolExecutor(max_workers=1) as evaluator:
            pending = []
            for job, kind in plan():
                for task in pending:
                    if task.done():
                        task.result()
                if kind == "fit":
                    launch(job, kind)
                else:
                    pending.append(evaluator.submit(launch, job, kind))
            for task in pending:
                task.result()


def summary(root):
    results = {}
    for job, kind in plan():
        if kind != "eval":
            continue
        if job[0] == "frozen" and not layout(root, "rgb", job[1], 4, job[3], job[4])[4].with_suffix(".fit.ok").exists():
            continue
        if not check(root, job, kind):
            continue
        *_, path = layout(root, *job)
        rows = json.loads(path.read_text())["episodes"]
        ts = [r["timing"] for r in rows]
        events = [e for r in rows for e in r["replans"]]
        results["-".join(map(str, job))] = dict(
            success=sum(r["success"] for r in rows),
            episodes=len(rows),
            coverage=sum(r["coverage"] for r in rows) / len(rows),
            obs_hz=len(events) / sum(t["loop_seconds"] for t in ts),
            age_ms=1000 * sum(e["age_s"] for e in events) / len(events),
            stall_ms=1000 * sum(e["replan_stall_s"] for e in events) / len(events),
            misses=sum(t["chunk_deadline_misses"] for t in ts),
            deadlines=sum(t["chunk_deadlines"] for t in ts),
        )
    write_json(root / "screen.json", results, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", nargs=2)
    a = parser.parse_args()
    if a.worker:
        work(a.root, json.loads(a.worker[1]), a.worker[0])
    elif a.execute:
        run(a.root)
    else:
        print(json.dumps(list(plan())))
