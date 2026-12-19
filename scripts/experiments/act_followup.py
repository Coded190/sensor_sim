"""Run paired ACT follow-ups after matched capture. Dry run by default."""

import argparse
import fcntl
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from visible_t import CONFIG, config, study

from sensor_sim.config import load_config, to_dict
from sensor_sim.runs import RunLayout
from sensor_sim.training.jobs import code_hash, file_hash, verify_evaluation, verify_training
from sensor_sim.utils.files import write_json

ROOM = "kitchen1"
MODES = ("s0_rgb", "stokes")
VIEWS = ("left", "right")


def cells(stage):
    for seed in range(3):
        if stage == "primary":
            yield "state", "left", "s0_rgb", seed, 8
            for view in VIEWS:
                for mode in MODES:
                    yield "original", view, mode, seed, 8
        elif stage == "stopping":
            for mode in MODES:
                for horizon in (4, 2):
                    yield "frozen", "left", mode, seed, horizon
        elif stage == "fixed":
            yield "fixed", "left", "s0_rgb", seed, 8
        elif stage == "withdraw":
            for arm in ("withdraw52", "withdraw104", "long"):
                yield arm, "left", "s0_rgb", seed, 8


def paths(root, cell):
    arm, view, mode, seed, horizon = cell
    args = [
        f"train.seed={seed}",
        f"policy.condition={mode}",
        "policy.options.modality_dropout=0.0",
        f"eval.conditions=[{mode}]",
    ]
    dataset = {"state": "original", "fixed": "fixed", "original": "original"}.get(arm, "withdraw")
    source = root / dataset / view
    dest = root / "runs" / arm / view
    if arm == "frozen":
        source = root.parent / "split128" / "runs" / f"retarder-control-{view}"
        dest = root / "runs" / f"ta{horizon}" / view
        c = load_config(CONFIG, [*args, f"sensors.challenge=retarder-control-{view}", "sensors.save_stokes=false"])
    else:
        if arm == "state":
            args.append("eval.drop_sensors=[rgb]")
        if arm == "withdraw52":
            args.append("train.episodes=52")
        if arm == "long":
            args.append("train.steps=25000")
        c = config(view, *args)
    run = RunLayout(dest)
    key = (ROOM, "physical", mode, "act")
    ck = RunLayout(source if arm == "frozen" else dest).checkpoint(*key, c.checkpoint_key) / "final"
    return c, source, run, ck, run.eval_file(*key, c.eval_key)


def link(path, target):
    try:
        path.symlink_to(target.resolve(strict=True), target_is_directory=True)
    except FileExistsError:
        pass
    if path.resolve(strict=True) != target.resolve(strict=True):
        raise ValueError("wrong dataset or checkpoint")


def evaluate_visible(c, run, source, path):
    """Render consecutive episodes of the same material with one graph per appearance."""
    import visible_t

    from sensor_sim.eval import evaluate as ev

    looks = json.loads((source.parent / "study.json").read_text())["looks"]
    seeds = [ev.eval_seed(c, i) for i in range(c.eval.episodes)]
    order = sorted(seeds, key=lambda seed: looks[str(seed)])
    apply = visible_t.apply_look
    previous = None

    def select(wrist, index):
        nonlocal previous
        if index != previous:
            apply(wrist, index)
            previous = index

    def grouped(cfg, i):
        print(f"episode={i} seed={order[i]}", flush=True)
        return order[i]

    write = ev.EvalTrace.write

    def sorted_trace(trace, dest):
        if [int(r["seed"]) for r in trace.episodes] != order:
            raise ValueError("trace seed mismatch")
        trace.episodes.sort(key=lambda row: row["seed"])
        return write(trace, dest)

    with (
        patch.object(visible_t, "apply_look", select),
        patch.object(ev, "eval_seed", grouped),
        patch.object(ev.EvalTrace, "write", sorted_trace),
    ):
        d = ev.evaluate(c, run, ROOM)
    if [r["seed"] for r in d["episodes"]] != order:
        raise ValueError("evaluation order drift")
    d["execution_order"] = order
    d["episodes"].sort(key=lambda r: r["seed"])
    d["eval_seed_offset"] = seeds[0] - c.seed
    for i, row in enumerate(d["episodes"]):
        row["execution_index"] = row["episode"]
        row["episode"] = i
    write_json(path, d)
    return d


def worker(root, cell, kind):
    from sensor_sim.envs import timing
    from sensor_sim.utils.run_metadata import RunRecord
    from sensor_sim.utils.seeding import seed_everything

    arm, view, mode, seed, horizon = cell
    c, source, run, ck, path = paths(root, cell)
    run.root.mkdir(parents=True, exist_ok=True)
    if arm == "frozen":
        link(run.root / "checkpoints", source / "checkpoints")
    else:
        for folder in ("episodes", "episodes_heldout", "probe-validation"):
            link(run.root / folder, source / folder)
    with (
        nullcontext() if arm == "frozen" else study(source.parent),
        patch.object(timing, "ACT_ACTION_STEPS", horizon),
        RunRecord(run.root, kind, to_dict(c), c.seed),
    ):
        seed_everything(seed if kind == "fit" else c.seed)
        if kind == "fit":
            if arm == "state":
                from rq1_controls import fit

                fit("state_only", run, c)
            else:
                from sensor_sim.training.trainer import train

                train(c, run, ROOM)
        metrics = json.loads((ck / "metrics.json").read_text())
        verify_training(c, RunLayout(source) if arm == "frozen" else run, ROOM, ck, metrics)
        if arm == "state":
            rows = map(json.loads, (ck / "train_log.jsonl").read_text().splitlines())
            masks = [r["masked_rgb"] for r in rows if r["kind"] == "train"]
            if not masks or min(masks) != 1 or any(metrics["probe"]["heldout"]["sensitivity"]["rgb"].values()):
                raise ValueError("masked RGB affected predictions")
        if kind == "eval":
            from sensor_sim.eval.evaluate import evaluate

            d = evaluate(c, run, ROOM) if arm == "frozen" else evaluate_visible(c, run, source, path)
            verify_evaluation(c, ROOM, ck, d)
            if d["n_action_steps"] != horizon or d["chunk_budget_s"] != horizon / 20:
                raise ValueError("horizon ignored")
        write_json(
            path.with_suffix("." + kind + ".ok"),
            dict(
                cell=cell,
                weights=metrics["weights_sha256"],
                output=file_hash(path if kind == "eval" else ck / "metrics.json"),
            ),
        )


def jobs(root, stage):
    from rq1_parallel import Job

    for cell in cells(stage):
        arm, *_ = cell
        _, _, _, ck, path = paths(root, cell)
        label = "-".join(map(str, cell))
        for kind in ["eval"] if arm == "frozen" else ["fit", "eval"]:
            cmd = [sys.executable]
            if kind == "eval":
                cmd += ["-m", "sensor_sim.cli.launch"]
            cmd += [str(Path(__file__).resolve()), str(root), stage, "--worker", kind, json.dumps(cell)]
            done = path.with_suffix("." + kind + ".ok")
            output = path if kind == "eval" else ck / "metrics.json"

            def checked(done=done, output=output, cell=cell, ck=ck):
                if not done.exists():
                    return False
                from sensor_sim.training.jobs import weights_hash

                stamp = json.loads(done.read_text())
                if (
                    stamp["cell"] != list(cell)
                    or stamp["output"] != file_hash(output)
                    or stamp["weights"] != weights_hash(ck)
                ):
                    raise ValueError("completed output drift")
                return True

            deps = () if kind == "fit" or arm == "frozen" else ("fit-" + label,)
            yield Job(kind + "-" + label, kind, cmd, checked, deps)


def verify_data(root, stage):
    if stage == "stopping":
        if not (root.parent / "split128/results.json").is_file():
            raise ValueError("matched run incomplete")
        return
    dataset = "original" if stage == "primary" else stage
    reference = json.loads((root.parent / "split128/runs/verified.json").read_text())
    for view in VIEWS if stage == "primary" else ("left",):
        audit = json.loads((root / dataset / view / "audit.json").read_text())
        if set(audit) != {"train", "heldout", "probe_validation"}:
            raise ValueError("incomplete audit")
        for split, row in audit.items():
            if stage != "withdraw" and row["trace"] != reference[f"retarder-control-{view}/{split}"]["trace"]:
                raise ValueError("trace mismatch")
    if stage in ("withdraw", "fixed"):
        a, b = [json.loads((root / d / "study.json").read_text())["looks"] for d in (dataset, "original")]
        for k in b:
            if (stage == "withdraw" or int(k) >= 63000) and a[k] != b[k]:
                raise ValueError("unpaired colors")


def run(root, stage, execute):
    import rq1_parallel as par

    plan = list(jobs(root, stage))
    pin = dict(code=code_hash(), driver=file_hash(Path(__file__)), commands=[j.argv for j in plan])
    print(json.dumps(pin), flush=True)
    if not execute:
        return
    verify_data(root, stage)
    with (root / "jobs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / (stage + "-grouped-plan.json")
        if path.exists() and json.loads(path.read_text()) != pin:
            raise ValueError("plan drift")
        write_json(path, pin, indent=2)
        par.LIMIT["eval"] = 3 if stage == "stopping" else 2
        par.ATTEMPTS = 1
        par.schedule(plan, root / "grouped-logs", root / (stage + "-jobs.json"), lock)
        if not all(j.done() for j in plan):
            raise ValueError("unverified outputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("primary", "stopping", "fixed", "withdraw"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            kind, raw = args.worker
            cell = tuple(json.loads(raw))
            if cell not in cells(args.stage) or kind not in ("fit", "eval") or (kind == "fit" and cell[0] == "frozen"):
                raise ValueError("unknown worker")
            worker(args.root.resolve(), cell, kind)
        except Exception:
            import traceback

            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
    else:
        run(args.root.resolve(), args.stage, args.execute)
