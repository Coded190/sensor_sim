"""Train and evaluate the attribution controls of the RQ1 study on the plastic T.

    uv run python scripts/experiments/rq1_controls.py run RUNS OUT
    uv run python scripts/experiments/rq1_controls.py report RUNS OUT --plan PLAN/dry-run.json

``RUNS`` is the finished production root and is only read. Controls have their own root ``OUT``.

state_only  The RGB policy with its image masked in training and evaluation. It reads the robot state alone. The state
            and the physics do not depend on the camera, so one view is run.
shuffled    The RGB + polarization policy. Every polarization frame comes from a random training demonstration at the
            same time step, in training and evaluation. The network and its inputs are the same, but polarization says
            nothing about the scene in front of the camera.
swapped     The normal RGB + polarization checkpoint, given such frames only in evaluation.

Finished work is kept, so the same command resumes.
"""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from sensor_sim.config import load_config
from sensor_sim.policies.encoders.data import FRAME_INDEX, FRAMES
from sensor_sim.runs import RunLayout
from sensor_sim.utils.files import write_json
from sensor_sim.utils.seeding import seed_everything

if __package__:
    from scripts.experiments.paired_act import paired
    from scripts.experiments.rq1_analysis import DIRECTIONS, METRICS, SEEDS, VIEWS, load
else:
    from paired_act import paired
    from rq1_analysis import DIRECTIONS, METRICS, SEEDS, VIEWS, load

CONFIG = Path("configs/experiments/kitchen1-raised.yaml")
POLARIZATION = "observation.images.polarization"
STEPS = 125
REPLAN = 8
# Control: condition, sensors missing in evaluation, views that run.
CONTROLS = {
    "state_only": ("s0_rgb", ("rgb",), ("left",)),
    "shuffled": ("stokes", (), VIEWS),
    "swapped": ("stokes", (), VIEWS),
}


def shuffle_training(policy, seed):
    """Give every sample the polarization of a random episode at the same step, drawn again for every batch.

    The draw is uniform over all episodes, so it is independent of the sample's episode. It has its own generator, so
    the order of the training samples stays that of the normal fit.
    """
    original = policy.gather
    generator = torch.Generator().manual_seed(1_000_003 + seed)

    def gather(data, draw):
        batch = original(data, draw)
        frames = data[FRAMES + POLARIZATION]
        index = data[FRAME_INDEX][draw.to(data[FRAME_INDEX].device)]
        episodes, rest = divmod(len(frames), STEPS)
        if rest:
            raise ValueError("episodes must have 125 frames")
        donor = torch.randint(0, episodes, (len(index), 1), generator=generator).to(index.device)
        batch[POLARIZATION] = frames[donor * STEPS + index % STEPS].float()
        return batch

    policy.gather = gather
    return policy


def shuffle_rollout(policy, frames):
    """Replace live polarization with a random training episode at the same step, drawn again for every plan."""
    reset, observe = policy.reset, policy.observation_batch
    episodes, rest = divmod(len(frames), STEPS)
    if rest:
        raise ValueError("episodes must have 125 frames")
    state: dict[str, Any] = {}

    def start(seed=None):
        reset(seed)
        state.update(rng=np.random.default_rng([411, int(seed or 0)]), step=0)

    def observation_batch(packet, measurements, *, allow_dark=False):
        images = measurements["policy"]["images"]
        donor = frames[state["rng"].integers(episodes) * STEPS + state["step"]]
        if np.shape(images["polarization"]) != donor.shape:
            raise ValueError("polarization layout")
        state["step"] += REPLAN
        shown = {**measurements, "policy": {**measurements["policy"], "images": {**images, "polarization": donor}}}
        return observe(packet, shown, allow_dark=allow_dark)

    policy.reset, policy.observation_batch = start, observation_batch
    return policy


def settings(control, view, seed, extra=()):
    condition, dropped, _ = CONTROLS[control]
    return load_config(
        CONFIG,
        [
            f"sensors.challenge=raised-plastic-{view}",
            "eval.device=cuda",
            f"train.seed={seed}",
            f"policy.condition={condition}",
            "policy.options.modality_dropout=0.0",
            f"eval.conditions=[{condition}]",
            f"eval.drop_sensors={json.dumps(list(dropped))}",
            *extra,
        ],
    )


def layout(runs, out, control, view):
    """The control's own run folder. It links to the sealed demonstrations, which stay unchanged."""
    cell = f"raised-plastic-{view}"
    root = out / control / cell
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "control.json"
    if marker.is_file() and json.loads(marker.read_text()) != {"control": control}:
        raise ValueError(f"mixed controls: {root}")
    write_json(marker, {"control": control})
    for name in ("episodes", "episodes_heldout"):
        link = root / name
        if not link.exists():
            link.symlink_to((runs / cell / name).resolve(), target_is_directory=True)
    return RunLayout(root)


def checkpoint(run, config):
    return run.checkpoint("kitchen1", "physical", config.policy.condition, "act", config.checkpoint_key)


def fit(control, run, config):
    from sensor_sim.policies import factory
    from sensor_sim.training.trainer import train

    make = factory.make_policy

    def controlled(*args, **kwargs):
        policy: Any = make(*args, **kwargs)
        if control == "state_only":
            policy.set_missing(("rgb",))
            return policy
        return shuffle_training(policy, config.train_seed)

    with patch.object(factory, "make_policy", controlled):
        train(config, run, "kitchen1")


def rollouts(control, run, config, weights_run):
    """The production evaluation loop with the controlled policy."""
    from sensor_sim.envs.factory import make_env, make_sensor_session
    from sensor_sim.eval.evaluate import _evaluate
    from sensor_sim.policies.factory import load_policy
    from sensor_sim.scenes.provenance import require_provenance, scene_provenance
    from sensor_sim.training.jobs import weights_hash

    final = checkpoint(weights_run, config) / "final"
    metrics = json.loads((final / "metrics.json").read_text())
    provenance = scene_provenance(config, "kitchen1")
    require_provenance(provenance, metrics["provenance"], final / "metrics.json", required=True)
    if weights_hash(final) != metrics["weights_sha256"]:
        raise ValueError(f"weights changed: {final}")
    policy: Any = load_policy(final, device="cuda")
    policy.set_missing(config.eval.drop_sensors)
    if control != "state_only":
        with np.load(run.episodes("kitchen1") / "observations.npz") as archive:
            shuffle_rollout(policy, archive["physical_polarization"])
    with (
        closing(make_env(config, "kitchen1")) as env,
        closing(
            make_sensor_session(config, "kitchen1", run=run, job=f"eval-{control}-seed{config.eval_key}")
        ) as session,
    ):
        record = _evaluate(config, run, "kitchen1", policy, env, session, {"source": provenance, "target": provenance})
    # The evaluator does not know about controls. A file without this field is unfinished.
    path = run.eval_file("kitchen1", "physical", config.policy.condition, "act", config.eval_key)
    write_json(path, {**record, "control": control, "weights_sha256": metrics["weights_sha256"]})


def finished(path, control):
    return path.is_file() and json.loads(path.read_text()).get("control") == control


def step(action, control, view, seed, runs, out):
    """One fit or one evaluation. Isaac starts only once per process, so each gets its own."""
    run = layout(runs, out, control, view)
    config = settings(control, view, seed)
    # As the sensor-sim command does, so a control starts from the same weights as the normal policy.
    seed_everything(config.train_seed if action == "fit" else config.seed)
    if action == "fit":
        fit(control, run, config)
    else:
        rollouts(control, run, config, RunLayout(runs / f"raised-plastic-{view}") if control == "swapped" else run)


def run_all(runs, out):
    if not (runs / "verified.json").is_file():
        raise ValueError("the demonstrations are not sealed")
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    jobs = [
        (action, control, view, seed)
        for action in ("fit", "eval")
        for seed in SEEDS
        for control, (_, _, views) in CONTROLS.items()
        for view in views
        if (action, control) != ("fit", "swapped")
    ]
    for number, (action, control, view, seed) in enumerate(jobs):
        run = layout(runs, out, control, view)
        config = settings(control, view, seed)

        def ready(action=action, control=control, run=run, config=config):
            if action == "fit":
                return (checkpoint(run, config) / "final" / "metrics.json").is_file()
            path = run.eval_file("kitchen1", "physical", config.policy.condition, "act", config.eval_key)
            return finished(path, control)

        if ready():
            continue
        launcher = ["-m", "sensor_sim.cli.launch"] if action == "eval" else []
        command = [sys.executable, *launcher, __file__, action, runs, out, "--job", control, view, seed]
        name = f"{action}-{control}-{view}-seed{seed}"
        for attempt in (0, 1):
            started = time.monotonic()
            with (logs / f"{name}-{attempt}.log").open("w") as log:
                code = subprocess.run([str(a) for a in command], stdout=log, stderr=subprocess.STDOUT).returncode
            ok = code == 0 and ready()
            seconds = time.monotonic() - started
            print(f"event=control n={number + 1}/{len(jobs)} job={name} ok={int(ok)} s={seconds:.0f}", flush=True)
            if ok:
                break
        else:
            raise SystemExit(f"reason=job_failed job={name}")


def control_arrays(out, plan):
    """Arrays of shape (seed, view, start). The state-only result stands for both views."""
    result = {}
    for control, (condition, dropped, views) in CONTROLS.items():
        arrays = {m: np.full((len(SEEDS), len(VIEWS), len(plan["eval_ids"])), np.nan) for m in METRICS}
        for i, seed in enumerate(SEEDS):
            for j, view in enumerate(VIEWS):
                source = view if view in views else views[0]
                cell = f"raised-plastic-{source}"
                key = settings(control, source, seed).eval_key
                path = RunLayout(out / control / cell).eval_file("kitchen1", "physical", condition, "act", key)
                if not finished(path, control):
                    raise ValueError(f"incomplete: {path}")
                record = json.loads(path.read_text())
                scenes = {k: record["provenance"]["target"][k] for k in plan["cells"][cell]}
                if (
                    [e["seed"] for e in record["episodes"]] != plan["eval_ids"]
                    or scenes != plan["cells"][cell]
                    or record["study"]["train_seed"] != seed
                    or record["study"]["dropped"] != list(dropped)
                    or record["steps"] != STEPS
                ):
                    raise ValueError(f"evaluation mismatch: {path}")
                for metric in METRICS:
                    arrays[metric][i, j] = [e[metric] for e in record["episodes"]]
        result[control] = arrays
    return result


def report(main, controls, starts) -> dict[str, Any]:
    wins = {**{r: main[r]["success"] for r in ("rgb", "intact")}, **{c: a["success"] for c, a in controls.items()}}
    pairs = {
        "polarization_content": ("intact", "shuffled"),
        "extra_input_alone": ("shuffled", "rgb"),
        "reliance_at_test": ("intact", "swapped"),
        "rgb_over_state": ("rgb", "state_only"),
        "intact_over_state": ("intact", "state_only"),
    }
    direction = np.asarray(starts) % 4
    return dict(
        comparisons={name: paired(wins[a], wins[b], starts, shared=True) for name, (a, b) in pairs.items()},
        success={name: float(a.mean()) for name, a in wins.items()},
        success_by_direction={
            name: {d: float(a[..., direction == i].mean()) for i, d in enumerate(DIRECTIONS)}
            for name, a in wins.items()
        },
        mean_coverage={c: float(a["coverage"].mean()) for c, a in controls.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "report", "fit", "eval"))
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--job", nargs=3, metavar=("CONTROL", "VIEW", "SEED"), help="used by run")
    args = parser.parse_args()
    if args.action == "run":
        args.out.mkdir(parents=True, exist_ok=True)
        # The production lock keeps one GPU job at a time.
        with (args.runs / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_all(args.runs, args.out)
    elif args.action in ("fit", "eval"):
        if args.job is None:
            parser.error("fit and eval need --job")
        step(args.action, args.job[0], args.job[1], int(args.job[2]), args.runs, args.out)
    else:
        if args.plan is None:
            parser.error("report needs --plan")
        plan = json.loads(args.plan.read_text())
        main, _ = load(plan, args.runs, "plastic")
        result = report(main, control_arrays(args.out, plan), plan["eval_ids"])
        write_json(args.out / "controls.json", result, indent=2)
        print(json.dumps(result["comparisons"], indent=2))
