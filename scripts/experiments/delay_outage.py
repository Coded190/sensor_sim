"""Roll out trained policies while physics advances during a fixed delay, or while polarization drops out.

    uv run python -m sensor_sim.cli.launch scripts/experiments/delay_outage.py ROOT OUT.jsonl --cell raised-plastic-left

Run each cell in its own process. Isaac starts only once per process.

The delay is imposed in control ticks of 50 ms. It is an assumption, not a measured latency. A plan computed from the
image at tick t starts at tick t + delay, and the robot holds still before the first plan arrives. Lost polarization
uses the mask that dropout training uses. Starts come from the unused end of the training pool, so the reserved
evaluation starts stay out. Finished rollouts in OUT are kept, so the same command resumes.
"""

import argparse
import fcntl
import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np

CONFIG = Path("configs/experiments/kitchen1-raised.yaml")
CHUNK = 8
STEPS = 125
STARTS = range(22500, 22516)
RECIPES = {"rgb": ("s0_rgb", 0.0), "intact": ("stokes", 0.0), "dropout": ("stokes", 0.3)}
# Condition: delay in ticks and the loss pattern.
CONDITIONS = {
    "delay0": (0, "none"),
    "delay2": (2, "none"),
    "delay4": (4, "none"),
    "intermittent": (0, "intermittent"),
    "burst": (0, "burst"),
    "absent": (0, "absent"),
}


def lost(pattern, tick):
    """Whether the plan made at ``tick`` has no polarization. Plans are made every eight ticks."""
    return {
        "none": False,
        "intermittent": tick in (16, 56, 96),
        "burst": 32 <= tick < 56,
        "absent": True,
    }[pattern]


def action_at(plans, tick, delay):
    """The action for ``tick`` from the newest plan that has arrived, or a hold before the first one."""
    ready = [(source, chunk) for source, chunk in plans if source + delay <= tick]
    if not ready:
        return np.zeros(5)
    source, chunk = ready[-1]
    return chunk[tick - source - delay]


def rollout(env, session, policy, task, seed, reads, delay, pattern):
    from sensor_sim.envs.closed_loop import clip_policy_action
    from sensor_sim.eval.evaluate import sync_observation

    start = env.reset(seed)["episode_start"]
    policy.reset(seed)
    session.begin_episode(seed)
    plans, sensor, model = [], [], []
    for tick in range(STEPS):
        if tick % CHUNK == 0:
            policy.set_missing(("polarization",) if lost(pattern, tick) else ())
            t0 = time.perf_counter()
            obs = sync_observation(session, env.packet(), "physical", reads)
            t1 = time.perf_counter()
            batch = policy.observation_batch(obs.packet, obs.pair["physical"], allow_dark=False)
            chunk = policy.predict_action_chunk(batch)[0].detach().cpu().numpy()
            model.append(time.perf_counter() - t1)
            sensor.append(t1 - t0)
            if len(chunk) != CHUNK or not np.isfinite(chunk).all():
                raise ValueError("bad action chunk")
            plans.append((tick, chunk))
        env.step(clip_policy_action(action_at(plans, tick, delay)))
    pose = env.predicate_pose()
    metrics = task.metrics(pose)
    return dict(
        direction=start["direction"],
        success=int(task.success(pose)),
        **{k: float(metrics[k]) for k in ("coverage", "position_error_m", "yaw_error_deg")},
        sensor_s=float(np.median(sensor)),
        model_s=float(np.median(model)),
    )


def run(root, out, cells, seeds):
    from sensor_sim.config import load_config
    from sensor_sim.envs.factory import make_env, make_sensor_session, make_task
    from sensor_sim.policies.factory import load_policy
    from sensor_sim.runs import RunLayout
    from sensor_sim.scenes.provenance import require_provenance, scene_provenance
    from sensor_sim.training.jobs import weights_hash

    keys = ("cell", "train_seed", "recipe", "condition", "seed")
    done = {}
    if out.is_file():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done[tuple(row[k] for k in keys)] = row["weights"]
    with out.open("a") as stream:
        for cell in cells:
            base = load_config(CONFIG, [f"sensors.challenge={cell}"])
            with closing(make_env(base, "kitchen1")) as env, closing(make_sensor_session(base, "kitchen1")) as session:
                task = make_task(base)
                for train_seed in seeds:
                    for recipe, (condition, dropout) in RECIPES.items():
                        cfg = load_config(
                            CONFIG,
                            [
                                f"sensors.challenge={cell}",
                                f"train.seed={train_seed}",
                                f"policy.condition={condition}",
                                f"policy.options.modality_dropout={dropout}",
                            ],
                        )
                        run_folder = RunLayout(root / cell)
                        folder = run_folder.checkpoint("kitchen1", "physical", condition, "act", cfg.checkpoint_key)
                        final = folder / "final"
                        stored = json.loads((final / "metrics.json").read_text())
                        path = final / "metrics.json"
                        require_provenance(scene_provenance(cfg, "kitchen1"), stored["provenance"], path, required=True)
                        weights = weights_hash(final)
                        if weights != stored["weights_sha256"]:
                            raise ValueError(f"weights changed: {final}")
                        policy = load_policy(final, device="cuda")
                        reads = ("rgb",) if condition == "s0_rgb" else ("rgb", "polarization")
                        for name, (delay, pattern) in CONDITIONS.items():
                            if recipe == "rgb" and pattern != "none":
                                continue  # it never reads polarization
                            for seed in STARTS:
                                key = (cell, train_seed, recipe, name, seed)
                                if key in done:
                                    if done[key] != weights:
                                        raise ValueError(f"stale rollout: {key}")
                                    continue
                                row = rollout(env, session, policy, task, seed, reads, delay, pattern)
                                row = dict(zip(keys, key, strict=True)) | row | dict(weights=weights)
                                print(json.dumps(row, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=(0, 1, 2))
    args = parser.parse_args()
    with args.out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.root, args.out, [args.cell], args.seeds)
