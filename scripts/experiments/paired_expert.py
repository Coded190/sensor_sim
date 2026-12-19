"""Compare experts on identical starts and freeze a separate withdrawal demonstration bank."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import raised_bank as bank
from visible_t import Withdraw, config

from sensor_sim.envs.closed_loop import clip_policy_action
from sensor_sim.envs.factory import make_env, make_task
from sensor_sim.sim.directional import split_seed
from sensor_sim.training.jobs import code_hash
from sensor_sim.utils.files import write_json


def test_pair(env, task, seed):
    rows = []
    starts = []
    for expert in (task.expert_action, Withdraw()):
        p = env.reset(seed)
        starts.append(
            json.dumps(
                [p["episode_start"], p["state"], p["t_position"], p["t_yaw"]], sort_keys=True, default=bank.encode
            )
        )
        peak = 0.0
        for _ in range(125):
            p = env.step(clip_policy_action(expert(p)))
            peak = max(peak, task.metrics(env.predicate_pose())["coverage"])
        pose = env.predicate_pose()
        rows.append(dict(seed=seed, success=bool(task.success(pose)), peak=peak, **task.metrics(pose)))
    if starts[0] != starts[1]:
        raise ValueError("expert start mismatch")
    return rows


def freeze(env, task, folder, source, identity):
    folder.mkdir(exist_ok=True)
    pin = folder / "identity.json"
    if pin.exists() and json.loads(pin.read_text()) != identity:
        raise ValueError("withdrawal bank mismatch")
    write_json(pin, identity)
    task.expert_action = Withdraw()
    splits = {}
    for key, n in (("train_pool", 104), ("probe_validation", 8), ("probe_test", 20)):
        # Keep the first 52 exactly paired with the original policy. Only new
        # quartets may be filtered for successful demonstrations.
        old = source["splits"][key]["kept"]
        candidates = list(old)
        if key == "train_pool":
            candidates.extend(split_seed(key, i, "kitchen1-offset-v4") for i in range(76, 300))
        attempts = []
        kept = []
        for seed in candidates:
            path = folder / f"{seed}.json"
            r = json.loads(path.read_text()) if path.exists() else bank.save_trial(env, task, seed, folder)
            if r["seed"] != seed or bank.digest(folder / f"{seed}.json.gz") != r["sha256"]:
                raise ValueError("expert trace drift")
            attempts.append(r)
            if len(attempts) % 4 == 0:
                block = bank.complete_quartet(attempts[-4:], training=key == "train_pool")
                if not block and seed in old:
                    raise ValueError("paired withdrawal demonstration failed")
                kept.extend(block)
            if len(kept) == n:
                break
        if len(kept) != n or kept[: len(old)] != old:
            raise ValueError("paired split mismatch")
        splits[key] = dict(kept=kept, attempts=attempts)
    write_json(folder / "bank.json", dict(identity=identity, splits=splits), indent=2)


def run(root, source):
    import visible_t

    cfg = config("left")
    task = make_task(cfg)
    identity = dict(
        controller=bank.digest(Path(visible_t.__file__)),
        script=bank.digest(Path(__file__)),
        code=code_hash(),
        original=bank.digest(source),
    )
    if identity["original"] != json.loads((root / "original/study.json").read_text())["bank"]:
        raise ValueError("source mismatch")
    with closing(make_env(cfg, "kitchen1")) as env:
        pairs = []
        for seed in range(70000, 70128):
            pairs.append(test_pair(env, task, seed))
            write_json(root / "expert-partial.json", pairs)
        a, b = np.array([[int(r["success"]) for r in pair] for pair in pairs]).T
        counts = dict(original=int(a.sum()), withdraw=int(b.sum()), wins=int((b > a).sum()), losses=int((a > b).sum()))
        write_json(root / "expert.json", dict(identity=identity, counts=counts, pairs=pairs), indent=2)
        if b.sum() >= 116 and b.sum() >= a.sum():
            freeze(env, task, root / "bank", json.loads(source.read_text()), identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    a = parser.parse_args()
    run(a.root, a.source)
