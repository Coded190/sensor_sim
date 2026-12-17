"""Freeze Isaac packets once for paired reduced-contrast capture. Run under cli.launch."""

import argparse
import fcntl
import gzip
import hashlib
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from sensor_sim.config import load_config
from sensor_sim.envs.closed_loop import clip_policy_action
from sensor_sim.envs.factory import make_env, make_task
from sensor_sim.scenes.provenance import scene_provenance
from sensor_sim.sim.directional import split_seed
from sensor_sim.utils.files import atomic_path, write_json

CONFIG = Path("configs/experiments/kitchen1-raised.yaml")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(a):
    if isinstance(a, np.ndarray):
        return dict(array=a.tolist(), dtype=a.dtype.str)
    if isinstance(a, np.generic):
        return a.item()
    raise TypeError(type(a))


def decode(d):
    if set(d) == {"array", "dtype"}:
        return np.asarray(d["array"], dtype=d["dtype"])
    return d


def identity(dev):
    cfg = load_config(CONFIG, [f"task.development_starts={str(dev).lower()}"])
    p = scene_provenance(cfg, "kitchen1")
    files = [
        "sim/isaac/backend.py",
        "sim/isaac/__init__.py",
        "envs/closed_loop.py",
        "tasks/place_t/expert.py",
        "robots/franka/control.py",
        "envs/factory.py",
    ]
    return dict(
        dev=dev,
        scene=p["scene_sha256"],
        observations=p["observations_sha256"],
        config=digest(CONFIG),
        source={f: digest(Path("src/sensor_sim") / f) for f in files},
        bank=digest(Path(__file__)),
    )


def save_trial(env, task, seed, folder):
    p = env.reset(seed)
    reset_state = hashlib.sha256(np.asarray(p["state"]).tobytes()).hexdigest()
    packets = [p]
    actions = []
    for _ in range(125):
        a = clip_policy_action(task.expert_action(p))
        p = env.step(a)
        actions.append(a)
        packets.append(p)
    pose = env.predicate_pose()
    result = dict(
        seed=seed,
        reset_state=reset_state,
        success=bool(task.success(pose)),
        direction=p["episode_start"]["direction"],
        **task.metrics(pose),
    )
    path = folder / f"{seed}.json.gz"
    with atomic_path(path) as tmp, gzip.open(tmp, "wt", compresslevel=2) as f:
        json.dump(dict(packets=packets, actions=actions, pose=pose), f, default=encode, allow_nan=False)
    result["sha256"] = digest(path)
    write_json(folder / f"{seed}.json", result)
    return result


def complete_quartet(rows, *, training):
    from sensor_sim.sim.directional import DIRECTIONS

    first = rows[0]["seed"]
    if (
        first % 4
        or [r["seed"] for r in rows] != list(range(first, first + 4))
        or tuple(r["direction"] for r in rows) != DIRECTIONS
        or len({r["reset_state"] for r in rows}) != 1
    ):
        raise ValueError("unpaired reset quartet")
    if training and not all(r["success"] for r in rows):
        return []
    return [r["seed"] for r in rows]


PRODUCTION_COUNTS = {"train_pool": 52, "probe_validation": 8, "probe_test": 20}


def bank(folder, dev, screens=None):
    from raised_gate import screen_hashes

    checks = {} if dev else screen_hashes(screens)
    key = identity(dev)
    pin = folder / "identity.json"
    if pin.exists() and json.loads(pin.read_text()) != key:
        raise ValueError("physics drift")
    if not pin.exists() and list(folder.glob("*.json")):
        raise ValueError("missing bank identity")
    write_json(pin, key)
    cfg = load_config(CONFIG, [f"task.development_starts={str(dev).lower()}"])
    task = make_task(cfg)
    splits = [("screen_dev", 2)] if dev else list(PRODUCTION_COUNTS.items())
    manifest = {}
    with closing(make_env(cfg, "kitchen1")) as env:
        for split, n in splits:
            kept = []
            attempts = []
            for i in range(100 if split == "train_pool" else n):
                seed = split_seed(split, i)
                path = folder / f"{seed}.json"
                row = json.loads(path.read_text()) if path.exists() else save_trial(env, task, seed, folder)
                if row["seed"] != seed or digest(folder / f"{seed}.json.gz") != row["sha256"]:
                    raise ValueError("corrupt trial")
                attempts.append(row)
                if dev:
                    kept.append(seed)
                elif len(attempts) % 4 == 0:
                    kept.extend(complete_quartet(attempts[-4:], training=split == "train_pool"))
                print(f"event=bank seed={seed} kept={len(kept)} success={row['success']}", flush=True)
                if len(kept) == n:
                    break
            if len(kept) != n:
                raise ValueError("unbalanced training pool")
            manifest[split] = dict(attempts=attempts, kept=kept)
    if identity(dev) != key:
        raise ValueError("physics drift")
    write_json(folder / "bank.json", dict(identity=key, splits=manifest, screens=checks), indent=2)


class Replay:
    def __init__(self, folder, rows):
        self.folder = folder
        self.checksums = {r["seed"]: r["sha256"] for r in rows}

    def reset(self, seed):
        path = self.folder / f"{seed}.json.gz"
        if digest(path) != self.checksums[seed]:
            raise ValueError("trace drift")
        with gzip.open(path, "rt") as f:
            self.data = json.load(f, object_hook=decode)
        self.index = 0
        self.episode_start = self.packet()["episode_start"]
        if self.episode_start["seed"] != seed:
            raise ValueError("start drift")
        return self.packet()

    def packet(self):
        return self.data["packets"][self.index]

    def step(self, action):
        if not np.array_equal(action, self.data["actions"][self.index]):
            raise ValueError("expert drift")
        self.index += 1
        return self.packet()

    def predicate_pose(self):
        if self.index != len(self.data["actions"]):
            raise ValueError("short replay")
        return self.data["pose"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--screens", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    with (args.folder / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank(args.folder, args.dev, args.screens)
