"""Measure how well frozen image features give the T pose on demonstrations that no policy trained on.

    uv run python scripts/experiments/rq1_pose_probe.py BANK RUNS OUT.json --cells raised-plastic-left raised-plastic-right
    uv run python scripts/experiments/rq1_pose_probe.py ... --roles rgb intact dropout

A ridge model is fitted on the training demonstrations. Its penalty is chosen on the validation episodes and its error
is measured on the test episodes. Without ``--roles`` the features come from ImageNet trunks, so no policy is needed.

Two targets are measured, because the sampler puts the T 100-125 mm behind the goal on the goal's own axis:

hand  T pose relative to the fingertips. The visible goal outline nearly gives this away, see the ``goal`` features.
goal  T pose relative to the goal. The outline says nothing about it before contact, so this needs sight of the T.

Phases are fitted separately. ``reset`` is the first eight steps, where the hand pose does not depend on the T. Later
in ``approach`` the expert is already heading for the T, so the hand pose gives hints.
"""

import argparse
import gzip
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from sensor_sim.policies.encoders.data import FRAME_INDEX
from sensor_sim.policies.factory import load_policy, make_policy
from sensor_sim.runs import RunLayout
from sensor_sim.tasks.place_t.expert import pinch_world
from sensor_sim.training.probe import frame_table, ridge_pose_probe
from sensor_sim.training.trainer import _load_folder, _samples
from sensor_sim.utils.files import write_json

if __package__:
    from scripts.experiments.raised_bank import decode
    from scripts.experiments.rq1_analysis import ROLES
else:
    from raised_bank import decode
    from rq1_analysis import ROLES

STEPS = 125
RESET_STEPS = 8
STRIDE = 4
BATCH = 64
SPLITS = ("episodes", "probe_validation", "heldout")
PHASES = ("reset", "approach", "push")


def relative(xy, yaw, origin, heading):
    """x and y in metres, then sin and cos, of a planar pose in the frame at ``origin`` turned by ``heading``."""
    delta = np.asarray(xy) - np.asarray(origin)
    c, s = np.cos(heading), np.sin(heading)
    turn = np.asarray(yaw) - heading
    return np.column_stack(
        (c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1], np.sin(turn), np.cos(turn))
    )


def poses(bank, seeds):
    """Hand and goal pose of every stored frame, from the frozen physics packets."""
    out = {"hand": [], "hand_yaw": [], "goal": [], "goal_yaw": [], "t": []}
    for seed in seeds:
        with gzip.open(bank / f"{seed}.json.gz", "rt") as f:
            packets = json.load(f, object_hook=decode)["packets"][:STEPS]
        for p in packets:
            hand = np.asarray(p["hand_pose"])
            out["hand"].append(pinch_world(hand)[:2])
            out["hand_yaw"].append(np.arctan2(hand[1, 1], hand[0, 1]))
            out["goal"].append(p["goal"][:2])
            out["goal_yaw"].append(p["goal_yaw"])
            out["t"].append(p["t_position"])
    return {k: np.asarray(v) for k, v in out.items()}


class Split:
    """Selected frames of one split with targets, phases and features that use no image."""

    def __init__(self, bank, folder, scene="kitchen1"):
        self.folder, self.scene = folder, scene
        self.rows, observations = _load_folder(folder, scene)
        observations.close()
        table = frame_table(self.rows)
        step, touched = table["step"], table["touched"]
        if len(step) % STEPS or not np.array_equal(step, np.arange(len(step)) % STEPS):
            raise ValueError("expected whole episodes")
        self.seeds = np.array([r["seed"] for r in self.rows])
        pose = poses(bank, self.seeds[::STEPS].tolist())
        t = np.array([r["t_position"] for r in self.rows])
        if not np.allclose(t, pose["t"], atol=1e-6):
            raise ValueError("bank and demonstrations differ")
        yaw = np.array([r["t_yaw"] for r in self.rows])
        self.targets = {
            "hand": relative(t[:, :2], yaw, pose["hand"], pose["hand_yaw"]),
            "goal": relative(t[:, :2], yaw, pose["goal"], pose["goal_yaw"]),
        }
        state = np.array([r["state"] for r in self.rows])
        goal = relative(pose["goal"], pose["goal_yaw"], pose["hand"], pose["hand_yaw"])
        self.step = step
        thin = step % STRIDE == 0
        self.phase = {
            "reset": step < RESET_STEPS,
            "approach": (step >= RESET_STEPS) & ~touched & thin,
            "push": touched & thin,
        }
        self.used = np.flatnonzero(np.any(list(self.phase.values()), axis=0))
        self.plain = {
            "mean": np.zeros((len(step), 1)),
            "state": state,
            "goal": goal,
            "goal_state": np.hstack((goal, state)),
        }

    @torch.inference_mode()
    def features(self, policy, fit=False):
        """4 x 4 pooled trunk features of the used frames. Other frames stay NaN, so using one fails."""
        _, observations = _load_folder(self.folder, self.scene)
        with observations:
            data = policy.episode_dataset(observations, _samples(policy, self.rows), version="physical")
        if not np.array_equal(data[FRAME_INDEX][:, -1].numpy(), np.arange(len(self.rows))):
            raise ValueError("expected one sample per frame")
        if fit:
            with torch.inference_mode(False), torch.no_grad():
                policy.prepare_training(data)
        policy.eval()
        device = next(policy.parameters()).device
        result: dict[str, np.ndarray] = {}
        for start in range(0, len(self.used), BATCH):
            index = self.used[start : start + BATCH]
            batch = policy.gather(data, torch.as_tensor(index))
            inputs = policy.inputs({k: v.to(device) for k, v in batch.items()})
            maps = policy.model.stems({name: inputs[name][:, -1] for name in policy.image_names})
            for name, value in maps.items():
                pooled = torch.nn.functional.adaptive_avg_pool2d(value.float(), (4, 4)).flatten(1).cpu().numpy()
                result.setdefault(name, np.full((len(self.rows), pooled.shape[1]), np.nan))[index] = pooled
        return result

    def shuffled(self, values, seed=411):
        """Each frame's features come from a random episode of this split at the same step."""
        rng = np.random.default_rng(seed)
        donor = rng.integers(len(values) // STEPS, size=len(values))
        # A frame may have no features when its episode was in another phase at that step. Draw those again.
        source = donor * STEPS + self.step
        bad = np.isnan(values[source]).any(axis=1) & ~np.isnan(values).any(axis=1)
        while bad.any():
            source[bad] = rng.integers(len(values) // STEPS, size=int(bad.sum())) * STEPS + self.step[bad]
            bad = np.isnan(values[source]).any(axis=1) & ~np.isnan(values).any(axis=1)
        return values[source]


def measure(splits, vectors):
    """Error per test episode for every feature set, target and phase."""
    report: dict[str, Any] = {}
    for frame in ("hand", "goal"):
        for phase in PHASES:
            block = report.setdefault(frame, {}).setdefault(phase, {})
            for name in vectors[0]:
                parts = []
                for split, values in zip(splits, vectors, strict=True):
                    keep = split.phase[phase]
                    picked = values[name][keep]
                    if not np.isfinite(picked).all():
                        raise ValueError(f"missing features: {name}")
                    parts.append((picked, split.targets[frame][keep], split.seeds[keep], np.zeros(keep.sum(), bool)))
                result = ridge_pose_probe(*parts)
                rows = [r for r in result["episodes"] if r["phase"] == "all"]
                block[name] = dict(
                    alpha=result["alpha"],
                    position_mm=float(np.mean([r["position_mm"] for r in rows])),
                    yaw_deg=float(np.mean([r["yaw_deg"] for r in rows])),
                    episodes={r["episode"]: [r["position_mm"], r["yaw_deg"]] for r in rows},
                )
    return report


def image_vectors(split, features):
    """Every image alone and joined, the same with shuffled frames, and the features without an image."""
    if len(features) > 1:
        features = {**features, "+".join(features): np.hstack(list(features.values()))}
    shuffled = {f"{name}_shuffled": split.shuffled(value) for name, value in features.items()}
    return {**split.plain, **features, **shuffled}


def compare(blocks, a, b, frame, phase, metric):
    """Mean of b's error minus a's, over blocks, for each test quartet. Positive means ``a`` is better."""
    column = ("position_mm", "yaw_deg").index(metric)
    quartets: dict[int, list[float]] = {}
    for block in blocks:
        x, y = (block[frame][phase][name]["episodes"] for name in (a, b))
        for seed in x:
            quartets.setdefault(int(seed) // 4, []).append(y[seed][column] - x[seed][column])
    effects = [float(np.mean(v)) for _, v in sorted(quartets.items())]
    return dict(mean=float(np.mean(effects)), quartets=effects, better=bool(min(effects) > 0))


def encoder(role, runs, cell, seed):
    if role == "imagenet":
        return cast(Any, make_policy("act", condition="stokes", pretrained_stems=True))
    condition, dropout, _ = ROLES[role]
    key = f"{seed}" + (f"-dropout{dropout:g}" if dropout else "")
    return cast(Any, load_policy(RunLayout(runs / cell).checkpoint("kitchen1", "physical", condition, "act", key)))


def run(bank, runs, out, cells, roles, seeds):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report: dict[str, Any] = {"cells": {}, "comparisons": {}}
    for cell in cells:
        layout = RunLayout(runs / cell)
        splits = [Split(bank, getattr(layout, name)("kitchen1")) for name in SPLITS]
        ids = [set(s.seeds.tolist()) for s in splits]
        report["episodes"] = [len(i) for i in ids]
        for role in roles:
            for seed in (0,) if role == "imagenet" else seeds:
                policy = encoder(role, runs, cell, seed).to(device)
                features = [s.features(policy, fit=role == "imagenet" and i == 0) for i, s in enumerate(splits)]
                vectors = [image_vectors(s, f) for s, f in zip(splits, features, strict=True)]
                report["cells"][f"{cell}/{role}/{seed}"] = measure(splits, vectors)
                print(f"event=probe cell={cell} role={role} seed={seed}", flush=True)
    for role in roles:
        blocks = [v for k, v in report["cells"].items() if k.split("/")[1] == role]
        names = set(blocks[0]["goal"]["reset"])
        pairs = [(n, f"{n}_shuffled") for n in ("rgb", "polarization") if n in names]
        pairs += [(n, "mean") for n in ("rgb", "polarization") if n in names]
        pairs += [(n, "goal_state") for n in ("rgb", "polarization") if n in names]
        if "rgb+polarization" in names:
            pairs += [("polarization", "rgb"), ("rgb+polarization", "rgb")]
        report["comparisons"][role] = {
            f"{a} vs {b}": {
                f"{frame}/{phase}/{metric}": compare(blocks, a, b, frame, phase, metric)
                for frame in ("goal", "hand")
                for phase in PHASES
                for metric in ("position_mm", "yaw_deg")
            }
            for a, b in pairs
        }
    write_json(out, report, indent=1)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bank", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cells", nargs="+", required=True)
    parser.add_argument("--roles", nargs="+", choices=("imagenet", "rgb", "intact", "dropout"), default=["imagenet"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    run(args.bank, args.runs, args.out, args.cells, args.roles, args.seeds)
