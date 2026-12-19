"""Measure object-pose information available in a frozen ACT checkpoint."""

import argparse
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from sensor_sim.policies.base import OBS_STATE
from sensor_sim.policies.encoders.data import FRAME_INDEX
from sensor_sim.policies.encoders.modules import SensorStems
from sensor_sim.policies.factory import load_policy
from sensor_sim.scenes.placement import load_placement
from sensor_sim.sim.base import room_pose
from sensor_sim.training.probe import PROBE_BATCH, frame_table, ridge_pose_probe
from sensor_sim.training.trainer import _load_folder, _samples
from sensor_sim.utils.files import write_json


@torch.inference_mode()
def features(policy, folder: Path, version: str, *, limit: int, scene: str):
    rows, observations = _load_folder(folder, scene)
    with observations:
        dataset = policy.episode_dataset(observations, _samples(policy, rows), version=version)
    current = dataset[FRAME_INDEX][:, -1].numpy()
    selected = np.unique(np.linspace(0, len(current) - 1, min(limit, len(current))).round().astype(np.int64))
    indices = current[selected]
    extracted = {}

    def capture(_module, _inputs, maps):
        for name, value in maps.items():
            pooled = torch.nn.functional.adaptive_avg_pool2d(value.float(), (4, 4)).flatten(1)
            extracted.setdefault(name, []).append(pooled.cpu().numpy())

    hooks = [module.register_forward_hook(capture) for module in policy.modules() if isinstance(module, SensorStems)]
    try:
        for position in range(0, len(selected), PROBE_BATCH):
            draw = torch.as_tensor(selected[position : position + PROBE_BATCH])
            batch = policy.gather(dataset, draw)
            extracted.setdefault("arm_state", []).append(batch[OBS_STATE].flatten(1).numpy())
            policy.predict_action_chunk(batch)
    finally:
        for hook in hooks:
            hook.remove()
    base = room_pose(dict(load_placement(scene)))["base"]
    yaw = np.asarray([rows[index]["t_yaw"] for index in indices]) - np.arctan2(base[1, 0], base[0, 0])
    positions = np.asarray([rows[index]["t_position"] for index in indices])
    xy = ((positions - base[:3, 3]) @ base[:3, :3])[:, :2]
    target = np.column_stack((xy, np.sin(yaw), np.cos(yaw)))
    table = frame_table(rows)
    seeds = np.asarray([rows[index]["seed"] for index in indices], dtype=int)
    vectors = {name: np.concatenate(parts) for name, parts in extracted.items()}
    images = [value for name, value in vectors.items() if name != "arm_state"]
    vectors["fused_images"] = np.concatenate(images, axis=1)
    vectors["training_mean"] = np.ones((len(indices), 1))
    return vectors, target, seeds, table["touched"][indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "train", "validation", "test", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--scene", default="kitchen1")
    args = parser.parse_args()
    policy = cast(Any, load_policy(args.checkpoint))
    if policy.name != "act":
        parser.error("this probe requires an ACT checkpoint")
    policy.eval()
    metrics = json.loads((args.checkpoint / "metrics.json").read_text())
    splits = [
        features(policy, folder, metrics["version"], limit=limit, scene=args.scene)
        for folder, limit in ((args.train, 1024), (args.validation, 1024), (args.test, 4096))
    ]
    seeds = [set(split[2]) for split in splits]
    if any(left & right for index, left in enumerate(seeds) for right in seeds[index + 1 :]):
        parser.error("training, validation and test episode seeds overlap")
    measured = {
        name: ridge_pose_probe(*[(vectors[name], labels, ids, touched) for vectors, labels, ids, touched in splits])
        for name in splits[0][0]
    }
    for report in measured.values():
        rows = report["episodes"]
        report["summary"] = {
            phase: {
                metric: {
                    "median": float(np.median([row[metric] for row in rows if row["phase"] == phase])),
                    "p90": float(np.quantile([row[metric] for row in rows if row["phase"] == phase], 0.9)),
                }
                for metric in ("position_mm", "yaw_deg")
            }
            for phase in sorted({row["phase"] for row in rows})
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "checkpoint": str(args.checkpoint),
            "coordinate_frame": "robot_base",
            "episode_seeds": [sorted(int(seed) for seed in group) for group in seeds],
            "probes": measured,
        },
        indent=2,
    )


if __name__ == "__main__":
    main()
