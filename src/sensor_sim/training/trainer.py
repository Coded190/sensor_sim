"""Train a policy on one scene's collected episodes (behaviour cloning of the scripted expert)."""

from __future__ import annotations

import json
import shutil
import time
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from sensor_sim.config import ExperimentConfig
from sensor_sim.errors import ClosedLoopError
from sensor_sim.policies.base import ACTION, OBS_IMAGE
from sensor_sim.runs import RunLayout
from sensor_sim.utils.events import event_line


def load_episodes(run: RunLayout, scene: str) -> tuple[list[dict], np.lib.npyio.NpzFile]:
    folder = run.episodes(scene)
    source = folder / "transitions.json"
    arrays = folder / "observations.npz"
    if not source.is_file() or not arrays.is_file():
        event_line("sensor_missing", scene=scene, path=str(arrays))
        raise FileNotFoundError(f"reason=episodes_missing path={folder}; run `sensor-sim collect` first")
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not rows:
        raise ClosedLoopError(f"reason=empty_episodes path={source}")
    if any(int(row.get("view_matched", 0)) != 1 for row in rows):
        event_line("view_mismatch", scene=scene)
        raise ClosedLoopError("reason=view_mismatch")
    return rows, np.load(arrays)


def train(config: ExperimentConfig, run: RunLayout, scene: str) -> Path:
    """Fit ``config.policy`` on ``config.policy.version`` sensors; return the checkpoint directory."""
    from sensor_sim.policies.factory import make_policy

    rows, observations = load_episodes(run, scene)
    policy = make_policy(config.policy.type, condition=config.policy.condition, **config.policy.options)
    samples = []
    offset = 0
    for _, episode in groupby(rows, key=lambda row: row.get("episode", 0)):
        episode_rows = list(episode)
        samples.extend(policy.training_samples(episode_rows, offset=offset))
        offset += len(episode_rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    event_line("train_device", device=str(device))
    with observations:
        data = policy.episode_dataset(observations, samples, version=config.policy.version)
    rgb = data.get(f"{OBS_IMAGE}.rgb")
    rgb_max = None if rgb is None else float(rgb.abs().max())
    data = {key: value.to(device) for key, value in data.items()}
    policy.to(device)
    policy.prepare_training(data)
    optimizer = policy.make_optimizer(float(config.train.lr))
    total = int(config.train.steps)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: policy.lr_factor(step, total))
    folder = run.checkpoint(scene, config.policy.version, config.policy.condition, config.policy.type, config.seed)
    count = int(data[ACTION].shape[0])
    batch_size = min(int(config.train.batch_size), count)
    started = time.perf_counter()
    last = 0.0
    seed = int(np.random.SeedSequence(config.seed).generate_state(1, dtype=np.uint64)[0])
    sampler = torch.Generator().manual_seed(seed)
    clip = float(getattr(policy.config, "grad_clip_norm", 0.0))
    policy.train()
    for step in range(int(config.train.steps)):
        draw = torch.randint(0, count, (batch_size,), generator=sampler)
        batch = policy.gather(data, draw)
        images = batch.get(f"{OBS_IMAGE}.rgb")
        if images is not None and float(images.abs().max()) <= 1e-8:
            event_line("zero_image", step=step)
            raise ClosedLoopError("reason=zero_image")
        loss, _info = policy(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip > 0.0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), clip)
        optimizer.step()
        schedule.step()
        last = float(loss.detach())
        if config.train.save_every and (step + 1) % int(config.train.save_every) == 0:
            _save_intermediate(policy, folder, step + 1, int(config.train.keep_last))
    policy.eval()
    folder = policy.save_pretrained(folder / "final")
    metrics = {
        "policy": config.policy.type,
        "scene": scene,
        "version": config.policy.version,
        "condition": config.policy.condition,
        **policy.training_metadata(),
        "steps": int(config.train.steps),
        "loss": last,
        "train_seconds": time.perf_counter() - started,
        "transitions": len(rows),
        "chunks": len(samples),
        "rgb_max": rgb_max,
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    event_line(
        "train",
        scene=scene,
        steps=config.train.steps,
        loss=last,
        version=config.policy.version,
        condition=config.policy.condition,
        rgb_max=rgb_max,
    )
    return folder


def _save_intermediate(policy, folder: Path, step: int, keep_last: int) -> None:
    """``<checkpoint>/steps/<step>``; only the newest ``keep_last`` are kept."""
    policy.save_pretrained(folder / "steps" / f"{step:08d}")
    saved = sorted((folder / "steps").iterdir())
    for old in saved[: max(0, len(saved) - keep_last)]:
        shutil.rmtree(old)
