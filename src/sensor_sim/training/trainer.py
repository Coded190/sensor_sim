"""Train a policy on one scene's collected episodes (behaviour cloning of the scripted expert)."""

from __future__ import annotations

import json
import shutil
import time
from itertools import groupby
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from sensor_sim.config import ExperimentConfig
from sensor_sim.envs.capture import require_inputs
from sensor_sim.errors import ClosedLoopError
from sensor_sim.policies.base import ACTION, OBS_IMAGE
from sensor_sim.policies.encoders.data import FRAME_INDEX, FRAMES
from sensor_sim.runs import RunLayout
from sensor_sim.sensors.policy_inputs import LAYOUT_VERSION
from sensor_sim.training.identity import ACT_SEMANTICS, check_act_checkpoint, split_identity
from sensor_sim.training.jobs import training_plan, weights_hash
from sensor_sim.training.log import (
    LOG_NAME,
    TrainLog,
    dataset_identity,
    environment,
    grad_norm,
    optimizer_summary,
    require_layout,
    write_model,
)
from sensor_sim.training.probe import Probe, run_probes
from sensor_sim.training.restart import restore, save_boundary
from sensor_sim.utils.events import event_line
from sensor_sim.utils.files import write_json


def load_episodes(run: RunLayout, scene: str) -> tuple[list[dict], np.lib.npyio.NpzFile]:
    return _load_folder(run.episodes(scene), scene)


def _load_folder(folder: Path, scene: str) -> tuple[list[dict], np.lib.npyio.NpzFile]:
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


class FirstFrames:
    """The first ``count`` frames of every array of an open ``observations.npz``."""

    def __init__(self, arrays: np.lib.npyio.NpzFile, count: int) -> None:
        self.arrays, self.count = arrays, int(count)

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key][: self.count]

    def __enter__(self) -> FirstFrames:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        self.arrays.close()


def first_episodes(rows: list[dict], observations, count: int) -> tuple[list[dict], FirstFrames]:
    """The first ``count`` demos, frames included, so the normalization statistics see only those too."""
    names = list(dict.fromkeys(row.get("episode", 0) for row in rows))
    if count > len(names):
        raise ValueError(f"reason=too_few_demos wanted={count} collected={len(names)}")
    kept = set(names[:count])
    chosen = [row for row in rows if row.get("episode", 0) in kept]
    if chosen != rows[: len(chosen)]:
        raise ValueError("reason=episodes_not_contiguous")
    return chosen, FirstFrames(observations, len(chosen))


def _samples(policy, rows: list[dict]) -> list[dict]:
    samples = []
    offset = 0
    for _, episode in groupby(rows, key=lambda row: row.get("episode", 0)):
        episode_rows = list(episode)
        samples.extend(policy.training_samples(episode_rows, offset=offset))
        offset += len(episode_rows)
    return samples


def _probes(config: ExperimentConfig, run: RunLayout, scene: str, policy, data: dict, rows: list[dict]) -> list[Probe]:
    """The training demos and, when the run has them, the held-out demos."""
    if not config.train.probe_every or FRAME_INDEX not in data:
        return []
    probes = [Probe("train", data, rows)]
    folder = run.heldout(scene)
    if not (folder / "transitions.json").is_file():
        event_line("heldout_missing", path=str(folder))
        return probes
    require_layout(dataset_identity(folder)["input_layout"], LAYOUT_VERSION, folder)
    held_rows, observations = _load_folder(folder, scene)
    with observations:
        require_inputs(observations, config.policy.version, config.policy.condition)
        held = policy.episode_dataset(observations, _samples(policy, held_rows), version=config.policy.version)
    return [*probes, Probe("heldout", held, held_rows)]


def _probe_line(step: int, report: dict) -> None:
    fields = {}
    for name, block in report.items():
        for axis, value in (block["all"].get("mae") or {}).items():
            fields[f"{name}_{axis}"] = value
    last = report[list(report)[-1]]
    for name, change in (last.get("sensitivity") or {}).items():
        fields[f"uses_{name}_mm"] = change["xy_mm"]
    event_line("train_probe", step=step, **fields)


def train(config: ExperimentConfig, run: RunLayout, scene: str) -> Path:
    """Fit ``config.policy`` on ``config.policy.version`` sensors; return the checkpoint directory."""
    from sensor_sim.policies.factory import make_policy
    from sensor_sim.scenes.provenance import require_provenance, scene_provenance

    provenance = scene_provenance(config, scene)
    for folder in (run.episodes(scene), run.heldout(scene)):
        summary = folder / "collect_summary.json"
        if summary.is_file() or folder == run.episodes(scene):
            record = json.loads(summary.read_text()) if summary.is_file() else {}
            require_provenance(provenance, record.get("provenance"), summary, required=config.require_scene_provenance)
            recorded_content = record.get("dataset_sha256")
            if recorded_content and dataset_identity(folder)["sha256"] != recorded_content:
                raise ClosedLoopError(f"reason=dataset_content_mismatch artifact={summary}")
    recipe = config.recipe()
    rows, observations = load_episodes(run, scene)
    require_inputs(observations, config.policy.version, config.policy.condition)
    if config.train.episodes:
        rows, observations = first_episodes(rows, observations, int(config.train.episodes))
    dataset = dataset_identity(run.episodes(scene))
    require_layout(dataset["input_layout"], LAYOUT_VERSION, run.episodes(scene))
    split = split_identity(rows, run.heldout(scene))
    folder = run.checkpoint(
        scene, config.policy.version, config.policy.condition, config.policy.type, config.checkpoint_key
    )
    plan = training_plan(config, run, scene, provenance)
    restart = folder / "restart.pt"
    destination = folder / "final"
    previous_metrics = destination / "metrics.json"
    if previous_metrics.is_file():
        previous = json.loads(previous_metrics.read_text())
        require_provenance(
            provenance, previous.get("provenance"), previous_metrics, required=config.require_scene_provenance
        )
        if config.require_scene_provenance and previous.get("dataset") != dataset:
            raise ClosedLoopError(f"reason=checkpoint_dataset_mismatch artifact={previous_metrics}")
        if config.policy.type == "act":
            check_act_checkpoint(previous, previous_metrics)
            if previous.get("plan") != plan or config.train.resume:
                raise ClosedLoopError("reason=completed_or_incompatible_training")
            if previous.get("split") != split:
                raise ClosedLoopError("reason=checkpoint_split_mismatch")
            if previous.get("weights_sha256") != weights_hash(destination):
                raise ClosedLoopError("reason=training_artifact_mismatch")
            observations.close()
            event_line("train_reused", path=str(destination))
            return destination
    elif config.policy.type == "act" and destination.exists():
        raise ClosedLoopError("reason=incomplete_final use a fresh run")
    policy = make_policy(config.policy.type, condition=config.policy.condition, **config.policy.options)
    samples = _samples(policy, rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Convolutions only. TF32 in matrix products (torch.backends.cuda.matmul) made attention fail with
    # CUBLAS_STATUS_INTERNAL_ERROR and illegal addresses in tests/test_run_logs.py (torch 2.15, CUDA 13.2, RTX 5080).
    torch.backends.cudnn.allow_tf32 = True
    event_line("train_device", device=str(device))
    with observations:
        data = policy.episode_dataset(cast(Any, observations), samples, version=config.policy.version)
    rgb = data.get(f"{OBS_IMAGE}.rgb", data.get(f"{FRAMES}{OBS_IMAGE}.rgb"))
    rgb_max = None if rgb is None else float(rgb.abs().max())
    data = {key: value.to(device) for key, value in data.items()}
    policy.to(device)
    policy.prepare_training(data)
    optimizer = policy.make_optimizer(float(recipe.lr))
    total = int(recipe.steps)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: policy.lr_factor(step, total))
    count = int(data[ACTION].shape[0])
    batch_size = min(int(recipe.batch_size), count)
    started = time.perf_counter()
    last = 0.0
    seed = int(np.random.SeedSequence(config.train_seed).generate_state(1, dtype=np.uint64)[0])
    sampler = torch.Generator().manual_seed(seed)
    clip = float(getattr(policy.config, "grad_clip_norm", 0.0))
    probes = _probes(config, run, scene, policy, data, rows)
    # Publish the ACT log, weights and metadata in a single directory rename.
    final = folder / ".training" if config.policy.type == "act" else destination
    first, log_state = 0, None
    if config.train.resume:
        if not restart.exists():
            raise ClosedLoopError("reason=missing_restart")
        first, log_state = restore(restart, plan, policy, optimizer, schedule, sampler)
        event_line("train_resumed", step=first)
    elif restart.exists():
        raise ClosedLoopError("reason=unfinished_training use train.resume=true or a fresh run")
    log = TrainLog(final / LOG_NAME, every=int(config.train.log_every), resume=log_state)
    policy.train()
    report: dict = {}
    approach = int(config.policy.options.get("approach_steps", 0)) if config.policy.type == "act" else 0
    if approach:
        if (
            not 0 < approach < 125
            or count != len(rows)
            or any(int(row["episode"]) != int(rows[i - i % 125]["episode"]) for i, row in enumerate(rows))
            or count % 125
        ):
            raise ValueError("approach sampling needs full 125-step demonstrations")
        pool = torch.cat((torch.arange(count), torch.arange(count).reshape(-1, 125)[:, :approach].flatten()))
    for step in range(first, int(recipe.steps)):
        draw = torch.randint(0, len(pool) if approach else count, (batch_size,), generator=sampler)
        if approach:
            draw = pool[draw]
        batch = policy.gather(data, draw)
        images = batch.get(f"{OBS_IMAGE}.rgb")
        if images is not None and float(images.abs().max()) <= 1e-8:
            event_line("zero_image", step=step)
            raise ClosedLoopError("reason=zero_image")
        loss, info = policy(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip > 0.0:
            norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), clip))
        else:
            norm = grad_norm(policy.parameters())
        lr = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
        last = float(loss.detach())
        done = step + 1 == int(recipe.steps)
        if not np.isfinite(last):
            log.write("train", step + 1, loss=last, grad_norm=norm, lr=lr)
            event_line("loss_not_finite", step=step, loss=last, grad_norm=norm)
            raise ClosedLoopError(f"reason=loss_not_finite step={step}")
        if not log.step(step, {"loss": last, **info}, grad_norm=norm, lr=lr, clip=clip) and done:
            log.flush(step, lr)
        if (step + 1) % (10 * log.every) == 0:
            event_line("train_step", step=step + 1, loss=last, grad_norm=norm, lr=lr)
        if probes and (done or step == 0 or (step + 1) % int(config.train.probe_every) == 0):
            probe_started = time.perf_counter()
            with log.paused():
                report = run_probes(policy, probes)
            log.write("probe", step + 1, seconds=round(time.perf_counter() - probe_started, 2), **report)
            _probe_line(step + 1, report)
        if config.train.save_every and (step + 1) % int(config.train.save_every) == 0:
            _save_intermediate(policy, folder, step + 1, int(config.train.keep_last), provenance)
            if not done:
                save_boundary(restart, plan, step + 1, policy, optimizer, schedule, sampler, log)
    require_provenance(provenance, scene_provenance(config, scene), final, required=True)
    policy.eval()
    folder = policy.save_pretrained(final)
    summary = write_model(
        folder,
        policy,
        inputs={key: list(value.shape[1:]) for key, value in data.items()},
        observation_keys=list(getattr(policy, "frame_keys", ())),
        training_horizon=int(policy.training_chunk_size()),
    )
    metrics = {
        "policy": config.policy.type,
        "scene": scene,
        "version": config.policy.version,
        "condition": config.policy.condition,
        **policy.training_metadata(),
        "steps": int(recipe.steps),
        "loss": last,
        "train_seconds": time.perf_counter() - started,
        "transitions": len(rows),
        "demos": len({row.get("episode", 0) for row in rows}),
        "dataset": dataset,
        "plan": plan,
        "weights_sha256": weights_hash(folder),
        "split": split,
        **({"training_semantics": ACT_SEMANTICS} if config.policy.type == "act" else {}),
        "input_layout": LAYOUT_VERSION,
        "provenance": provenance,
        "chunks": len(samples),
        "rgb_max": rgb_max,
        "parameters": summary["parameters"],
        "trainable_parameters": summary["trainable_parameters"],
        "hyperparameters": {
            "lr": float(recipe.lr),
            "batch_size": batch_size,
            "seed": int(config.train_seed),
            "grad_clip_norm": clip,
            "optimizer": optimizer_summary(optimizer),
            "policy": vars(policy.config),
        },
        "environment": environment(),
        "probe": report,
    }
    write_json(folder / "metrics.json", metrics, indent=2)
    if folder != destination:
        folder.rename(destination)
        folder = destination
    restart.unlink(missing_ok=True)
    event_line(
        "train",
        scene=scene,
        steps=recipe.steps,
        loss=last,
        version=config.policy.version,
        condition=config.policy.condition,
        rgb_max=rgb_max,
    )
    return folder


def _save_intermediate(policy, folder: Path, step: int, keep_last: int, provenance: dict) -> None:
    """``<checkpoint>/steps/<step>``; only the newest ``keep_last`` are kept."""
    step_dir = folder / "steps" / f"{step:08d}"
    policy.save_pretrained(step_dir)
    write_json(step_dir / "metrics.json", {"provenance": provenance, "input_layout": LAYOUT_VERSION})
    saved = sorted((folder / "steps").iterdir())
    for old in saved[: max(0, len(saved) - keep_last)]:
        shutil.rmtree(old)
