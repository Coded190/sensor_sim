"""Fine-tune SmolVLA on collected place_t episodes. Run with the LeRobot interpreter.

    $SENSOR_SIM_LEROBOT_PYTHON scripts/policy/train_smolvla.py --run-dir RUN --scene kitchen1 \
        --condition stereo --version physical --steps 12500

Reads ``<run>/episodes/<scene>/{transitions.json,observations.npz}`` written by
``sensor-sim collect``: the ``<version>_*`` policy images, the 8-D state, the
IMU and the expert's 5-D action. The LeRobot ``datasets`` extra is not needed:
batches are built here and passed through SmolVLA's own pre-processor.

Starts from ``lerobot/smolvla_base``. Each image sensor of ``--condition`` is
one camera (``policies/smolvla/cameras.py``) and the IMU extends the state.
``train_expert_only`` stays on, so the language model is frozen, but the SigLIP
vision encoder and its connector train (unless ``--freeze-vision``), so they can
adapt to images that are not RGB. A CUDA out-of-memory error exits with code 3.
Writes the LeRobot checkpoint to ``<checkpoint>/final/lerobot`` and, next to it,
the ``config.json`` that ``sensor_sim.policies.factory.load_policy`` reads.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT_OF_MEMORY_EXIT = 3


def _cameras_module():
    path = ROOT / "src" / "sensor_sim" / "policies" / "smolvla" / "cameras.py"
    spec = importlib.util.spec_from_file_location("smolvla_cameras", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAMERAS = _cameras_module()


def _task_text() -> str:
    namespace: dict = {}
    source = ROOT / "src" / "sensor_sim" / "policies" / "smolvla" / "configuration_smolvla.py"
    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), namespace)  # constants only
    return str(namespace["TASK_TEXT"])


def _episodes(run: Path, scene: str) -> Path:
    folder = run / "episodes" / scene
    if not (folder / "transitions.json").is_file() and (folder / "latest" / "transitions.json").is_file():
        folder = folder / "latest"
    return folder


def load_samples(run: Path, scene: str, version: str, condition: str, horizon: int):
    folder = _episodes(run, scene)
    rows = json.loads((folder / "transitions.json").read_text(encoding="utf-8"))
    observations = np.load(folder / "observations.npz")
    sensors, use_imu = CAMERAS.CONDITIONS[condition]
    images = {name: np.asarray(observations[f"{version}_{name}"], dtype=np.float32) for name in ("rgb", *sensors)}
    right = np.asarray(observations[f"{version}_stereo_right"], dtype=np.float32) if "stereo" in sensors else None
    cameras = {name: CAMERAS.camera_image(name, images, right) for name in CAMERAS.camera_names(sensors)}
    imu = np.asarray(observations[f"{version}_imu"], dtype=np.float32) if use_imu else None
    states = CAMERAS.smolvla_state(np.asarray([row["state"] for row in rows], dtype=np.float32), imu)
    actions = np.asarray([row.get("label", row["action"]) for row in rows], dtype=np.float32)
    chunks, pads = [], []
    offset = 0
    for _, episode in groupby(rows, key=lambda row: row.get("episode", 0)):
        length = len(list(episode))
        for start in range(length):
            end = min(start + horizon, length)
            chunk = np.zeros((horizon, actions.shape[1]), dtype=np.float32)
            chunk[: end - start] = actions[offset + start : offset + end]
            chunk[end - start :] = actions[offset + end - 1]  # hold the last action in the padded tail
            pad = np.zeros(horizon, dtype=bool)
            pad[end - start :] = True
            chunks.append(chunk)
            pads.append(pad)
        offset += length
    return cameras, states, np.stack(chunks), np.stack(pads), actions, len(rows)


def unfreeze_vision(policy) -> int:
    """Let SigLIP and its connector train while the language model stays frozen. Returns their size."""
    vlm = policy.model.vlm_with_expert
    vlm.freeze_vision_encoder = False
    policy.config.freeze_vision_encoder = False
    model = vlm.get_vlm_model()
    count = 0
    for module in (model.vision_model, model.connector):
        for param in module.parameters():
            param.requires_grad = True
            count += param.numel()
    return count


def _stats(values: np.ndarray) -> dict[str, torch.Tensor]:
    flat = values.reshape(-1, values.shape[-1]).astype(np.float64)
    std = flat.std(axis=0)
    std[std < 1e-6] = 1.0
    return {
        "mean": torch.tensor(flat.mean(axis=0), dtype=torch.float32),
        "std": torch.tensor(std, dtype=torch.float32),
        "min": torch.tensor(flat.min(axis=0), dtype=torch.float32),
        "max": torch.tensor(flat.max(axis=0), dtype=torch.float32),
        "count": torch.tensor([flat.shape[0]]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--scene", default="kitchen1")
    parser.add_argument("--version", default="physical", choices=("physical", "fast"))
    parser.add_argument("--condition", default="s0_rgb", choices=tuple(CAMERAS.CONDITIONS))
    parser.add_argument("--freeze-vision", action="store_true", help="keep SigLIP frozen (the out-of-memory fallback)")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base", default="lerobot/smolvla_base")
    parser.add_argument("--n-action-steps", type=int, default=8)
    args = parser.parse_args()

    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = _task_text()

    policy = SmolVLAPolicy.from_pretrained(args.base)
    config = policy.config
    horizon = int(config.chunk_size)
    cameras, states, chunks, pads, actions, transitions = load_samples(
        args.run_dir, args.scene, args.version, args.condition, horizon
    )
    config.input_features = {"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(states.shape[1],))}
    for name, frames in cameras.items():
        config.input_features[CAMERAS.IMAGE_PREFIX + name] = PolicyFeature(
            type=FeatureType.VISUAL, shape=tuple(frames.shape[1:])
        )
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(actions.shape[1],))}
    config.n_action_steps = int(args.n_action_steps)
    config.device = device
    stats = {"observation.state": _stats(states), "action": _stats(actions)}
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=stats)
    vision_parameters = 0 if args.freeze_vision else unfreeze_vision(policy)
    policy.to(device)
    policy.train()
    trainable = [param for param in policy.parameters() if param.requires_grad]
    print(
        f"event=smolvla_setup condition={args.condition} version={args.version} cameras={','.join(cameras)} "
        f"state_dim={states.shape[1]} vision={'frozen' if args.freeze_vision else 'trainable'} "
        f"trainable={sum(param.numel() for param in trainable)}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-10)

    count = states.shape[0]
    started = time.perf_counter()
    last = float("nan")
    for step in range(args.steps):
        draw = rng.integers(0, count, size=min(args.batch_size, count))
        batch = {CAMERAS.IMAGE_PREFIX + name: torch.from_numpy(frames[draw]) for name, frames in cameras.items()}
        batch["observation.state"] = torch.from_numpy(states[draw])
        batch["action"] = torch.from_numpy(chunks[draw])
        batch["task"] = [task] * len(draw)
        try:
            processed = preprocessor(batch)
            processed["action_is_pad"] = torch.from_numpy(pads[draw]).to(device)
            loss, _info = policy.forward(processed)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        except torch.cuda.OutOfMemoryError:
            print(
                f"event=smolvla_out_of_memory step={step} condition={args.condition} "
                f"vision={'frozen' if args.freeze_vision else 'trainable'}",
                flush=True,
            )
            sys.exit(OUT_OF_MEMORY_EXIT)
        torch.nn.utils.clip_grad_norm_(trainable, 10.0)
        optimizer.step()
        last = float(loss.detach())
        if step % 100 == 0 or step + 1 == args.steps:
            print(f"event=smolvla_train step={step} loss={last:.6g}", flush=True)

    policy.eval()
    folder = (
        args.run_dir
        / "checkpoints"
        / args.scene
        / args.version
        / args.condition
        / "smolvla"
        / f"seed{args.seed}"
        / "final"
    )
    lerobot_dir = folder / "lerobot"
    lerobot_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(lerobot_dir)
    preprocessor.save_pretrained(lerobot_dir)
    postprocessor.save_pretrained(lerobot_dir)
    client = {
        "type": "smolvla",
        "condition": args.condition,
        "chunk": int(args.n_action_steps),
        "action_dim": int(actions.shape[1]),
        "state_dim": int(states.shape[1]),
        "checkpoint": lerobot_dir.name,  # relative to this folder; load_policy resolves it
        "task": task,
    }
    (folder / "config.json").write_text(json.dumps(client, indent=2) + "\n", encoding="utf-8")
    (folder / "stats.json").write_text("{}\n", encoding="utf-8")
    torch.save({}, folder / "model.pt")
    metrics = {
        "policy": "smolvla",
        "scene": args.scene,
        "version": args.version,
        "condition": args.condition,
        "cameras": list(cameras),
        "state_dim": int(states.shape[1]),
        "vision_encoder": "frozen" if args.freeze_vision else "trainable",
        "vision_parameters": int(vision_parameters),
        "steps": args.steps,
        "loss": last,
        "train_seconds": time.perf_counter() - started,
        "transitions": transitions,
        "chunk_size": horizon,
        "trainable_parameters": int(sum(param.numel() for param in trainable)),
        "base": args.base,
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"event=smolvla_checkpoint path={folder} loss={last:.6g}", flush=True)


if __name__ == "__main__":
    main()
