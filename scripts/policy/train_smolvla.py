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
the ``config.json`` that ``sensor_sim.policies.factory.load_policy`` reads, plus
the same ``metrics.json``, ``train_log.jsonl``, ``model.json`` and
``architecture.txt`` as the other policies (``training/log.py``).
"""

from __future__ import annotations

import argparse
import contextlib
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


def _module(name: str, *parts: str):
    path = ROOT.joinpath("src", "sensor_sim", *parts)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAMERAS = _module("smolvla_cameras", "policies", "smolvla", "cameras.py")
LOG = _module("sensor_sim_training_log", "training", "log.py")
LAYOUT_VERSION = _module("sensor_sim_policy_inputs", "sensors", "policy_inputs.py").LAYOUT_VERSION
PROBE_SAMPLES = 64  # one pass over them takes seconds: ten flow steps through the whole model
PROBE_BATCH = 32
CONTACT_N = 1.0e-4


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


def load_samples(folder: Path, version: str, condition: str, horizon: int):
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
    return cameras, states, np.stack(chunks), np.stack(pads), actions, rows


class Probe:
    """Offline checks on fixed frames, the SmolVLA counterpart of ``training/probe.py``.

    The input swaps run only after the last step, because each one costs a full pass.
    """

    def __init__(self, samples: tuple, use_imu: bool) -> None:
        self.cameras, self.states, self.chunks, self.pads, _actions, rows = samples
        self.use_imu = use_imu
        episodes = np.array([row.get("episode", 0) for row in rows])
        names = list(dict.fromkeys(episodes.tolist()))
        members = [np.flatnonzero(episodes == name) for name in names]
        partner = np.zeros(len(rows), dtype=np.int64)
        touched = np.zeros(len(rows), dtype=bool)
        for index, mine in enumerate(members):
            other = members[(index + 1) % len(members)]
            partner[mine] = other[np.minimum(np.arange(len(mine)), len(other) - 1)]
            force = np.array([float(rows[i].get("hand_contact_n", 0.0)) for i in mine])
            touched[mine] = np.maximum.accumulate(force > CONTACT_N)
        self.several = len(members) > 1
        count = min(PROBE_SAMPLES, len(rows))
        self.picked = np.unique(np.linspace(0, len(rows) - 1, count).round().astype(np.int64))
        self.partner, self.touched = partner[self.picked], touched[self.picked]

    def _predict(self, policy, pre, post, task: str, executed: int, swap: str | None = None) -> np.ndarray:
        torch.manual_seed(0)  # the same flow noise for every pass
        out = []
        for start in range(0, len(self.picked), PROBE_BATCH):
            mine, other = self.picked[start : start + PROBE_BATCH], self.partner[start : start + PROBE_BATCH]
            batch = {
                CAMERAS.IMAGE_PREFIX + name: torch.from_numpy(frames[other if swap == name else mine])
                for name, frames in self.cameras.items()
            }
            state = self.states[mine].copy()
            joints = state.shape[1] - 6 if self.use_imu else state.shape[1]
            if swap == "state":
                state[:, :joints] = self.states[other][:, :joints]
            if swap == "imu":
                state[:, joints:] = self.states[other][:, joints:]
            batch["observation.state"] = torch.from_numpy(state)
            batch["task"] = [task] * len(mine)
            chunk = policy.predict_action_chunk(pre(batch))[:, :executed]
            out.append(post(chunk).detach().float().cpu().numpy())
        return np.concatenate(out)

    def measure(self, policy, pre, post, task: str, executed: int, sensitivity: bool) -> dict:
        axes = ("x_mm", "y_mm", "z_mm", "yaw_mrad")
        predicted = self._predict(policy, pre, post, task, executed)
        valid = ~self.pads[self.picked, :executed]
        error = predicted - self.chunks[self.picked, :executed]

        def summary(mask: np.ndarray) -> dict:
            picked = error[mask][:, :4] * 1e3
            if not len(picked):
                return {}
            return {
                "mae": dict(zip(axes, np.abs(picked).mean(axis=0).round(4).tolist(), strict=True)),
                "bias": dict(zip(axes, picked.mean(axis=0).round(4).tolist(), strict=True)),
                "n": len(picked),
            }

        report = {
            "all": summary(valid),
            "approach": summary(valid & ~self.touched[:, None]),
            "push": summary(valid & self.touched[:, None]),
        }
        if sensitivity and self.several:
            report["sensitivity"] = {}
            for name in (*self.cameras, *(("imu",) if self.use_imu else ()), "state"):
                change = np.abs(self._predict(policy, pre, post, task, executed, name) - predicted)[valid] * 1e3
                report["sensitivity"]["rgb" if name == "wrist" else name] = {
                    "xy_mm": round(float(change[:, :2].mean()), 4),
                    "yaw_mrad": round(float(change[:, 3].mean()), 4),
                }
        return report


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


class ImageFeatures:
    """What the frozen SigLIP and its connector make of every training image, computed once.

    The images are never augmented, so each pass over the demos would compute the same features again.
    They stay in system memory (about 730 MiB per camera for 50 demos); a batch is copied at each step.
    """

    def __init__(self, policy, cameras: dict[str, np.ndarray], device: str, batch: int = 64) -> None:
        self.policy, self.device = policy, device
        encode = policy.model.vlm_with_expert.embed_image
        self.features: list[torch.Tensor] = []
        with torch.no_grad():
            for name in policy.config.image_features:
                frames = cameras[name.removeprefix(CAMERAS.IMAGE_PREFIX)]
                parts = []
                for start in range(0, len(frames), batch):
                    part = torch.from_numpy(frames[start : start + batch]).to(device)
                    images, _masks = policy.prepare_images({name: part})
                    parts.append(encode(images[0]).cpu())
                self.features.append(torch.cat(parts))
        torch.cuda.empty_cache()  # the encoder's batches are larger than a training step needs

    @contextlib.contextmanager
    def batch(self, draw: np.ndarray):
        """Inside this block the policy's forward pass reads the stored features of samples ``draw``."""
        index = torch.from_numpy(draw)
        picked = [part[index].to(self.device) for part in self.features]
        mask = torch.ones(len(draw), dtype=torch.bool, device=self.device)
        vlm = self.policy.model.vlm_with_expert
        self.policy.prepare_images = lambda _batch: (picked, [mask] * len(picked))
        vlm.embed_image = lambda features: features
        try:
            yield
        finally:
            del self.policy.prepare_images, vlm.embed_image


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
    parser.add_argument("--version", default="physical", choices=("physical", "approximate"))
    parser.add_argument("--condition", default="s0_rgb", choices=tuple(CAMERAS.CONDITIONS))
    parser.add_argument("--freeze-vision", action="store_true", help="keep SigLIP frozen (the out-of-memory fallback)")
    parser.add_argument(
        "--cache-features",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="with a frozen SigLIP, encode every image once and not at every step",
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base", default="lerobot/smolvla_base")
    parser.add_argument("--n-action-steps", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--probe-every", type=int, default=2500, help="steps between offline checks; 0 is off")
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
    episodes = _episodes(args.run_dir, args.scene)
    dataset = LOG.dataset_identity(episodes)
    LOG.require_layout(dataset["input_layout"], LAYOUT_VERSION, episodes)
    samples = load_samples(episodes, args.version, args.condition, horizon)
    cameras, states, chunks, pads, actions, rows = samples
    transitions = len(rows)
    use_imu = CAMERAS.CONDITIONS[args.condition][1]
    probes = {"train": Probe(samples, use_imu)} if args.probe_every else {}
    held = args.run_dir / "episodes_heldout" / args.scene
    if probes and (held / "transitions.json").is_file():
        probes["heldout"] = Probe(load_samples(held, args.version, args.condition, horizon), use_imu)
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
    # SmolVLA's own preset: AdamW with betas (0.9, 0.95), then a linear warmup and a cosine decay
    # to 2.5e-6, which LeRobot shortens in proportion when the run has fewer than 30 000 steps.
    config.optimizer_lr = args.lr
    optimizer = config.get_optimizer_preset().build(trainable)
    schedule = config.get_scheduler_preset().build(optimizer, args.steps)
    clip = float(config.optimizer_grad_clip_norm)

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
    log = LOG.TrainLog(folder / LOG.LOG_NAME, every=args.log_every)
    report: dict = {}

    count = states.shape[0]
    started = time.perf_counter()
    features = ImageFeatures(policy, cameras, device) if args.freeze_vision and args.cache_features else None
    if features:
        size = sum(part.nbytes for part in features.features) / 2**20
        print(f"event=smolvla_features mib={size:.0f} seconds={time.perf_counter() - started:.1f}", flush=True)
    last = float("nan")
    for step in range(args.steps):
        draw = rng.integers(0, count, size=min(args.batch_size, count))
        batch: dict = {"observation.state": torch.from_numpy(states[draw])}
        if features is None:
            batch |= {CAMERAS.IMAGE_PREFIX + name: torch.from_numpy(frames[draw]) for name, frames in cameras.items()}
        batch["action"] = torch.from_numpy(chunks[draw])
        batch["task"] = [task] * len(draw)
        try:
            processed = preprocessor(batch)
            processed["action_is_pad"] = torch.from_numpy(pads[draw]).to(device)
            with features.batch(draw) if features else contextlib.nullcontext():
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
        norm = float(torch.nn.utils.clip_grad_norm_(trainable, clip))
        lr = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
        last = float(loss.detach())
        done = step + 1 == args.steps
        if not np.isfinite(last):
            log.write("train", step + 1, loss=last, grad_norm=norm, lr=lr)
            raise SystemExit(f"event=smolvla_loss_not_finite step={step} loss={last} grad_norm={norm}")
        if not log.step(step, {"loss": last}, grad_norm=norm, lr=lr, clip=clip) and done:
            log.flush(step, lr)
        if probes and (done or step == 0 or (step + 1) % args.probe_every == 0):
            policy.eval()
            probe_started = time.perf_counter()
            with log.paused(), LOG.isolated_rng(), torch.no_grad():
                report = {
                    name: probe.measure(
                        policy,
                        preprocessor,
                        postprocessor,
                        task,
                        args.n_action_steps,
                        done and name == list(probes)[-1],
                    )
                    for name, probe in probes.items()
                }
            policy.train()
            log.write("probe", step + 1, seconds=round(time.perf_counter() - probe_started, 2), **report)
            print(f"event=train_probe step={step + 1} report={json.dumps(report, separators=(',', ':'))}", flush=True)
        if step % 100 == 0 or step + 1 == args.steps:
            print(f"event=smolvla_train step={step} loss={last:.6g}", flush=True)

    policy.eval()
    LOG.write_model(
        folder,
        policy,
        inputs={name: list(frames.shape[1:]) for name, frames in cameras.items()},
        training_horizon=horizon,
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
        "dataset": dataset,
        "input_layout": LAYOUT_VERSION,
        "chunk_size": horizon,
        "trainable_parameters": int(sum(param.numel() for param in trainable)),
        "base": args.base,
        "parameters": int(sum(param.numel() for param in policy.parameters())),
        "hyperparameters": {
            "lr": args.lr,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "grad_clip_norm": clip,
            "optimizer": LOG.optimizer_summary(optimizer),
            "policy": json.loads(json.dumps(vars(config), default=str)),
        },
        "environment": LOG.environment(),
        "probe": report,
    }
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"event=smolvla_checkpoint path={folder} loss={last:.6g}", flush=True)


if __name__ == "__main__":
    main()
