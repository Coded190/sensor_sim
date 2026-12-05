"""Build a place_t observation from a chosen scene and a chosen sensor set.

A run is one RGB trunk plus any of stereo, polarization, iToF, and events,
and an optional IMU added to the state token. Stokes is the polarization
image. The ViT output projections and the IMU map start at zero, so a run
that loads an RGB checkpoint matches that checkpoint on the first forward.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sensor_sim.policy.mvp_deliverables import coarse_from_beauty, stokes_from_beauty
from sensor_sim.policy.nets import IMAGE_SENSORS, PolicyNet, load_rgb_weights
from sensor_sim.policy.place_t_log import event_line
from sensor_sim.policy.resource_log import CellSampler
from sensor_sim.policy.rss_train import chunk_success, expert_chunk
from sensor_sim.policy.sensor_methods import (
    FAST,
    PHYSICAL,
    disparity_from_depth,
    homodyne_phase,
    imu_from_positions,
    quantize,
    stokes_policy_image,
    trajectory_from_expert,
    v2e_counts,
)
from sensor_sim.policy.sensor_metrics import depth_to_policy, event_image

SCENES = ("kitchen1", "diningroom", "ultramodern")
POLICY_IMAGE = 128
_IMAGE_OF = {"stokes": "polarization", "polarization": "polarization"}


def parse_scenes(text: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in text.split(",") if part.strip())
    if not names:
        raise ValueError("reason=no_scenes")
    unknown = [name for name in names if name not in SCENES]
    if unknown:
        raise ValueError(f"reason=unknown_scene {','.join(unknown)}")
    return names


def parse_sensor_sets(text: str) -> tuple[dict, ...]:
    """``s0_rgb,stereo+imu`` is two runs. A plus joins sensors inside one run."""
    runs = []
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        pieces = tuple(name.strip() for name in token.split("+") if name.strip())
        images = []
        use_imu = False
        for name in pieces:
            if name in ("s0_rgb", "rgb"):
                continue
            if name == "imu":
                use_imu = True
                continue
            image = _IMAGE_OF.get(name, name)
            if image not in IMAGE_SENSORS:
                raise ValueError(f"reason=unknown_sensor {name}")
            if image not in images:
                images.append(image)
        label = "+".join(pieces)
        runs.append({"name": label, "images": tuple(images), "use_imu": use_imu})
    if not runs:
        raise ValueError("reason=no_sensors")
    return tuple(runs)


def fit_image(image: np.ndarray, size: int) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    height, width = image.shape[:2]
    rows = np.linspace(0, height - 1, size).astype(np.int64)
    cols = np.linspace(0, width - 1, size).astype(np.int64)
    return np.ascontiguousarray(image[rows][:, cols])


def _luma(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, dtype=np.float64).mean(axis=-1)


def _stokes_image(stokes: dict[str, np.ndarray]) -> np.ndarray:
    s0 = np.maximum(stokes["s0"], 1e-4)
    channels = [np.clip(stokes[name] / s0, -1.0, 1.0) * 0.5 + 0.5 for name in ("s1", "s2", "s3")]
    return np.stack(channels, axis=-1).astype(np.float32)


def encode_sensor(name: str, rgb: np.ndarray, previous: np.ndarray, eye_b: np.ndarray | None) -> np.ndarray:
    """One policy image in ``[0, 1]``, H×W×3."""
    if name == "polarization":
        return _stokes_image(stokes_from_beauty(rgb))
    if name == "stereo":
        if eye_b is not None:
            depth = np.abs(rgb.astype(np.float64) - eye_b.astype(np.float64)).mean(axis=-1)
        else:
            luma = _luma(rgb)
            depth = np.zeros_like(luma)
            depth[:, 1:] = np.abs(luma[:, 1:] - luma[:, :-1])
        return depth_to_policy(depth)
    if name == "itof":
        luma = _luma(rgb)
        blurred = luma.copy()
        blurred[1:-1, 1:-1] = (
            luma[:-2, 1:-1] + luma[2:, 1:-1] + luma[1:-1, :-2] + luma[1:-1, 2:]
        ) / 4.0
        return depth_to_policy(blurred)
    if name == "events":
        delta = _luma(rgb) - _luma(previous)
        positive = np.clip(delta, 0.0, None)
        negative = np.clip(-delta, 0.0, None)
        timestamp = np.linspace(0.0, 1.0, rgb.shape[0], dtype=np.float64)[:, None]
        timestamp = np.broadcast_to(timestamp, positive.shape)
        return event_image(positive, negative, timestamp).astype(np.float32)
    raise ValueError(f"reason=unknown_sensor {name}")


def encode_version(
    name: str,
    version: str,
    rgb: np.ndarray,
    previous: np.ndarray,
    eye_b: np.ndarray | None,
    state6: np.ndarray,
    measurement: dict | None = None,
    expert: np.ndarray | None = None,
) -> dict:
    """Fast or physical observation for one sensor.

    Image sensors return ``image`` as H×W×3 in ``[0, 1]``. IMU returns a
    6-vector. ``version`` is ``fast`` or ``physical``. A physical image sensor
    requires a Mitsuba measurement. A beauty-PNG stand-in raises.
    """
    if version not in ("fast", "physical"):
        raise ValueError(f"reason=unknown_version {version}")
    if name not in PHYSICAL:
        raise ValueError(f"reason=unknown_sensor {name}")
    definition = PHYSICAL[name] if version == "physical" else FAST[name]
    if name == "polarization":
        if version == "physical":
            stokes = _require_measurement(measurement, "stokes", definition)
            image = stokes_policy_image(stokes)
        else:
            image = _stokes_image(coarse_from_beauty(rgb))
        return {"image": image, "imu": None, "definition": definition}
    if name == "stereo":
        if version == "physical":
            distance = _require_measurement(measurement, "distance_m", definition)
            depth = disparity_from_depth(distance)
        else:
            luma = _luma(rgb)
            depth = np.zeros_like(luma)
            depth[:, 4:] = np.abs(luma[:, 4:] - luma[:, :-4])
        return {"image": depth_to_policy(depth), "imu": None, "definition": definition}
    if name == "itof":
        luma = _luma(rgb)
        if version == "physical":
            distance = _require_measurement(measurement, "distance_m", definition)
            depth = homodyne_phase(distance)
        else:
            depth = np.zeros_like(luma)
            depth[:, 1:] = np.abs(luma[:, 1:] - luma[:, :-1])
        return {"image": depth_to_policy(depth), "imu": None, "definition": definition}
    if name == "events":
        if version == "physical":
            luminance = _require_measurement(measurement, "luminance", definition)
            positive, negative = v2e_counts(luminance)
        else:
            delta = _luma(rgb) - _luma(previous)
            positive = (delta > 0.05).astype(np.float64)
            negative = (delta < -0.05).astype(np.float64)
        timestamp = np.linspace(0.0, 1.0, positive.shape[0], dtype=np.float64)[:, None]
        timestamp = np.broadcast_to(timestamp, positive.shape)
        return {"image": event_image(positive, negative, timestamp).astype(np.float32), "imu": None, "definition": definition}
    positions, yaws = _imu_trajectory(state6, expert)
    signal = imu_from_positions(positions, yaws, dt_s=1.0 / 20.0)
    if version == "fast":
        signal = quantize(signal)
    return {"image": None, "imu": signal, "definition": definition}


def _require_measurement(measurement: dict | None, key: str, definition: str):
    """Physical sensors carry a Mitsuba product. A missing product is a shortcut."""
    if not measurement or measurement.get("definition") != definition or key not in measurement:
        raise ValueError(f"reason=physical_shortcut definition={definition} key={key}")
    return measurement[key]


def _imu_trajectory(state6: np.ndarray, expert: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if expert is None:
        raise ValueError("reason=imu_trajectory_missing")
    base = np.zeros(3, dtype=np.float64)
    base[:] = np.asarray(state6, dtype=np.float64).reshape(-1)[:3]
    return trajectory_from_expert(base, expert)


def open_loop_100(chunk: torch.Tensor, base_m: torch.Tensor) -> dict:
    """Pose after 100 control steps. The 8-step chunk is repeated, then clipped to 100.

    This is the open-loop sum of the predicted deltas. It is not a Mitsuba re-render.
    """
    actions = chunk.detach().float().cpu()
    if actions.shape[-2] < 1:
        raise ValueError(f"reason=empty_chunk shape={tuple(actions.shape)}")
    tiled = actions.repeat((100 // actions.shape[0]) + 1, 1)[:100]
    translation = tiled[:, :3].sum(dim=0)
    pose = base_m.detach().float().cpu().reshape(3) + translation
    return {
        "steps": 100,
        "pose_m": [float(value) for value in pose],
        "yaw_rad": float(tiled[:, 3].sum()),
        "gripper": float(tiled[-1, 4]),
        "predicate": "open_loop_100",
    }


def scene_arrays(root: Path, scene: str) -> dict:
    """Frames 2 and 1 of a scene. A missing render becomes a seeded synthetic frame."""
    folders = (
        Path(root) / "reports/rss_place_t/deliverables" / f"{scene}_frames",
        Path(root) / "reports/rss_place_t/benchmarks" / scene,
    )
    current = previous = eye_b = None
    for folder in folders:
        for name in (f"frame_{2:04d}.png", f"eye_a_{2:04d}.png"):
            path = folder / name
            if path.is_file():
                current = _read_png(path)
                break
        if current is None:
            continue
        for name in (f"frame_{1:04d}.png", f"eye_a_{1:04d}.png"):
            path = folder / name
            if path.is_file():
                previous = _read_png(path)
                break
        other = folder / f"eye_b_{2:04d}.png"
        if other.is_file():
            eye_b = _read_png(other)
        break
    if current is None:
        code = SCENES.index(scene) + 1
        generator = np.random.default_rng(code)
        current = generator.random((64, 64, 3))
        previous = generator.random((64, 64, 3))
        source = "synthetic"
    else:
        source = "render"
        if previous is None:
            previous = current
    return {"rgb": current, "previous": previous, "eye_b": eye_b, "source": source}


def _read_png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0


def build_batch(
    arrays: dict,
    state: np.ndarray,
    run: dict,
    expert: torch.Tensor,
    batch: int,
    image: int,
    device: torch.device,
) -> tuple:
    rgb = fit_image(arrays["rgb"], image)
    previous = fit_image(arrays["previous"], image)
    eye_b = None if arrays["eye_b"] is None else fit_image(arrays["eye_b"], image)
    rgb_t = torch.from_numpy(np.transpose(rgb, (2, 0, 1)).astype(np.float32)).unsqueeze(0).repeat(batch, 1, 1, 1)
    state_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).view(1, 8).repeat(batch, 1)
    extras = {}
    for name in run["images"]:
        encoded = encode_sensor(name, rgb, previous, eye_b)
        extras[name] = torch.from_numpy(np.transpose(encoded, (2, 0, 1)).astype(np.float32)).unsqueeze(0).repeat(batch, 1, 1, 1)
    imu = None
    if run["use_imu"]:
        imu = state_t[:, :6].contiguous()
    target = expert.to(dtype=torch.float32).unsqueeze(0).expand(batch, -1, -1).contiguous()
    return (
        rgb_t.to(device),
        state_t.to(device),
        {name: value.to(device) for name, value in extras.items()} or None,
        None if imu is None else imu.to(device),
        target.to(device),
    )


def nominal_state(goal: list[float], base: list[float], yaw: float) -> np.ndarray:
    """Eight numbers: base xyz, goal xyz, yaw, gripper closed."""
    state = np.zeros(8, dtype=np.float32)
    state[0:3] = np.asarray(base[:3], dtype=np.float32)
    state[3:6] = np.asarray(goal[:3], dtype=np.float32)
    state[6] = np.float32(yaw)
    state[7] = 0.0
    return state


def action_stats(target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-dimension mean and std of one expert chunk. A constant dimension uses std 1."""
    values = target.detach().float().reshape(-1, target.shape[-1])
    mean = values.mean(dim=0)
    std = values.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean, std


def scale_action(action: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (action - mean) / std


def unscale_action(action: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return action * std + mean


def make_model(run: dict, device: torch.device, rgb_state: dict | None, kind: str = "act", dropout: float = 0.1) -> PolicyNet:
    model = PolicyNet(kind, use_second=False, sensors=run["images"], dropout=dropout).to(device)
    if rgb_state is not None and (run["images"] or run["use_imu"]):
        load_rgb_weights(model, rgb_state)
    return model


def train_fused(
    *,
    scene: str,
    run: dict,
    seed: int,
    steps: int,
    device: torch.device,
    rgb: torch.Tensor,
    state: torch.Tensor,
    extras: dict | None,
    imu: torch.Tensor | None,
    target: torch.Tensor,
    rgb_state: dict | None = None,
    eval_episodes: int = 20,
    kind: str = "act",
    dropout: float = 0.1,
) -> dict:
    """ACT uses chunk L1. Diffusion uses epsilon MSE. Both train in standardized action space.

    Eval unscales before ``chunk_success``. Dropout 0 is the one-chunk smoke loop.
    The counting run uses 0.1. There is no plateau stop.
    """
    if kind not in ("act", "diffusion"):
        raise ValueError(f"reason=unknown_policy {kind}")
    torch.manual_seed(seed)
    model = make_model(run, device, rgb_state, kind=kind, dropout=dropout)
    if kind == "diffusion":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)
        loss_kind = "epsilon_mse"
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_kind = "l1"
    mean, std = action_stats(target)
    mean, std = mean.to(device), std.to(device)
    scaled = scale_action(target, mean, std)
    model.register_buffer("action_mean", mean.detach())
    model.register_buffer("action_std", std.detach())
    model.train()
    sampler = CellSampler()
    sampler.start()
    started = time.perf_counter()
    last = 0.0
    loss_steps: list[float] = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if kind == "act":
            prediction = model(rgb, state, extras=extras, imu=imu)
            loss = torch.mean(torch.abs(prediction - scaled))
        else:
            draw = torch.randint(1, 9, (scaled.shape[0],), device=device)
            scale = draw.float().view(-1, 1, 1) / 8.0
            noise = torch.randn_like(scaled)
            noisy = scaled + scale * noise
            prediction = model(rgb, state, extras=extras, imu=imu, noisy=noisy, time=scale.view(-1))
            loss = torch.mean((prediction - noise) ** 2)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
        loss_steps.append(last)
        if step + 1 == steps or (step + 1) % 100 == 0:
            compared = _decoded_compare(model, rgb[:1], state[:1], _slice(extras, 1), None if imu is None else imu[:1], target[0], mean, std)
            event_line(
                "train_progress",
                policy=kind,
                scene=scene,
                condition=run["name"],
                seed=seed,
                step=step + 1,
                loss=last,
                loss_kind=loss_kind,
                chunk_l1=compared["chunk_l1"],
                position_error_m=compared["position_error_m"],
                noise_net="mlp_flat",
            )
    elapsed = time.perf_counter() - started
    resources = sampler.stop()
    scored = evaluate_chunk(model, rgb, state, extras, imu, target[0], eval_episodes, seed, mean, std)
    event_line(
        "eval",
        policy=kind,
        scene=scene,
        condition=run["name"],
        seed=seed,
        task_id="place_t",
        loss_kind=loss_kind,
        success_rate=scored["success_rate"],
        closeness_percent=scored["closeness_percent"],
        predicate_pass_percent=scored["predicate_pass_percent"],
        position_error_m=scored["position_error_m"],
        yaw_error_rad=scored["yaw_error_rad"],
        predicate="integrated_chunk",
        eval_episodes=eval_episodes,
        steps=steps,
    )
    return {
        "scene": scene,
        "condition": run["name"],
        "sensors": list(run["images"]),
        "use_imu": bool(run["use_imu"]),
        "policy": kind,
        "loss_kind": loss_kind,
        "noise_net": "mlp_flat",
        "seed": seed,
        "steps": steps,
        "action_mean": mean.detach().cpu().tolist(),
        "action_std": std.detach().cpu().tolist(),
        "train_seconds": elapsed,
        "step_seconds": elapsed / max(steps, 1),
        "resources": resources,
        "version": run.get("version"),
        "definition": run.get("definition"),
        "observation_source": run.get("observation_source"),
        "loss": last,
        "loss_steps": loss_steps,
        **scored,
        "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }


def _slice(extras: dict | None, count: int) -> dict | None:
    if extras is None:
        return None
    return {name: value[:count] for name, value in extras.items()}


def _decoded_compare(model, rgb, state, extras, imu, expert, mean, std) -> dict:
    """One unscaled chunk. ``chunk_l1`` is mean absolute error in raw action units."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        decoded = unscale_action(model.sample_chunk(rgb, state, extras=extras, imu=imu)[0], mean, std)
    if was_training:
        model.train()
    scored = chunk_success(decoded, expert)
    chunk_l1 = float(torch.mean(torch.abs(decoded - expert.to(decoded.device))).detach())
    return {"chunk_l1": chunk_l1, "position_error_m": scored["position_error_m"]}


def evaluate_chunk(model, rgb, state, extras, imu, expert, episodes: int, seed: int, mean, std) -> dict:
    """Each episode adds N(0, 0.01) to the 8-D state and scores the summed chunk."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(1000 + seed)
    successes = []
    positions = []
    yaws = []
    closeness = []
    passes = []
    open_loop = None
    model.eval()
    with torch.no_grad():
        clean = unscale_action(
            model.sample_chunk(rgb[:1], state[:1], extras=_slice(extras, 1), imu=None if imu is None else imu[:1])[0],
            mean,
            std,
        )
        open_loop = open_loop_100(clean, state[0, :3])
        for _ in range(episodes):
            noise = torch.randn(state.shape, generator=generator) * 0.01
            noisy = state + noise.to(state.device)
            predicted = unscale_action(model.sample_chunk(rgb, noisy, extras=extras, imu=imu)[0], mean, std)
            scored = chunk_success(predicted, expert)
            successes.append(scored["success_rate"])
            positions.append(scored["position_error_m"])
            yaws.append(scored["yaw_error_rad"])
            closeness.append(scored["closeness_percent"])
            passes.append(scored["predicate_pass_percent"])
    return {
        "success_rate": float(np.mean(successes)),
        "closeness_percent": float(np.mean(closeness)),
        "predicate_pass_percent": float(np.mean(passes)),
        "position_error_m": float(np.median(positions)),
        "yaw_error_rad": float(np.median(yaws)),
        "eval_episodes": episodes,
        "predicate": "integrated_chunk",
        "closeness_definition": "100 * (1 - min(position_error_m, 0.04) / 0.04)",
        "open_loop_100": open_loop,
    }


def expert_for(goal: list[float], base: list[float], yaw: float) -> torch.Tensor:
    return expert_chunk(goal, base, yaw)


def version_run(name: str, version: str, observation_source: str) -> dict:
    """One fast or physical sensor on top of RGB. Polarization is the Stokes image."""
    if version not in ("fast", "physical"):
        raise ValueError(f"reason=unknown_version {version}")
    definition = PHYSICAL[name] if version == "physical" else FAST[name]
    if name == "imu":
        run = {"name": f"imu_{version}", "images": (), "use_imu": True}
    else:
        image = "polarization" if name == "polarization" else name
        if image not in IMAGE_SENSORS:
            raise ValueError(f"reason=unknown_sensor {name}")
        run = {"name": f"{name}_{version}", "images": (image,), "use_imu": False}
    run["version"] = version
    run["definition"] = definition
    run["observation_source"] = observation_source
    return run


def build_version_batch(
    arrays: dict,
    state: np.ndarray,
    name: str,
    version: str,
    expert: torch.Tensor,
    batch: int,
    image: int,
    device: torch.device,
) -> tuple:
    """Same layout as ``build_batch``, with the fast or physical encoding."""
    rgb = fit_image(arrays["rgb"], image)
    previous = fit_image(arrays["previous"], image)
    eye_b = None if arrays["eye_b"] is None else fit_image(arrays["eye_b"], image)
    encoded = encode_version(
        name,
        version,
        rgb,
        previous,
        eye_b,
        np.asarray(state[:6]),
        measurement=arrays.get("measurement"),
        expert=expert.detach().cpu().numpy(),
    )
    rgb_t = torch.from_numpy(np.transpose(rgb, (2, 0, 1)).astype(np.float32)).unsqueeze(0).repeat(batch, 1, 1, 1)
    state_t = torch.from_numpy(np.asarray(state, dtype=np.float32)).view(1, 8).repeat(batch, 1)
    extras = None
    if encoded["image"] is not None:
        image_name = "polarization" if name == "polarization" else name
        tensor = torch.from_numpy(np.transpose(encoded["image"], (2, 0, 1)).astype(np.float32)).unsqueeze(0).repeat(batch, 1, 1, 1)
        extras = {image_name: tensor.to(device)}
    imu = None
    if encoded["imu"] is not None:
        imu = torch.from_numpy(encoded["imu"]).view(1, 6).repeat(batch, 1).to(device)
    target = expert.to(dtype=torch.float32).unsqueeze(0).expand(batch, -1, -1).contiguous()
    return rgb_t.to(device), state_t.to(device), extras, None if imu is None else imu.to(device), target.to(device)
