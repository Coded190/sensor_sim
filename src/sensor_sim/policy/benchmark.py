"""One trainer for place_t.

Entry point: ``scripts/policy/run_closed_loop.py benchmark``.

Every condition is scored the same way. After the action is applied, success
is the T pose: within 5 mm and 15 degrees, gripper open. Position error is
the median of ``||position - goal||`` in meters over the eval episodes.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch

from sensor_sim.policy.closed_loop import (
    SCENES,
    SENSOR_NAMES,
    FakeFrankaEnv,
    disparity_from_depth,
    fast_events,
    scripted_push,
    stokes_from_film,
    visionsim_events,
    visionsim_imu,
    visionsim_itof,
)
from sensor_sim.policy.nets import PolicyNet
from sensor_sim.policy.place_t_log import event_line
from sensor_sim.policy.sensor_fusion import nominal_state, scale_action, unscale_action
from sensor_sim.policy.sensor_metrics import depth_to_policy, event_image
from sensor_sim.policy.tasks import place_t_episode_success
from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES

CONDITIONS = ("s0_rgb",) + SENSOR_NAMES
EVAL_EPISODES = 20
EPISODE_STEPS = 100
COLLECT_EPISODES = 20
COLLECT_STEPS = 40


def silence_sensor_logs() -> None:
    logging.disable(logging.CRITICAL)
    torch.set_num_threads(8)


def task_env(scene: str) -> FakeFrankaEnv:
    """The T starts under the hand. The goal is 4 cm along x, at the same height."""
    del scene
    env = FakeFrankaEnv()
    start = env.t_position.copy()
    env.goal = start.copy()
    env.goal[0] += 0.04
    return env


def _mark(packet: dict) -> tuple[int, int, float]:
    """Pixel for the T's horizontal offset from the goal, and that offset in meters."""
    error = np.asarray(packet["t_position"][:2], dtype=np.float64) - np.asarray(packet["goal"][:2], dtype=np.float64)
    column = int(np.clip(np.rint((error[0] + 0.05) / 0.1 * 7.0), 0, 7))
    row = int(np.clip(np.rint((error[1] + 0.05) / 0.1 * 7.0), 0, 7))
    return row, column, float(np.linalg.norm(error))


def _depth(packet: dict, scene: str) -> np.ndarray:
    """Range image. The T is the near pixel. Its range falls as the push finishes."""
    row, column, remain = _mark(packet)
    shift = SCENES.index(scene) * 0.01
    depth = np.full((8, 8), 1.0 + remain + shift, dtype=np.float64)
    depth[row, column] = 0.4 + remain
    return depth


def _task_rgb(packet: dict, scene: str) -> np.ndarray:
    """The red pixel is the T. It sits on the center pixel when the horizontal error is 0."""
    image = np.zeros((8, 8, 3), dtype=np.float32)
    row, column, _remain = _mark(packet)
    image[row, column, 0] = 1.0
    image[:, :, 1] = np.clip((float(packet["t_yaw"]) + np.pi) / (2.0 * np.pi), 0.0, 1.0)
    image[:, :, 2] = SCENES.index(scene) / max(len(SCENES) - 1, 1)
    return image


def _image(array: np.ndarray) -> np.ndarray:
    """HWC float32 in ``[0, 1]``, three channels."""
    image = np.asarray(array, dtype=np.float32)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    return np.clip(image[..., :3], 0.0, 1.0)


def _imu_reading(poses: np.ndarray) -> np.ndarray:
    """VisionSIM IMU. A spline on a repeated pose falls back to gravity plus the pose difference."""
    try:
        reading = list(visionsim_imu(poses, dt=0.002))[-1]
        return np.concatenate(
            [np.asarray(reading["acc_reading"], dtype=np.float32), np.asarray(reading["gyro_reading"], dtype=np.float32)]
        ).astype(np.float32)
    except ValueError:
        positions = np.asarray(poses, dtype=np.float64)[:, :3, 3]
        if len(positions) >= 3:
            velocity = (positions[1:] - positions[:-1]) / 0.002
            acceleration = (velocity[1:] - velocity[:-1]) / 0.002
            linear = acceleration[-1]
        else:
            linear = np.zeros(3, dtype=np.float64)
        linear = linear + np.array([0.0, 0.0, 9.8])
        return np.concatenate([linear, np.zeros(3)]).astype(np.float32)


def sensors_from_packet(packet: dict, scene: str, *, needed: set[str] | None = None) -> dict[str, np.ndarray]:
    """Arrays the policy can read. VisionSIM is called only for the sensors in ``needed``."""
    wanted = set(SENSOR_NAMES) | {"rgb"} if needed is None else set(needed) | {"rgb"}
    depth = _depth(packet, scene)
    film = np.zeros((8, 8, 15), dtype=np.float32)
    film[:, :, 3:6] = 0.4
    film[:, :, 6:9] = 0.05 * (1.0 + SCENES.index(scene))
    stokes = stokes_from_film(film, CHANNEL_NAMES)
    channels = []
    for name in ("s1", "s2", "s3"):
        divided = np.zeros_like(stokes["s0"])
        mask = stokes["s0"] > 1e-4
        divided[mask] = stokes[name][mask] / stokes["s0"][mask]
        channels.append((np.clip(divided, -1.0, 1.0) + 1.0) * 0.5)
    stereo = depth_to_policy(disparity_from_depth(depth)) if "stereo" in wanted else None
    if "itof" in wanted:
        taps = visionsim_itof(depth, np.full_like(depth, 0.5))
        itof = depth_to_policy(np.mean(taps, axis=0))
    else:
        itof = None
    if "events" in wanted:
        events = visionsim_events([depth, depth + 0.2], [0.0, 0.05])
    else:
        events = None
    if events is None:
        event_view = None
    elif len(events) == 0:
        positive, negative = fast_events(depth, depth + 0.2)
        event_view = event_image(positive, negative, np.zeros_like(depth)).astype(np.float32)
    else:
        canvas = np.zeros((*depth.shape, 3), dtype=np.float64)
        xs = np.clip(events[:, 0].astype(np.int64), 0, depth.shape[1] - 1)
        ys = np.clip(events[:, 1].astype(np.int64), 0, depth.shape[0] - 1)
        positive = events[:, 3] > 0
        canvas[ys[positive], xs[positive], 0] = 1.0
        canvas[ys[~positive], xs[~positive], 1] = 1.0
        event_view = canvas.astype(np.float32)
    if "imu" in wanted:
        signal = _imu_reading(packet["pose_history"])
    else:
        signal = None
    return {
        "rgb": _task_rgb(packet, scene),
        "polarization": _image(np.stack(channels, axis=-1)),
        "stereo": None if stereo is None else _image(stereo),
        "itof": None if itof is None else _image(itof),
        "events": None if event_view is None else _image(event_view),
        "imu": None if signal is None else signal.astype(np.float32),
    }


def collect_scene(scene: str, *, episodes: int, steps: int, seed: int) -> list[dict]:
    env = task_env(scene)
    rows = []
    for episode in range(episodes):
        env.reset(seed + episode)
        for _step in range(steps):
            packet = env.packet()
            measured = sensors_from_packet(packet, scene)
            action = scripted_push(packet)
            env.step(action, log=False)
            rows.append({"state": packet["state"].copy(), "action": action.astype(np.float32), **measured})
    event_line("collect_done", scene=scene, rows=len(rows), backend="frank_kinematic")
    return rows


def _batch_image(rows: list[dict], key: str, indices: torch.Tensor) -> torch.Tensor:
    picked = [rows[int(index)][key] for index in indices]
    array = np.stack([np.transpose(image, (2, 0, 1)) for image in picked]).astype(np.float32)
    tensor = torch.from_numpy(array)
    return torch.nn.functional.interpolate(tensor, size=(128, 128), mode="nearest")


def train_condition(rows: list[dict], condition: str, *, steps: int, seed: int, device: torch.device) -> dict:
    torch.manual_seed(seed)
    sensors = () if condition == "s0_rgb" else ((condition,) if condition != "imu" else ())
    use_imu = condition == "imu"
    model = PolicyNet("act", use_second=False, sensors=sensors, dropout=0.0).to(device)
    actions = torch.tensor(np.stack([row["action"] for row in rows]), dtype=torch.float32, device=device)
    # One stored action is repeated across the chunk. The env consumes the first action.
    target = actions.unsqueeze(1).expand(-1, model.chunk, -1).contiguous()
    states = torch.tensor(np.stack([row["state"] for row in rows]), dtype=torch.float32, device=device)
    mean = target.reshape(-1, 5).mean(dim=0)
    std = target.reshape(-1, 5).std(dim=0, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    scaled = scale_action(target, mean, std)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    model.train()
    last = 0.0
    for _step in range(steps):
        draw = torch.randint(0, len(rows), (min(8, len(rows)),), device=device)
        rgb = _batch_image(rows, "rgb", draw.cpu()).to(device)
        extras = None
        imu = None
        if condition in SENSOR_NAMES and condition != "imu":
            extras = {condition: _batch_image(rows, condition, draw.cpu()).to(device)}
        if use_imu:
            imu = torch.tensor(np.stack([rows[int(index)]["imu"] for index in draw.cpu()]), dtype=torch.float32, device=device)
        prediction = model(rgb, states[draw], extras=extras, imu=imu)
        loss = torch.mean(torch.abs(prediction - scaled[draw]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
    model.eval()
    return {"model": model, "mean": mean.detach().cpu(), "std": std.detach().cpu(), "loss": last}


def _action_from_model(blob: dict, packet: dict, scene: str, condition: str) -> np.ndarray:
    device = blob["model"].rgb.stem[0].weight.device
    measured = sensors_from_packet(packet, scene, needed=set() if condition == "s0_rgb" else {condition})
    rgb = torch.nn.functional.interpolate(
        torch.from_numpy(np.transpose(measured["rgb"], (2, 0, 1))[None].astype(np.float32)),
        size=(128, 128),
        mode="nearest",
    ).to(device)
    state = torch.from_numpy(packet["state"][None].astype(np.float32)).to(device)
    extras = None
    imu = None
    if condition in SENSOR_NAMES and condition != "imu":
        image = torch.nn.functional.interpolate(
            torch.from_numpy(np.transpose(measured[condition], (2, 0, 1))[None].astype(np.float32)),
            size=(128, 128),
            mode="nearest",
        ).to(device)
        extras = {condition: image}
    if condition == "imu":
        imu = torch.from_numpy(measured["imu"][None].astype(np.float32)).to(device)
    with torch.no_grad():
        chunk = blob["model"].sample_chunk(rgb, state, extras=extras, imu=imu)
        action = unscale_action(chunk[:, 0].detach().cpu(), blob["mean"], blob["std"])[0]
    return action.numpy()


def score_policy(scene: str, act, *, episodes: int, steps: int, seed: int) -> dict:
    """Apply each action, then score the T. Success is the fraction of episodes."""
    env = task_env(scene)
    successes = []
    errors = []
    yaws = []
    for episode in range(episodes):
        env.reset(seed + 1000 + episode)
        for _step in range(steps):
            env.step(act(env.packet()), log=False)
        pose = env.predicate_pose()
        successes.append(1.0 if place_t_episode_success(pose) else 0.0)
        errors.append(float(np.linalg.norm(pose["position"] - pose["goal"])))
        yaws.append(abs(float(pose["yaw"] - pose["goal_yaw"])))
    return {
        "success_rate": float(np.mean(successes)),
        "position_error_m": float(np.median(errors)),
        "yaw_error_rad": float(np.median(yaws)),
        "episodes": episodes,
        "episode_steps": steps,
        "predicate": "t_pose_after_action",
        "position_error_definition": "median over episodes of the 3D distance from the T center to the goal, in meters, after the last applied action",
        "success_definition": "fraction of episodes with position error <= 0.005 m, wrapped yaw error <= 15 degrees, and the gripper open",
    }


def rollout_existing_rgb(root: Path, scene: str, seed: int, *, episodes: int, steps: int) -> dict | None:
    """Apply one saved RGB checkpoint's actions in the same env."""
    folder = root / "reports/rss_place_t/trains_matrix/act" / scene / "s0_rgb" / f"seed{seed}"
    weights_path = folder / "act.pt"
    metrics_path = folder / "metrics.json"
    placement_path = root / "reports/rss_place_t/placement.json"
    if not weights_path.is_file() or not metrics_path.is_file():
        return None
    weights = torch.load(weights_path, map_location="cpu", weights_only=False)
    model = PolicyNet("act", use_second=False, sensors=(), dropout=0.0)
    model.load_state_dict(weights, strict=False)
    model.eval()
    mean = weights["action_mean"].detach().float().cpu()
    std = weights["action_std"].detach().float().cpu()
    rooms = json.loads(placement_path.read_text(encoding="utf-8"))["rooms"]
    record = rooms[scene]
    state = nominal_state(record["goal_position_m"], record["base_position_m"], record["goal_yaw_rad"])
    state_t = torch.from_numpy(state[None].astype(np.float32))

    def act(_packet: dict) -> np.ndarray:
        with torch.no_grad():
            chunk = model.sample_chunk(torch.zeros(1, 3, 128, 128), state_t)
            return unscale_action(chunk[:, 0], mean, std)[0].numpy()

    scored = score_policy(scene, act, episodes=episodes, steps=steps, seed=seed)
    scored.update({"source": "trains_matrix", "condition": "s0_rgb", "scene": scene, "seed": seed, "policy": "act"})
    return scored


def write_table(path: Path, rows: list[dict]) -> None:
    lines = [
        "# place_t benchmark",
        "",
        "Success is the fraction of episodes whose T, after the last applied action, is within 5 mm and 15 degrees of the goal with the gripper open.",
        "Position error is the median of that 3D distance, in meters.",
        "The controlled push is 4 cm. The room name selects the scene record. Isaac Kit is not this run.",
        "",
        "| Scene | Seed | Condition | Source | Success | Position error (m) |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['scene']} | {row['seed']} | {row['condition']} | {row['source']} | {row['success_rate']:.3f} | {row['position_error_m']:.6f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(
    root: Path,
    *,
    scenes: tuple[str, ...] = SCENES,
    seeds: tuple[int, ...] = (0, 1, 2),
    conditions: tuple[str, ...] = CONDITIONS,
    steps: int = 12500,
    eval_episodes: int = EVAL_EPISODES,
    episode_steps: int = EPISODE_STEPS,
    device: torch.device | None = None,
) -> list[dict]:
    """Retired. The closed-loop entry is scripts/policy/run_closed_loop.py."""
    del root, scenes, seeds, conditions, steps, eval_episodes, episode_steps, device
    raise RuntimeError("reason=retired entry=scripts/policy/run_closed_loop.py")
