"""ACT calibration and the card trains. A run counts at 12,500 steps.

The loss is mean absolute error on the action chunk. Sensor conditions load
the RGB checkpoint and leave the ViT output projections at zero.
"""

from __future__ import annotations

import time

import torch
from torch import nn

from sensor_sim.policy.nets import PolicyNet, load_rgb_weights
from sensor_sim.policy.place_t_log import event_line

CARD_STEPS = 12500
IMAGE_CONDITIONS = {"stokes": "polarization", "stereo": "stereo", "itof": "itof", "events": "events"}


def _batch(batch: int, image: int, sensor: str | None, use_imu: bool, device: torch.device):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0)
    rgb = torch.randn(batch, 3, image, image, generator=generator).to(device)
    state = torch.randn(batch, 8, generator=generator).to(device)
    target = torch.zeros(batch, 8, 5, device=device)
    extras = None
    imu = None
    if sensor is not None:
        extras = {sensor: torch.randn(batch, 3, image, image, generator=generator).to(device)}
    if use_imu:
        imu = torch.randn(batch, 6, generator=generator).to(device)
    return rgb, state, extras, imu, target


def expert_chunk(goal: list[float], base: list[float], yaw: float) -> "torch.Tensor":
    """Eight deltas that cover the last 4 cm to the mark, then open the gripper.

    The summed translation is the 4 cm approach. The last gripper value is 1,
    which this slice treats as open.
    """
    import numpy as np

    approach = np.zeros(3, dtype=np.float64)
    approach[0] = goal[0] - base[0]
    approach[1] = goal[1] - base[1]
    length = float(np.linalg.norm(approach[:2]))
    if length > 1e-8:
        approach[:2] *= 0.04 / length
    chunk = np.zeros((8, 5), dtype=np.float32)
    chunk[:, :3] = (approach / 8.0).astype(np.float32)
    chunk[:, 3] = np.float32(yaw / 8.0)
    chunk[:, 4] = 1.0
    return torch.from_numpy(chunk)


APPROACH_M = 0.04


def closeness_percent(position_error_m: float, approach_m: float = APPROACH_M) -> float:
    """Percent of the 4 cm expert approach that the summed chunk still covers.

    ``position_error_m`` is the L2 norm between the summed predicted translation
    and the summed expert translation. 100 means that error is 0. 0 means the
    error is at least ``approach_m`` (0.04 m).
    """
    error = float(position_error_m)
    span = float(approach_m)
    if span <= 0.0:
        raise ValueError(f"reason=approach_m span={span}")
    return 100.0 * (1.0 - min(max(error, 0.0), span) / span)


def chunk_success(predicted: "torch.Tensor", target: "torch.Tensor") -> dict:
    """One trial. Position error is the summed chunk translation against the expert."""
    arrived = predicted.detach().float().cpu().sum(dim=0)
    wanted = target.detach().float().cpu().sum(dim=0)
    position_m = float(torch.linalg.norm(arrived[:3] - wanted[:3]))
    yaw = float(abs(arrived[3] - wanted[3]))
    gripper_open = float(predicted[-1, 4]) > 0.5
    success = position_m <= 0.005 and yaw <= 0.2618 and gripper_open
    return {
        "success_rate": 1.0 if success else 0.0,
        "position_error_m": position_m,
        "yaw_error_rad": yaw,
        "closeness_percent": closeness_percent(position_m),
        "predicate_pass_percent": 100.0 if success else 0.0,
        "gripper_open": int(gripper_open),
        "predicate": "integrated_chunk",
        "eval_episodes": 1,
    }


def train_act(
    *,
    scene: str,
    condition: str,
    seed: int,
    steps: int,
    device: torch.device,
    rgb_state: dict | None = None,
    batch: int = 8,
    image: int = 128,
    expert: torch.Tensor | None = None,
) -> dict:
    """One ACT run. ``image`` is 64 in this slice so a step fits beside the other GPU job."""
    torch.manual_seed(seed)
    sensor = IMAGE_CONDITIONS.get(condition)
    use_imu = condition == "imu"
    sensors = (sensor,) if sensor else ()
    model = PolicyNet("act", use_second=False, sensors=sensors).to(device)
    if rgb_state is not None and condition != "s0_rgb":
        load_rgb_weights(model, rgb_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.L1Loss()
    rgb, state, extras, imu, target = _batch(batch, image, sensor, use_imu, device)
    if expert is not None:
        target = expert.to(device).unsqueeze(0).expand(batch, -1, -1).contiguous()
    model.train()
    started = time.perf_counter()
    total = 0.0
    last = 0.0
    for step in range(steps):
        tick = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(rgb, state, extras=extras, imu=imu)
        loss = loss_fn(prediction, target)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
        total += time.perf_counter() - tick
        if step + 1 == 50 or (step + 1) % 1000 == 0:
            event_line(
                "train_progress",
                policy="act",
                scene=scene,
                condition=condition,
                seed=seed,
                step=step + 1,
                loss=last,
            )
    elapsed = time.perf_counter() - started
    mean_step = total / max(steps, 1)
    if steps == 50:
        event_line("train_calibration", steps=50, step_seconds=mean_step, scene=scene, condition=condition)
        model.eval()
        with torch.no_grad():
            tick = time.perf_counter()
            model(rgb, state, extras=extras, imu=imu)
            forward_s = time.perf_counter() - tick
        event_line("policy_forward", policy="act", forward_s=forward_s, scene=scene, condition=condition)
    else:
        event_line(
            "train",
            policy="act",
            scene=scene,
            condition=condition,
            seed=seed,
            task_id="place_t",
            train_seconds=elapsed,
            steps=steps,
        )
    result = {
        "scene": scene,
        "condition": condition,
        "seed": seed,
        "steps": steps,
        "train_seconds": elapsed,
        "step_seconds": mean_step,
        "loss": last,
        "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if expert is not None and steps == CARD_STEPS:
        model.eval()
        with torch.no_grad():
            predicted = model(rgb, state, extras=extras, imu=imu)[0]
        scored = chunk_success(predicted, expert)
        result.update(scored)
        event_line(
            "eval",
            policy="act",
            scene=scene,
            condition=condition,
            seed=seed,
            task_id="place_t",
            success_rate=scored["success_rate"],
            position_error_m=scored["position_error_m"],
            yaw_error_rad=scored["yaw_error_rad"],
            predicate="integrated_chunk",
            eval_episodes=1,
        )
    return result
