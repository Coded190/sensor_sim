"""Collect closed-loop episodes: measure both sensor stacks at each step, then act."""

from __future__ import annotations

import numpy as np

from sensor_sim.envs.capture import keys
from sensor_sim.envs.timing import CHUNK, CONTROL_TICKS
from sensor_sim.errors import ClosedLoopError
from sensor_sim.sensors.base import ALL_SENSORS, SENSOR_NAMES
from sensor_sim.sensors.measurements import require_policy_rgb, require_same_view, wrist_view
from sensor_sim.sensors.stream import SensorSession
from sensor_sim.sim.base import PhysicsBackend
from sensor_sim.tasks.place_t.expert import scripted_push
from sensor_sim.utils.events import event_line


def clip_policy_action(action: np.ndarray, limit_m: float | None = None) -> np.ndarray:
    """Bound yaw and the gripper. Translation is the distance to the target.

    ``limit_m`` is accepted so older callers still run. The backend limits how
    far the hand moves toward the target in one control step.
    """
    del limit_m
    command = np.asarray(action, dtype=np.float64).reshape(5).copy()
    command[3] = float(np.clip(command[3], -0.05, 0.05))
    command[4] = float(np.clip(command[4], 0.0, 1.0))
    return command.astype(np.float32)


def collect_episode(
    env: PhysicsBackend,
    *,
    version: str,
    steps: int,
    seed: int,
    session: SensorSession | None = None,
    policy=None,
    expert=None,
    disturb=None,
    versions: tuple[str, ...] = ("approximate", "physical"),
    sensors: tuple[str, ...] = ALL_SENSORS,
) -> tuple[list[dict], dict]:
    """Expert-driven rollout with requested sensor stacks measured at every step.

    ``policy(packet, pair)`` is called and timed but its action is only logged;
    ``expert(packet)`` (the task's scripted demonstrator, ``scripted_push`` by
    default) drives the arm and is stored as the ``label`` for training.
    ``disturb(step, packet, action)`` may change the executed action; the label stays the expert's.
    """
    del version
    if session is None:
        raise ClosedLoopError("reason=physical_shortcut")
    if policy is None:
        raise ClosedLoopError("reason=scripted_rejected")
    env.reset(seed)
    rows = []
    images: dict[str, list] = {}
    for stack in versions:
        for name in sorted(keys(stack, sensors)):
            images[name] = []
    for _step in range(steps):
        packet = env.packet()
        if versions == ("approximate", "physical") and sensors == ALL_SENSORS:
            pair = session.measure_pair(packet)
        else:
            pair = session.measure_pair(packet, versions=versions, sensors=sensors)
            for stack in versions:
                require_same_view(
                    pair[stack],
                    {"view": wrist_view(session.view_packet(packet) if isinstance(session, SensorSession) else packet)},
                )
        if len(versions) == 2:
            require_same_view(pair["approximate"], pair["physical"])
        import time

        started = time.perf_counter()
        proposed = clip_policy_action(policy(packet, pair))
        policy_seconds = time.perf_counter() - started
        # The arm follows the push. The untrained network does not aim at the T.
        label = clip_policy_action((expert or scripted_push)(packet))
        action = label if disturb is None else clip_policy_action(disturb(_step, packet, label))
        event_line(
            "policy_action",
            snapshot_id=packet["snapshot_id"],
            action=",".join(f"{value:.6g}" for value in action),
            proposed=",".join(f"{value:.6g}" for value in proposed),
            policy_seconds=policy_seconds,
        )
        nxt = env.step(action)
        ticks = int(nxt["physics_step"]) - int(packet["physics_step"])
        if ticks != CONTROL_TICKS:
            raise ClosedLoopError(f"reason=physics_step ticks={ticks} expected={CONTROL_TICKS}")
        definitions = {}
        rgb_max = {}
        for stack in versions:
            observation = pair[stack]["policy"]
            require_policy_rgb(observation["images"]["rgb"], allow_dark=stack == "approximate")
            for name, image in observation["images"].items():
                images[f"{stack}_{name}"].append(image)
            for name, measurement in observation.get("extra", {}).items():
                images.setdefault(f"{stack}_extra_{name}", []).append(measurement)
            for name, field, sensor in (
                ("stereo_right", "stereo_right", "stereo"),
                ("events_packet", "event_packet", "events"),
                ("imu", "imu", "imu"),
            ):
                if sensor in sensors:
                    images[f"{stack}_{name}"].append(observation[field])
            definitions[stack] = {name: pair[stack][name]["definition"] for name in SENSOR_NAMES if name in sensors}
            rgb_max[stack] = float(np.max(observation["images"]["rgb"]))
        rows.append(
            {
                "snapshot_id": packet["snapshot_id"],
                "physics_step": packet["physics_step"],
                "next_physics_step": nxt["physics_step"],
                "state": packet["state"].tolist(),
                "action": action.tolist(),
                "label": label.tolist(),
                "t_position": packet["t_position"].tolist(),
                "next_t_position": nxt["t_position"].tolist(),
                "t_yaw": float(packet["t_yaw"]),
                "next_t_yaw": float(nxt["t_yaw"]),
                "t_delta_m": float(nxt.get("t_delta_m", np.linalg.norm(nxt["t_position"] - packet["t_position"]))),
                "hand_xyz": packet["hand_pose"][:3, 3].tolist(),
                "hand_delta_m": float(nxt["hand_delta_m"]),
                # T speed when this observation was taken, and the peak hand
                # contact force during the step that produced ``nxt``.
                "t_speed_m_s": float(packet.get("t_speed_m_s", 0.0)),
                "hand_contact_n": max(
                    float(nxt.get("step_tee_force_n", 0.0)), float(nxt.get("step_finger_force_n", 0.0))
                ),
                "policy_seconds": float(policy_seconds),
                "sensor_seconds": pair.get("sensor_seconds", {}),
                "gaps": pair.get("gaps"),
                "view": pair["view"],
                "view_matched": 1,
                "definitions": definitions,
                "render_seconds": pair["render_seconds"],
                "approximate_seconds": pair["approximate_seconds"],
                "physical_seconds": pair["physical_seconds"],
                "policy_in_clock": 0,
                "rgb_max": rgb_max,
            }
        )
    stacked = {name: np.stack(values) for name, values in images.items()}
    return rows, stacked


def chunks_from_episode(rows: list[dict], *, chunk: int = CHUNK) -> list[dict]:
    """Eight consecutive actions. A short episode is not repeated into a fake chunk."""
    if len(rows) < chunk:
        raise ClosedLoopError(f"reason=short_episode steps={len(rows)}")
    built = []
    states = []
    actions = []
    for row in rows:
        states.append(np.asarray(row["state"], dtype=np.float32))
        actions.append(np.asarray(row.get("label", row["action"]), dtype=np.float32))
    for start in range(0, len(rows) - chunk + 1):
        built.append({"state": states[start], "action": np.stack(actions[start : start + chunk])})
    return built
