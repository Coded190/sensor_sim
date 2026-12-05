"""Grep-friendly lines for place_t placement, training, and evaluation.

A finished train or eval line is one space-separated record. Values do not
contain spaces. Lists are comma-separated.
"""

from __future__ import annotations

EVAL_KEYS = (
    "task_id",
    "policy",
    "scene",
    "condition",
    "seed",
    "spp",
    "resolution",
    "episode_steps",
    "control_hz",
    "state_dim",
    "goal_position_m",
    "goal_yaw_rad",
    "wrist_translation_m",
    "wrist_pitch_deg",
    "gpu",
    "free_mib_at_start",
    "success",
    "position_error_m",
    "yaw_error_rad",
    "gripper_open",
)

TRAIN_KEYS = (
    "task_id",
    "policy",
    "scene",
    "condition",
    "seed",
    "spp",
    "resolution",
    "episode_steps",
    "control_hz",
    "state_dim",
    "goal_position_m",
    "goal_yaw_rad",
    "wrist_translation_m",
    "wrist_pitch_deg",
    "gpu",
    "free_mib_at_start",
    "train_seconds",
    "steps",
)


def format_value(value) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(format_value(item) for item in value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace(" ", "_")


def event_line(event: str, **fields) -> str:
    """One stdout line beginning with ``event=<event>``."""
    parts = [f"event={event}"]
    for key, value in fields.items():
        parts.append(f"{key}={format_value(value)}")
    line = " ".join(parts)
    print(line, flush=True)
    return line


def missing_keys(line: str, keys: tuple[str, ...]) -> list[str]:
    return [key for key in keys if f"{key}=" not in line]
