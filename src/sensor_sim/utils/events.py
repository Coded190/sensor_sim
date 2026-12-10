"""Grep-friendly ``event=<name> key=value ...`` log lines.

Every progress message is one record: values never contain spaces and lists
are comma-separated, so ``grep event=eval_isaac run.log`` gives one row per
episode. Lines go through the ``sensor_sim`` logger; ``configure_logging``
(called once by the CLI) prints them to stdout without a prefix.
"""

from __future__ import annotations

import logging
import sys

LOGGER = logging.getLogger("sensor_sim")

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


def format_value(value) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(format_value(item) for item in value)
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace(" ", "_")


def event_line(event: str, **fields) -> str:
    """Log one ``event=<event> key=value ...`` line at INFO and return it."""
    parts = [f"event={event}"]
    for key, value in fields.items():
        parts.append(f"{key}={format_value(value)}")
    line = " ".join(parts)
    LOGGER.info(line)
    return line


def missing_keys(line: str, keys: tuple[str, ...]) -> list[str]:
    return [key for key in keys if f"{key}=" not in line]


def configure_logging(level: str = "INFO") -> None:
    """Send ``sensor_sim`` records to stdout as bare lines. Safe to call more than once."""
    LOGGER.setLevel(level.upper())
    LOGGER.propagate = False
    if not any(getattr(handler, "_sensor_sim", False) for handler in LOGGER.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._sensor_sim = True  # type: ignore[attr-defined]
        LOGGER.addHandler(handler)
