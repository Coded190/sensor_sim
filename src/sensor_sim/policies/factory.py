"""Build a policy by name, or load one from a checkpoint directory."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import torch

from sensor_sim.policies.base import CONFIG_FILE, POLICIES, STATS_FILE, WEIGHTS_FILE, Policy


def make_policy(policy_type: str, *, condition: str | None = None, **config) -> Policy:
    """A fresh, untrained policy. ``config`` fills the policy's config dataclass."""
    entry = POLICIES.get(policy_type)
    from sensor_sim.config import _build

    if condition is not None and any(field.name == "condition" for field in fields(entry.config)):
        config["condition"] = condition
    return entry.policy(_build(entry.config, config, f"policy.{policy_type}"))


def load_policy(directory: Path, *, device: str = "cpu") -> Policy:
    """Load ``config.json``, ``stats.json`` and ``model.pt`` written by ``Policy.save_pretrained``."""
    directory = Path(directory)
    if (directory / "final" / WEIGHTS_FILE).is_file():
        directory /= "final"
    weights = directory / WEIGHTS_FILE
    if not weights.is_file():
        raise FileNotFoundError(f"reason=checkpoint_missing path={weights}")
    config = json.loads((directory / CONFIG_FILE).read_text(encoding="utf-8"))
    entry = POLICIES.get(config.pop("type"))
    local = config.get("checkpoint")
    if isinstance(local, str) and (directory / local).exists():
        # SmolVLA stores its LeRobot folder relative to the checkpoint, so runs move between machines.
        config["checkpoint"] = str(directory / local)
    stats = json.loads((directory / STATS_FILE).read_text(encoding="utf-8"))
    policy = entry.policy(entry.config(**config), stats)
    policy.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    policy.to(device)
    policy.eval()
    return policy
