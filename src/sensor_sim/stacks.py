"""Sensor stack names, and how files written under the old name are read.

The two stacks are ``physical`` and ``approximate``. ``approximate`` was called ``fast`` until 2026-12-18: the name
described a cost it did not have (both stacks render at the same spp) instead of what it is, an analytic function
of renderer ground truth without detector effects (docs/experiments/2026-12-17-visionsim-rl/sensor-method-audit.md).

Configs, command lines and run files from before the rename still load: ``stack_name`` maps the old name, and
``upgrade_legacy`` renames old keys and values (``fast_seconds`` -> ``approximate_seconds``,
``disparity_mae`` -> ``pair_difference_mae``) when a run file is read.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PHYSICAL = "physical"
APPROXIMATE = "approximate"
STACKS = (APPROXIMATE, PHYSICAL)
LEGACY_NAMES = {"fast": APPROXIMATE}
"""Old stack name -> current name."""
LEGACY_KEYS = {"disparity_mae": "pair_difference_mae"}
"""Renamed metrics. ``disparity_mae`` never measured a disparity: it compares the stacks' |left - right| images."""

# "fast" as a whole word or an underscore-separated part (fast_rgb, rgb_fast, physical_vs_fast), never inside
# another word (faster, faststart).
_LEGACY_TOKEN = re.compile(r"(?<![A-Za-z])fast(?![A-Za-z])")


def stack_name(name: str) -> str:
    """The current name of a stack. ``fast`` becomes ``approximate``; anything else is returned unchanged."""
    return LEGACY_NAMES.get(str(name), str(name))


def upgrade_text(text: str) -> str:
    """One key or value with the old stack name and metric names replaced."""
    if text in LEGACY_KEYS:
        return LEGACY_KEYS[text]
    return _LEGACY_TOKEN.sub(APPROXIMATE, text)


def upgrade_legacy(value: Any) -> Any:
    """A loaded run file with every old key and string value renamed. Current files pass through unchanged."""
    if isinstance(value, dict):
        return {upgrade_text(key) if isinstance(key, str) else key: upgrade_legacy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [upgrade_legacy(item) for item in value]
    if isinstance(value, str):
        # Identifiers only (version names, job names). Paths and sentences keep their text, so a stored path to an
        # old ``fast/`` folder still points at it.
        return value if "/" in value or " " in value else upgrade_text(value)
    return value


def read_run_json(path: str | Path) -> Any:
    """``json.loads`` of a run file, upgraded from the old stack name."""
    return upgrade_legacy(json.loads(Path(path).read_text(encoding="utf-8")))


def legacy_path(path: Path) -> Path:
    """``path`` if it exists, else the same path with an ``approximate`` folder named ``fast`` if that exists.

    Runs before 2026-12-18 wrote ``eval/<scene>/fast/...``. New runs write ``approximate``.
    """
    if path.exists() or APPROXIMATE not in path.parts:
        return path
    old = Path(*["fast" if part == APPROXIMATE else part for part in path.parts])
    return old if old.exists() else path
