"""Per-room placement: robot base, T start pose, goal pose and the fitted arm joints.

Stored as ``<data>/scenes/<room>/placement.json``. Written by
``sensor-sim scenes read`` from the markers in the room's setup blend.
"""

from __future__ import annotations

import json
from pathlib import Path

from sensor_sim.paths import scene_root
from sensor_sim.utils.events import event_line


class PlacementError(RuntimeError):
    """A room has no usable placement (missing file, unset goal, or unreachable base)."""


def placement_path(scene: str) -> Path:
    return scene_root(scene) / "placement.json"


def load_placement(scene: str) -> dict:
    """The room record. Refuses rooms whose goal is unset or out of reach."""
    path = placement_path(scene)
    if not path.is_file():
        event_line("placement_missing", scene=scene, path=str(path))
        raise PlacementError(f"reason=placement_missing scene={scene} path={path}")
    room = json.loads(path.read_text(encoding="utf-8"))
    if not room.get("goal_position_m") or room.get("reason") == "unreachable":
        event_line("goal_unset", scene=scene)
        raise PlacementError(f"reason=goal_unset scene={scene}")
    return room


def write_placement(scene: str, record: dict) -> Path:
    from sensor_sim.paths import data_root

    path = data_root() / "scenes" / scene / "placement.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path
