"""Release the room RGB and the wrist products in one return.

``capture_gap_s`` is the wrist-ready wall clock minus the room-ready wall
clock. ``release_skew_s`` is 0 on a successful return because both arrays
leave in that same object. A missing piece returns no observation.
"""

from __future__ import annotations

import numpy as np

WRIST_KEYS = (
    "observation.images.wrist",
    "observation.images.wrist_dolp",
    "observation.images.wrist_aolp",
    "observation.images.wrist_s1",
    "observation.images.wrist_s2",
    "observation.images.wrist_s3",
)


class ObservationSyncError(RuntimeError):
    """The two captures do not form one observation."""


def release(
    *,
    snapshot_id: str,
    physics_step: int,
    time_s: float,
    room_rgb: np.ndarray | None,
    panels: dict | None,
    room_ready_s: float | None,
    wrist_ready_s: float | None,
) -> dict:
    """Return the observation, or ``observation=None`` when a capture is missing."""
    missing = []
    if room_rgb is None:
        missing.append("room_rgb")
    if not panels:
        missing.append("wrist_stokes")
    else:
        for name in ("wrist", "wrist_dolp", "wrist_aolp", "wrist_s1", "wrist_s2", "wrist_s3"):
            if name not in panels:
                missing.append(name)
    if missing:
        return {
            "observation": None,
            "reason": "sync_incomplete",
            "missing": ",".join(missing),
            "snapshot_id": snapshot_id,
            "capture_gap_s": None,
            "release_skew_s": None,
        }
    capture_gap_s = float(wrist_ready_s) - float(room_ready_s)
    images = {
        "observation.images.room": np.asarray(room_rgb),
        "observation.images.wrist": np.asarray(panels["wrist"]),
        "observation.images.wrist_dolp": np.asarray(panels["wrist_dolp"]),
        "observation.images.wrist_aolp": np.asarray(panels["wrist_aolp"]),
        "observation.images.wrist_s1": np.asarray(panels["wrist_s1"]),
        "observation.images.wrist_s2": np.asarray(panels["wrist_s2"]),
        "observation.images.wrist_s3": np.asarray(panels["wrist_s3"]),
    }
    return {
        "observation": {
            "snapshot_id": snapshot_id,
            "physics_step": int(physics_step),
            "time_s": float(time_s),
            "images": images,
        },
        "reason": "ok",
        "missing": "",
        "snapshot_id": snapshot_id,
        "capture_gap_s": capture_gap_s,
        "release_skew_s": 0.0,
    }
