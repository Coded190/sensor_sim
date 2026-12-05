"""Local place_t frames. The NAS is not used.

A room writes 512 float32 frames, builds the 128 float16 training copy, then
deletes the 512 frames. Kitchen1 frames 2 through 8 stay for the quality pair.
Frame numbers are 1-based, matching the arrival clock that drops frame 1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT_NAME = "reports/rss_place_t"
KEEP_ROOM = "kitchen1"
KEEP_FRAMES = range(2, 9)


def room_dir(root: Path, room: str) -> Path:
    return Path(root) / room


def fullres_path(room_directory: Path, frame_index: int) -> Path:
    return Path(room_directory) / "fullres" / f"frame_{int(frame_index):04d}.npy"


def training_path(room_directory: Path, frame_index: int) -> Path:
    return Path(room_directory) / "train128" / f"frame_{int(frame_index):04d}.npy"


def write_fullres(room_directory: Path, frame_index: int, frame: np.ndarray) -> Path:
    path = fullres_path(room_directory, frame_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(frame, dtype=np.float32)
    np.save(path, array)
    return path


def commit_training_copy(room_directory: Path, frame_index: int, frame: np.ndarray) -> Path:
    """Downsample a 512 frame to 128 float16 and write the training copy.

    ``frame`` is H×W×C. The byte count of one 128×128×3 float16 image is
    ``128 × 128 × 3 × 2``. The three-image training record in the 24-hour
    plan is three of those images.
    """
    from sensor_sim.policy.observe import downsample

    reduced = downsample(np.asarray(frame), 128).astype(np.float16)
    path = training_path(room_directory, frame_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, reduced)
    return path


def drop_fullres(room_directory: Path, room: str) -> list[Path]:
    """Delete 512 frames. Keep kitchen1 frames 2 through 8. Return deleted paths."""
    directory = Path(room_directory) / "fullres"
    if not directory.is_dir():
        return []
    deleted = []
    keep = set(KEEP_FRAMES) if room == KEEP_ROOM else set()
    for path in sorted(directory.glob("frame_*.npy")):
        index = int(path.stem.split("_")[1])
        if index in keep:
            continue
        path.unlink()
        deleted.append(path)
    print(
        f"event=drop_fullres room={room} deleted={len(deleted)} kept={len(keep) if room == KEEP_ROOM else 0}",
        flush=True,
    )
    return deleted
