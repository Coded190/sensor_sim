"""Isaac RGB and joint state for SmolVLA. Polarization stays beside the batch.

The two RGB frames and the task string are the VLM inputs. The six joint
positions are the action-expert state. DoLP, AoLP, and S1–S3 are recorded
on the observation and are not copied into the batch.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.policy.scene_artifacts import TASK

POLARIZATION_KEYS = (
    "observation.images.wrist_dolp",
    "observation.images.wrist_aolp",
    "observation.images.wrist_s1",
    "observation.images.wrist_s2",
    "observation.images.wrist_s3",
)


class SmolVLABatchError(ValueError):
    """The observation cannot be split into a model batch."""


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] < 3:
        raise SmolVLABatchError(f"reason=rgb_shape shape={getattr(array, 'shape', None)}")
    rgb = array[:, :, :3]
    if rgb.dtype == np.uint8:
        rgb = rgb.astype(np.float32) / 255.0
    else:
        rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    return np.ascontiguousarray(rgb)


def build_batch(*, room_rgb: np.ndarray, wrist_rgb: np.ndarray, joints: np.ndarray, panels: dict) -> dict:
    """Return the batch, the polarization arrays, and the log fields.

    ``polarization_in_batch`` is false. ``batch_keys`` lists only what the
    policy process is allowed to read.
    """
    state = np.asarray(joints, dtype=np.float32).reshape(-1)
    if state.shape != (6,):
        raise SmolVLABatchError(f"reason=joint_width got={state.shape}")
    shapes = {}
    held = {}
    missing = []
    for key in POLARIZATION_KEYS:
        short = key.removeprefix("observation.images.")
        if key not in panels and short not in panels:
            missing.append(key)
        value = panels.get(key, panels.get(short))
        if value is None:
            continue
        array = np.asarray(value)
        shapes[key] = list(array.shape)
        held[key] = array
    if missing:
        raise SmolVLABatchError(f"reason=polarization_missing keys={missing}")
    room = _rgb(room_rgb)
    wrist = _rgb(wrist_rgb)
    batch = {
        "observation.images.room": room,
        "observation.images.wrist": wrist,
        "observation.state": state,
        "task": TASK,
    }
    leaked = [key for key in POLARIZATION_KEYS if key in batch]
    return {
        "batch": batch,
        "polarization": held,
        "batch_keys": sorted(batch),
        "polarization_shapes": shapes,
        "polarization_in_batch": bool(leaked),
        "task": TASK,
    }
