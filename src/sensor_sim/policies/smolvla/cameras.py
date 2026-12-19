"""SmolVLA cameras for each sensor condition. NumPy only.

The LeRobot interpreter loads this file by path (``scripts/policy/train_smolvla.py``,
``scripts/policy/smolvla_worker.py``), so it must not import ``sensor_sim``.

SmolVLA's SigLIP reads 3-channel images in [0, 1]. Each image sensor becomes one
extra camera ``observation.images.<camera>``, mapped from the shared policy
layout (``sensors/policy_inputs.py``) the same way for approximate and physical:

- wrist: RGB, clipped to [0, 1];
- polarization: (DoLP, (S1/S0 + 1)/2, (S2/S0 + 1)/2);
- stereo_left, stereo_right: the two eyes, clipped;
- itof: ((I/A + 1)/2, (Q/A + 1)/2, log amplitude);
- events: (n⁺/(1 + n⁺), n⁻/(1 + n⁻), the larger of the two), from the log counts.

The IMU is appended to the 8-D state (14-D; SmolVLA pads the state to 32).
"""

from __future__ import annotations

import numpy as np

SENSOR_CAMERAS = {
    "polarization": ("polarization",),
    "stereo": ("stereo_left", "stereo_right"),
    "itof": ("itof",),
    "events": ("events",),
}
# A copy of ``sensors.measurements.SENSOR_CONDITIONS`` for the LeRobot interpreter;
# tests/test_smolvla_cameras.py keeps the two equal.
CONDITIONS = {
    "s0_rgb": ((), False),
    "polarization": (("polarization",), False),
    "stokes": (("polarization",), False),
    "stereo": (("stereo",), False),
    "itof": (("itof",), False),
    "events": (("events",), False),
    "imu": ((), True),
    "stereo_imu": (("stereo",), True),
    "all": (("polarization", "stereo", "itof", "events"), True),
}
IMAGE_PREFIX = "observation.images."
WRIST = "wrist"


def camera_names(sensors: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """The wrist camera first, then each sensor's cameras."""
    names = [WRIST]
    for sensor in sensors:
        names.extend(SENSOR_CAMERAS[sensor])
    return tuple(names)


def _clip(image: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)


def camera_image(camera: str, images: dict[str, np.ndarray], stereo_right: np.ndarray | None = None) -> np.ndarray:
    """3×H×W in [0, 1] for one camera from the policy images of one frame (or a leading batch axis)."""
    if camera == WRIST:
        return _clip(images["rgb"])
    if camera == "stereo_left":
        return _clip(images["stereo"])
    if camera == "stereo_right":
        if stereo_right is None:
            raise KeyError("stereo_right")
        return _clip(stereo_right)
    if camera == "polarization":
        value = np.asarray(images["polarization"], dtype=np.float32)
        dolp, n1, n2 = np.moveaxis(value, -3, 0)
        return _clip(np.stack([dolp, (n1 + 1) / 2, (n2 + 1) / 2], axis=-3))
    if camera == "itof":
        value = np.asarray(images["itof"], dtype=np.float32)
        i, q, amplitude = np.moveaxis(value, -3, 0)
        return _clip(np.stack([(i + 1) / 2, (q + 1) / 2, amplitude], axis=-3))
    if camera == "events":
        value = np.asarray(images["events"], dtype=np.float32)
        counts = np.expm1(np.maximum(value, 0.0))
        on, off = np.moveaxis(counts / (1.0 + counts), -3, 0)
        return _clip(np.stack([on, off, np.maximum(on, off)], axis=-3))
    raise KeyError(camera)


def smolvla_state(state: np.ndarray, imu: np.ndarray | None) -> np.ndarray:
    """The 8-D robot state, with the 6-D IMU appended when the condition reads it."""
    state = np.asarray(state, dtype=np.float32)
    if imu is None:
        return state
    return np.concatenate([state, np.asarray(imu, dtype=np.float32)], axis=-1)
