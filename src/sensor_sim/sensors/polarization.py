"""Stokes images from the polarized film, and the fast RGB approximation of them."""

from __future__ import annotations

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES


def stokes_from_film(image: np.ndarray, names: list[str] | tuple[str, ...]) -> dict[str, np.ndarray]:
    """Mean of the R, G, and B copies. A 3-channel beauty image is rejected."""
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 15 or tuple(names) != CHANNEL_NAMES:
        raise ClosedLoopError(f"reason=physical_shortcut shape={getattr(array, 'shape', None)}")
    index = {name: position for position, name in enumerate(CHANNEL_NAMES)}
    out = {}
    for name in ("S0", "S1", "S2", "S3"):
        copies = [array[:, :, index[f"{name}.{band}"]].astype(np.float64) for band in "RGB"]
        out[name.lower()] = np.mean(np.stack(copies, axis=0), axis=0)
    return out


def stokes_from_beauty(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Four analyzer angles on one RGB frame. S0 is the mean of the analyzers."""
    luma = rgb.astype(np.float64).mean(axis=-1)
    grad_x = np.zeros_like(luma)
    grad_y = np.zeros_like(luma)
    grad_x[:, 1:-1] = luma[:, 2:] - luma[:, :-2]
    grad_y[1:-1, :] = luma[2:, :] - luma[:-2, :]
    angle = np.arctan2(grad_y, grad_x)
    analyzers = [
        luma * (0.5 + 0.5 * np.cos(2.0 * (angle - theta)))
        for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
    ]
    s0 = 0.5 * (analyzers[0] + analyzers[2])
    s1 = analyzers[0] - analyzers[2]
    s2 = analyzers[1] - analyzers[3]
    s3 = np.zeros_like(s0)
    return {"s0": s0, "s1": s1, "s2": s2, "s3": s3}


def coarse_from_beauty(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """One-pass stand-in for the light-pass filter. It does not read Mitsuba."""
    luma = rgb.astype(np.float64).mean(axis=-1)
    s0 = luma
    s1 = np.zeros_like(luma)
    s2 = np.zeros_like(luma)
    s1[:, 1:] = luma[:, 1:] - luma[:, :-1]
    s2[1:, :] = luma[1:, :] - luma[:-1, :]
    s3 = np.zeros_like(luma)
    return {"s0": s0, "s1": s1, "s2": s2, "s3": s3}


def linear_polarization(stokes: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Degree and angle of linear polarization, with an intensity floor."""
    s0 = np.maximum(stokes["s0"], 1e-4)
    dolp = np.sqrt(stokes["s1"] ** 2 + stokes["s2"] ** 2) / s0
    aolp = 0.5 * np.arctan2(stokes["s2"], stokes["s1"])
    return dolp, aolp


def polarization_mae(coarse: dict[str, np.ndarray], physical: dict[str, np.ndarray]) -> tuple[float, int]:
    """Mean absolute error on S1, S2, and S3 where physical S0 exceeds 1e-4."""
    mask = physical["s0"] > 1e-4
    count = int(np.count_nonzero(mask))
    if count == 0:
        return float("nan"), 0
    error = 0.0
    for name in ("s1", "s2", "s3"):
        error += float(np.mean(np.abs(coarse[name][mask] - physical[name][mask])))
    return error / 3.0, count
