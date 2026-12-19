"""Stokes images from the polarized film, and the approximate RGB approximation of them."""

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


LINEAR_STOKES = ("s0", "s1", "s2")
"""What a division-of-focal-plane polarization camera measures. Its four linear analyzers (0, 45, 90 and
135 degrees, e.g. Sony IMX250MZR) cannot see circular polarization, so S3 is not a measurement of
either stack. Mitsuba's polarized render still computes S3; ``linear_stokes`` drops it."""


def linear_stokes(stokes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """S0, S1 and S2 of a Stokes dict; S3 is dropped."""
    return {name: stokes[name] for name in LINEAR_STOKES}


REFRACTIVE_INDEX = 1.5
"""Assumed index of every surface for the approximate model: a typical dielectric (glass, plastic, paint)."""


def camera_rays(wrist: dict, height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World ray direction per pixel, and the image's right and up axes, for Mitsuba's ``look_at`` camera.

    ``fov_deg`` spans the image width (``fov_axis="x"``). Row 0 is the top of the image.
    """
    origin = np.asarray(wrist["origin_m"], dtype=np.float64)
    forward = np.asarray(wrist["target_m"], dtype=np.float64) - origin
    forward /= np.linalg.norm(forward)
    left = np.cross(np.asarray(wrist["up"], dtype=np.float64), forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    right = -left
    half = np.tan(np.radians(float(wrist["fov_deg"])) / 2.0)
    xs = ((np.arange(width) + 0.5) / width * 2.0 - 1.0) * half
    ys = (1.0 - (np.arange(height) + 0.5) / height * 2.0) * half * height / width
    rays = forward + xs[None, :, None] * right + ys[:, None, None] * up
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays, right, up


def diffuse_dolp(cos_theta: np.ndarray, n: float = REFRACTIVE_INDEX) -> np.ndarray:
    """Degree of linear polarization of diffuse reflection at emission angle theta (Atkinson & Hancock 2006, eq. 3)."""
    cos_theta = np.clip(np.asarray(cos_theta, dtype=np.float64), 0.0, 1.0)
    sin2 = 1.0 - cos_theta**2
    numerator = (n - 1.0 / n) ** 2 * sin2
    denominator = 2.0 + 2.0 * n**2 - (n + 1.0 / n) ** 2 * sin2 + 4.0 * cos_theta * np.sqrt(n**2 - sin2)
    return numerator / denominator


def view_cosine(normals: np.ndarray, wrist: dict) -> np.ndarray:
    """Cosine of the angle between each surface normal and the view ray. 0 where there is no normal."""
    normal = np.asarray(normals, dtype=np.float64)
    rays, _right, _up = camera_rays(wrist, *normal.shape[:2])
    length = np.linalg.norm(normal, axis=-1)
    facing = np.abs(np.sum(normal * rays, axis=-1))
    return np.where(length > 1e-6, facing / np.maximum(length, 1e-12), 0.0)


def fresnel_diffuse_stokes(rgb: np.ndarray, normals: np.ndarray, wrist: dict) -> dict[str, np.ndarray]:
    """Approximate polarization: Stokes from one RGB render and its shading normals.

    S0 is the mean of R, G, B. DoLP is the diffuse Fresnel model at the angle
    between the normal and the view ray. The angle of polarization is the
    normal projected on the image (diffuse light is polarized in the plane of
    incidence). There is no S3 (``LINEAR_STOKES``). The model ignores specular and metal reflection, and
    every surface has index 1.5.
    """
    image = np.asarray(rgb, dtype=np.float64)
    normal = np.asarray(normals, dtype=np.float64)
    height, width = image.shape[:2]
    if normal.shape != (height, width, 3):
        raise ClosedLoopError(f"reason=approximate_normals_missing shape={getattr(normal, 'shape', None)}")
    s0 = image.mean(axis=-1)
    rays, right, up = camera_rays(wrist, height, width)
    length = np.linalg.norm(normal, axis=-1)
    hit = length > 1e-6
    unit = np.where(hit[..., None], normal / np.maximum(length, 1e-12)[..., None], 0.0)
    facing = np.sum(unit * rays, axis=-1)
    unit = np.where((facing > 0.0)[..., None], -unit, unit)  # face the camera
    cos_theta = np.abs(facing)
    dolp = np.where(hit, diffuse_dolp(cos_theta), 0.0)
    phi = np.arctan2(unit @ up, unit @ right)
    s1 = s0 * dolp * np.cos(2.0 * phi)
    s2 = s0 * dolp * np.sin(2.0 * phi)
    return {"s0": s0, "s1": s1, "s2": s2}


def linear_polarization(stokes: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Degree and angle of linear polarization, with an intensity floor."""
    s0 = np.maximum(stokes["s0"], 1e-4)
    dolp = np.sqrt(stokes["s1"] ** 2 + stokes["s2"] ** 2) / s0
    aolp = 0.5 * np.arctan2(stokes["s2"], stokes["s1"])
    return dolp, aolp


def polarization_mae(coarse: dict[str, np.ndarray], physical: dict[str, np.ndarray]) -> tuple[float, int]:
    """Mean absolute error on S1 and S2 where physical S0 exceeds 1e-4.

    Until 2026-12-18 S3 was a third term (approximate S3 was 0), so older ``stokes_mae`` values are 2/3 of the
    S1-S2 error plus a third of physical |S3|.
    """
    mask = physical["s0"] > 1e-4
    count = int(np.count_nonzero(mask))
    if count == 0:
        return float("nan"), 0
    error = 0.0
    for name in ("s1", "s2"):
        error += float(np.mean(np.abs(coarse[name][mask] - physical[name][mask])))
    return error / 2.0, count
