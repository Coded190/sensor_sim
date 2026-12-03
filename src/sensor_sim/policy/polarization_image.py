"""Wrist panels from one 15-channel Mitsuba Stokes image.

The film order is ``CHANNEL_NAMES``: RGB, then S0, S1, S2, and S3, each with
R, G, and B copies. Scalar panels use the arithmetic mean of those three
copies. ``wrist_rgb`` multiplies S0 by ``2**3`` and applies the IEC sRGB
transfer, the fixed kitchen review. ``review_rgb`` scales S0 so the 99th
percentile of the per-pixel S0 mean is 1, then applies the same transfer.
The EXR itself is not modified.
"""

from __future__ import annotations

import numpy as np

from sensor_sim.scene_gen.convention import STOKES_FRAME
from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES, DOLP_AOLP_MIN, S0_MIN

EXPOSURE_STOPS = 3.0
LINEAR_SCALE = float(2.0 ** EXPOSURE_STOPS)
REVIEW_PERCENTILE = 99.0
PANEL_NAMES = ("wrist", "wrist_dolp", "wrist_aolp", "wrist_s1", "wrist_s2", "wrist_s3")


class PolarizationImageError(ValueError):
    """The Stokes buffer cannot be turned into the labeled panels."""


def stokes_components(image: np.ndarray) -> dict[str, np.ndarray]:
    """Mean of the R, G, and B copies for S0, S1, S2, and S3."""
    _check_shape(image)
    index = {name: position for position, name in enumerate(CHANNEL_NAMES)}
    components = {}
    for name in ("S0", "S1", "S2", "S3"):
        copies = [image[:, :, index[f"{name}.{band}"]].astype(np.float64) for band in "RGB"]
        components[name] = np.mean(np.stack(copies, axis=0), axis=0)
    return components


def s0_linear(image: np.ndarray) -> np.ndarray:
    """The three S0 copies. Shape ``(H, W, 3)``, linear, unscaled."""
    _check_shape(image)
    index = {name: position for position, name in enumerate(CHANNEL_NAMES)}
    return np.stack([image[:, :, index[f"S0.{band}"]].astype(np.float64) for band in "RGB"], axis=-1)


def wrist_rgb(image: np.ndarray) -> np.ndarray:
    """S0 color after exposure 3 and the sRGB transfer. Shape ``(H, W, 3)``."""
    return _srgb(np.clip(s0_linear(image) * LINEAR_SCALE, 0.0, None)).astype(np.float32)


def review_rgb(image: np.ndarray) -> tuple[np.ndarray, float, float]:
    """sRGB of S0 scaled so the 99th percentile of the per-pixel S0 mean is 1.

    ``review_p99`` is ``numpy.percentile`` (linear) of the arithmetic mean of
    S0.R, S0.G, and S0.B over every pixel. ``review_scale`` is ``1 / review_p99``
    when that percentile is positive, and 1 otherwise. The returned image is
    the IEC sRGB transfer of ``S0 * review_scale``, clipped to 0–1.
    """
    linear = s0_linear(image)
    p99 = float(np.percentile(linear.mean(axis=2), REVIEW_PERCENTILE))
    scale = 1.0 / p99 if np.isfinite(p99) and p99 > 0.0 else 1.0
    shown = _srgb(np.clip(linear * scale, 0.0, None)).astype(np.float32)
    print(f"event=review_exposure p99={p99:.6g} scale={scale:.6g} percentile={REVIEW_PERCENTILE:g}", flush=True)
    return shown, scale, p99


def polarization_panels(image: np.ndarray) -> dict[str, np.ndarray | float | int]:
    """Separate float panels. Display scaling is recorded, not baked into S1/S2/S3.

    Returned arrays:

    - ``wrist`` is the review sRGB S0, shape ``(H, W, 3)``, values in 0–1.
      ``review_scale`` maps the 99th percentile of the per-pixel S0 mean to 1.
    - ``wrist_dolp`` is DoLP in 0–1, shape ``(H, W)``.
    - ``wrist_aolp`` is radians in ``(-pi/2, pi/2]``, 0 where gated, shape ``(H, W)``.
    - ``wrist_s1``, ``wrist_s2``, ``wrist_s3`` are the mean copies, shape ``(H, W)``.

    ``s_scale`` is the shared display scale: the 99th percentile of ``|S1|``,
    ``|S2|``, and ``|S3|``, floored at ``1e-4``.
    """
    components = stokes_components(image)
    s0 = components["S0"]
    s1 = components["S1"]
    s2 = components["S2"]
    s3 = components["S3"]
    dolp = np.zeros(s0.shape, dtype=np.float64)
    valid = s0 > S0_MIN
    dolp[valid] = np.sqrt(s1[valid] ** 2 + s2[valid] ** 2) / s0[valid]
    aolp = np.zeros(s0.shape, dtype=np.float64)
    keep = valid & (dolp >= DOLP_AOLP_MIN)
    aolp[keep] = 0.5 * np.arctan2(s2[keep], s1[keep])
    scale = float(np.percentile(np.abs(np.stack([s1, s2, s3], axis=0)), 99))
    if not np.isfinite(scale):
        raise PolarizationImageError("reason=panel_scale_zero")
    scale = max(scale, S0_MIN)
    shown, review_scale, review_p99 = review_rgb(image)
    panels = {
        "wrist": shown,
        "review_scale": review_scale,
        "review_p99": review_p99,
        "wrist_dolp": dolp.astype(np.float32),
        "wrist_aolp": aolp.astype(np.float32),
        "wrist_s1": s1.astype(np.float32),
        "wrist_s2": s2.astype(np.float32),
        "wrist_s3": s3.astype(np.float32),
        "s_scale": scale,
        "wrist_aolp_keep": keep,
        "aolp_gated_count": int(np.count_nonzero(~keep)),
        "dolp_min": float(dolp.min()),
        "dolp_max": float(dolp.max()),
        "stokes_frame": STOKES_FRAME["s3_handedness"],
    }
    _check_panels(panels)
    return panels


# Display colors are for the sheet only. The stored panels stay linear.
# DoLP is clipped to 0–1, the same clip as ``display_gray``.
_DOLP_STOPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
_DOLP_COLORS = np.array(
    [
        [0.02, 0.02, 0.05],
        [0.12, 0.22, 0.72],
        [0.05, 0.72, 0.82],
        [0.95, 0.86, 0.15],
        [0.86, 0.16, 0.10],
    ],
    dtype=np.float64,
)
_STOKES_ENDS = {
    "wrist_s1": (np.array([0.15, 0.35, 0.95]), np.array([0.92, 0.18, 0.12])),
    "wrist_s2": (np.array([0.55, 0.15, 0.85]), np.array([0.15, 0.75, 0.25])),
    "wrist_s3": (np.array([0.05, 0.65, 0.70]), np.array([0.95, 0.55, 0.08])),
}
_STOKES_ZERO = np.array([0.18, 0.18, 0.18], dtype=np.float64)


def display_color(panel: str, values: np.ndarray, *, s_scale: float, aolp_keep: np.ndarray | None = None) -> np.ndarray:
    """RGB in 0–1 for one polarization panel.

    DoLP uses five stops from black through blue, cyan, and yellow to red.
    Values outside 0–1 clip to the end stops. AoLP maps ``(-pi/2, pi/2]``
    onto hue 0–0.75 (red, green, blue) so the two ends stay different.
    Gated AoLP pixels are black. S1–S3 share ``s_scale``: zero is dark gray,
    the negative end is the first color of the pair, and the positive end is
    the second. S1 is blue/red, S2 is purple/green, S3 is teal/orange.
    """
    array = np.asarray(values, dtype=np.float64)
    if panel == "wrist_dolp":
        rgb = _lerp_stops(np.clip(array, 0.0, 1.0), _DOLP_STOPS, _DOLP_COLORS)
    elif panel == "wrist_aolp":
        hue = 0.75 * np.clip((array + np.pi / 2.0) / np.pi, 0.0, 1.0)
        rgb = _hsv_to_rgb(hue, np.ones_like(hue), np.ones_like(hue))
        if aolp_keep is not None:
            rgb[~np.asarray(aolp_keep, dtype=bool)] = 0.0
    elif panel in _STOKES_ENDS:
        if not np.isfinite(s_scale) or s_scale <= 0.0:
            raise PolarizationImageError("reason=panel_scale_zero")
        signed = np.clip(array / s_scale, -1.0, 1.0)
        negative, positive = _STOKES_ENDS[panel]
        weight = np.abs(signed)[..., None]
        end = np.where(signed[..., None] >= 0.0, positive, negative)
        rgb = (1.0 - weight) * _STOKES_ZERO + weight * end
    else:
        raise PolarizationImageError(f"reason=panel_shape panel={panel}")
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def _lerp_stops(values: np.ndarray, stops: np.ndarray, colors: np.ndarray) -> np.ndarray:
    position = np.clip(np.asarray(values, dtype=np.float64), float(stops[0]), float(stops[-1]))
    index = np.searchsorted(stops, position, side="right") - 1
    index = np.clip(index, 0, len(stops) - 2)
    span = stops[index + 1] - stops[index]
    local = (position - stops[index]) / np.maximum(span, 1e-12)
    return (1.0 - local[..., None]) * colors[index] + local[..., None] * colors[index + 1]


def _hsv_to_rgb(hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> np.ndarray:
    sector = np.floor(hue * 6.0).astype(np.int32) % 6
    fraction = hue * 6.0 - np.floor(hue * 6.0)
    p = value * (1.0 - saturation)
    q = value * (1.0 - fraction * saturation)
    t = value * (1.0 - (1.0 - fraction) * saturation)
    channels = (
        (value, t, p),
        (q, value, p),
        (p, value, t),
        (p, q, value),
        (t, p, value),
        (value, p, q),
    )
    rgb = np.empty(hue.shape + (3,), dtype=np.float64)
    for index, (red, green, blue) in enumerate(channels):
        mask = sector == index
        rgb[mask, 0] = red[mask]
        rgb[mask, 1] = green[mask]
        rgb[mask, 2] = blue[mask]
    return rgb


def display_gray(panel: str, values: np.ndarray, *, s_scale: float, aolp_keep: np.ndarray | None = None) -> np.ndarray:
    """Grayscale 0–1 image for one labeled panel."""
    array = np.asarray(values, dtype=np.float64)
    if panel == "wrist_dolp":
        gray = np.clip(array, 0.0, 1.0)
    elif panel == "wrist_aolp":
        gray = np.clip((array + np.pi / 2.0) / np.pi, 0.0, 1.0)
        if aolp_keep is not None:
            gray[~np.asarray(aolp_keep, dtype=bool)] = 0.0
    elif panel in {"wrist_s1", "wrist_s2", "wrist_s3"}:
        if not np.isfinite(s_scale) or s_scale <= 0.0:
            raise PolarizationImageError("reason=panel_scale_zero")
        gray = 0.5 + 0.5 * np.clip(array / s_scale, -1.0, 1.0)
    else:
        raise PolarizationImageError(f"reason=panel_shape panel={panel}")
    return gray.astype(np.float32)


def _check_shape(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 15:
        raise PolarizationImageError(f"reason=stokes_channel_count shape={getattr(image, 'shape', None)}")
    if not np.isfinite(image).all():
        raise PolarizationImageError("reason=stokes_nonfinite")


def _check_panels(panels: dict) -> None:
    color = panels["wrist"]
    if color.ndim != 3 or color.shape[2] != 3:
        raise PolarizationImageError(f"reason=panel_shape shape={color.shape}")
    for name in ("wrist_dolp", "wrist_aolp", "wrist_s1", "wrist_s2", "wrist_s3"):
        array = panels[name]
        if array.shape != color.shape[:2] or array.ndim != 2:
            raise PolarizationImageError(f"reason=panel_shape panel={name} shape={array.shape}")


def _srgb(linear: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 transfer. ``linear`` is already non-negative."""
    low = linear <= 0.0031308
    encoded = np.empty_like(linear)
    encoded[low] = 12.92 * linear[low]
    encoded[~low] = 1.055 * np.power(linear[~low], 1.0 / 2.4) - 0.055
    return np.clip(encoded, 0.0, 1.0)
