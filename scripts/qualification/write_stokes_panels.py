"""Write RGB, Stokes, DoLP, and AoLP PNGs from one Stokes EXR."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sensor_sim.policy.polarization_image import display_color
from sensor_sim.scene_gen.convention import STOKES_FRAME
from sensor_sim.scene_gen.indoor_mitsuba import _bitmap_names, require_variant, write_rgb_png
from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES, DOLP_AOLP_MIN, S0_MIN, polarization_from_stokes

DOLP_DISPLAY = "DoLP color stops at 0, 0.25, 0.5, 0.75, 1 are black, blue, cyan, yellow, red. Value is sqrt(S1^2 + S2^2) / S0 where S0 > 1e-4, else 0."
AOLP_DISPLAY = "AoLP hue maps -pi/2 to pi/2 onto hue 0 to 0.75 (red, green, blue). Black where DoLP < 0.05 or S0 <= 1e-4."


def _mean_component(image: np.ndarray, offset: int) -> np.ndarray:
    return image[:, :, offset : offset + 3].mean(axis=2)


def _srgb(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, 0.0, 1.0)
    encoded = np.where(clipped <= 0.0031308, 12.92 * clipped, 1.055 * np.power(clipped, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)


def _diverging(values: np.ndarray) -> tuple[np.ndarray, float]:
    limit = float(np.quantile(np.abs(values), 0.99))
    if limit <= 0:
        limit = 1.0
    scaled = np.clip(values / limit, -1.0, 1.0)
    red = np.where(scaled >= 0, 255, np.rint(255 * (1 + scaled))).astype(np.uint8)
    blue = np.where(scaled <= 0, 255, np.rint(255 * (1 - scaled))).astype(np.uint8)
    green = np.rint(255 * (1 - np.abs(scaled))).astype(np.uint8)
    return np.dstack([red, green, blue]), limit


def _label(image: np.ndarray, text: str) -> Image.Image:
    picture = Image.fromarray(image)
    canvas = Image.new("RGB", (picture.width, picture.height + 28), (0, 0, 0))
    canvas.paste(picture, (0, 0))
    ImageDraw.Draw(canvas).text((8, picture.height + 6), text, fill=(240, 240, 240))
    return canvas


def write_panels(exr: Path, directory: Path) -> dict:
    import mitsuba as mi

    require_variant()
    bitmap = mi.Bitmap(str(exr))
    names = _bitmap_names(bitmap)
    image = np.array(bitmap)
    if image.shape[2] != 15:
        raise RuntimeError(f"reason=channel_count shape={image.shape}")
    rgb = directory / "rgb.png"
    write_rgb_png(exr, rgb)
    s0 = _mean_component(image, 3)
    s1 = _mean_component(image, 6)
    s2 = _mean_component(image, 9)
    s3 = _mean_component(image, 12)
    polar = polarization_from_stokes(s0, s1, s2)
    limits = {}
    _label(_srgb(s0), "S0 mean of S0.R S0.G S0.B, sRGB, clip 0 to 1").save(directory / "s0.png")
    for name, values in (("s1", s1), ("s2", s2), ("s3", s3)):
        panel, limit = _diverging(values)
        limits[name] = limit
        _label(panel, f"{name.upper()} mean of spectral copies, diverging limit {limit:.6g} = 99th percentile of absolute value").save(directory / f"{name}.png")
    dolp = polar["dolp"]
    dolp_rgb = np.rint(np.clip(display_color("wrist_dolp", dolp, s_scale=1.0), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(dolp_rgb).save(directory / "dolp.png")
    aolp = polar["aolp"]
    keep = (s0 > S0_MIN) & (dolp >= DOLP_AOLP_MIN)
    aolp_rgb = np.rint(np.clip(display_color("wrist_aolp", aolp, s_scale=1.0, aolp_keep=keep), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(aolp_rgb).save(directory / "aolp.png")
    report = {
        "exr": str(exr),
        "shape": list(image.shape),
        "dtype": str(image.dtype),
        "channel_names_expected": list(CHANNEL_NAMES),
        "bitmap_field_names": names,
        "diverging_limits": limits,
        "dolp_definition": "sqrt(S1^2 + S2^2) / S0 where S0 > 1e-4, else 0",
        "aolp_definition": "0.5 * atan2(S2, S1), stored as 0 where DoLP < 0.05 or S0 <= 1e-4",
        "dolp_display": DOLP_DISPLAY,
        "aolp_display": AOLP_DISPLAY,
        "s3_sign": STOKES_FRAME["s3_handedness"],
        "s3_sign_independently_remeasured": False,
        "finite": bool(np.isfinite(image).all()),
    }
    (directory / "panel_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
