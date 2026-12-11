"""Ceiling panel radiometry and the shared T-piece tilt."""

from __future__ import annotations

import math

import numpy as np

from sensor_sim.utils.events import LOGGER

PANEL_CENTER_M = (14.369, 5.952, 2.20)


PANEL_SIZE_M = (0.8, 0.8)


PANEL_NORMAL = (0.0, 0.0, -1.0)


PANEL_RADIANCE = 200.0


PANEL_AREA_M2 = PANEL_SIZE_M[0] * PANEL_SIZE_M[1]


PANEL_POWER_W = float(math.pi * PANEL_RADIANCE * PANEL_AREA_M2)


# UsdLux intensity is not Mitsuba radiance. This is the number written on the prim.
USD_INTENSITY = 200.0


def panel_record() -> dict:
    """Radiometric settings for the ceiling panel."""
    return {
        "center_m": list(PANEL_CENTER_M),
        "size_m": list(PANEL_SIZE_M),
        "normal": list(PANEL_NORMAL),
        "radiance": PANEL_RADIANCE,
        "area_m2": PANEL_AREA_M2,
        "power_w": PANEL_POWER_W,
        "power_definition": "pi * radiance * area, Lambertian area emitter",
        "usd_intensity": USD_INTENSITY,
        "usd_intensity_note": "UsdLux RectLight intensity is not Mitsuba radiance and is not watts",
    }


def add_ceiling_panel(scene: dict) -> dict:
    """Add the downward rectangle. The two kitchen spheres and the sun map stay."""
    import mitsuba as mi

    center = np.asarray(PANEL_CENTER_M, dtype=np.float64)
    below = center + np.array([0.0, 0.0, -1.0])
    to_world = mi.ScalarTransform4f.look_at(origin=center.tolist(), target=below.tolist(), up=[0.0, 1.0, 0.0])
    half = PANEL_SIZE_M[0] / 2.0
    to_world = to_world @ mi.ScalarTransform4f.scale([half, half, 1.0])
    scene["ceiling_panel"] = {
        "type": "rectangle",
        "to_world": to_world,
        "emitter": {
            "type": "area",
            "radiance": {"type": "rgb", "value": [PANEL_RADIANCE, PANEL_RADIANCE, PANEL_RADIANCE]},
        },
    }
    info = panel_record()
    LOGGER.info(
        f"event=ceiling_panel center_m={info['center_m']} power_w={info['power_w']:.6g} "
        f"usd_intensity={USD_INTENSITY:g} radiance={PANEL_RADIANCE:g}",
    )
    return info


def plate_tilt() -> np.ndarray:
    """Tip the plate 60 degrees so the wrist ray is off the surface normal."""
    angle = np.deg2rad(60.0)
    cosine, sine = np.cos(angle), np.sin(angle)
    tilt = np.eye(4, dtype=np.float64)
    tilt[1, 1] = cosine
    tilt[1, 2] = -sine
    tilt[2, 1] = sine
    tilt[2, 2] = cosine
    return tilt
