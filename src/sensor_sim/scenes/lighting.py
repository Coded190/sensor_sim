"""Per-room lighting: an area light under the ceiling above the setup, plus a scaled environment.

The scene bundles carry no lights, only a constant white environment of
radiance 1. That left kitchen1 dark (wrist-view mean luminance 0.05: light only
enters through openings), the diningroom washed out (it has no ceiling, so 70 %
of wrist-view pixels exceed radiance 1), and the ultramodern setup black (a 2 m
cube encloses it). The old fixed ceiling panel at (14.4, 5.95, 2.2) m lights
none of the three setups.

``<scene>/lighting.json`` (next to ``placement.json``) replaces it::

    {"environment_radiance": a, "panels": [{"center_m": [x, y, z], "size_m": [w, h], "radiance": b}], ...}

``sensor-sim scenes light`` writes the file. It places one downward
``PANEL_SIZE_M`` panel over the middle of the base, T and goal, ``PANEL_CLEARANCE_M``
below the lowest surface above the setup, and at most ``PANEL_MAX_HEIGHT_M``
above the counter. It renders the calibration view once with only the
environment (radiance 1) and once with only the panel (radiance 1). Rendering
is linear in each light's radiance, so it then picks ``a`` and ``b`` exactly:
the environment gives ``AMBIENT_SHARE`` of the mean luminance, the total mean
is ``TARGET_MEAN``, and the 99th percentile stays at or below ``P99_MAX``.
Approximate RGB and the event emulators read linear radiance (1.0 maps to 255), so the
absolute level matters; the physical camera re-exposes per episode anyway.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LIGHTING_FILE = "lighting.json"
COLORS_LIGHTING_FILE = "lighting_colors.json"
"""The lights for ``sensors.room_colors``. Colored rooms reflect a different share of the light than gray ones."""
PANEL_SIZE_M = (1.0, 1.0)
PANEL_CLEARANCE_M = 0.05
PANEL_MAX_HEIGHT_M = 1.6
MIN_HEADROOM_M = 0.3
TARGET_MEAN = 0.3
P99_MAX = 0.9
AMBIENT_SHARE = 0.3
CALIBRATION_FILM_PX = 256
CALIBRATION_SPP = 128
PANEL_PREFIX = "light_panel_"


def lighting_path(scene: str, room_colors: bool = False) -> Path:
    from sensor_sim.paths import scene_root

    return scene_root(scene) / (COLORS_LIGHTING_FILE if room_colors else LIGHTING_FILE)


def load_lighting(scene_dir: Path, room_colors: bool = False) -> dict | None:
    """The room's ``lighting.json`` (``lighting_colors.json`` for a colored room), or None when it has none."""
    path = Path(scene_dir) / (COLORS_LIGHTING_FILE if room_colors else LIGHTING_FILE)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def panel_shape(center_m, size_m, radiance: float) -> dict:
    """A one-sided rectangle emitter facing straight down."""
    import mitsuba as mi

    center = np.asarray(center_m, dtype=np.float64)
    to_world = mi.ScalarTransform4f().look_at(
        origin=center.tolist(), target=(center - [0.0, 0.0, 1.0]).tolist(), up=[0.0, 1.0, 0.0]
    )
    to_world = to_world @ mi.ScalarTransform4f().scale([size_m[0] / 2.0, size_m[1] / 2.0, 1.0])
    value = float(radiance)
    return {
        "type": "rectangle",
        "to_world": to_world,
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [value, value, value]}},
    }


def apply_lighting(scene: dict, lighting: dict) -> None:
    """Scale the environment and add the panels of a ``lighting.json`` record to a scene dict."""
    radiance = float(lighting.get("environment_radiance", 1.0))
    scene.pop("ceiling_panel", None)
    for key in [key for key in scene if key.startswith(PANEL_PREFIX)]:
        del scene[key]
    if radiance > 0.0:
        scene["environment"] = {"type": "constant", "radiance": {"type": "rgb", "value": [radiance] * 3}}
    else:
        scene.pop("environment", None)
    for index, panel in enumerate(lighting.get("panels") or []):
        scene[f"{PANEL_PREFIX}{index}"] = panel_shape(panel["center_m"], panel["size_m"], panel["radiance"])


def panel_geometry(placement: dict, raycaster) -> dict:
    """Where the panel goes: over the middle of base, T and goal, under the lowest surface above them."""
    points = np.array(
        [placement["base_position_m"], placement["t_position_m"], placement["goal_position_m"]], dtype=np.float64
    )
    surface = float(placement["t_position_m"][2])
    center = points[:, :2].mean(axis=0)
    half = np.asarray(PANEL_SIZE_M) / 2.0
    probes = [center] + [center + half * np.array(sign) for sign in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
    ceiling = None
    for x, y in [*probes, *points[:, :2]]:
        above = [hit.z for hit in raycaster.hits(float(x), float(y)) if hit.z > surface + MIN_HEADROOM_M]
        if above:
            ceiling = min(above) if ceiling is None else min(ceiling, min(above))
    height = surface + PANEL_MAX_HEIGHT_M
    if ceiling is not None:
        height = min(height, ceiling - PANEL_CLEARANCE_M)
    return {
        "center_m": [float(center[0]), float(center[1]), float(height)],
        "size_m": list(PANEL_SIZE_M),
        "ceiling_z_m": ceiling,
        "surface_z_m": surface,
    }


def calibration_views(placement: dict) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """``wrist``: 25 cm past the base toward the goal, 45 cm above the counter, looking at the T-goal midpoint.

    ``over``: 90 cm behind the base, 90 cm up, same target. Both are fixed
    stand-ins for the arm's camera; the wrist view is the one calibrated.
    """
    base = np.asarray(placement["base_position_m"], dtype=np.float64)
    tee = np.asarray(placement["t_position_m"], dtype=np.float64)
    goal = np.asarray(placement["goal_position_m"], dtype=np.float64)
    target = (tee + goal) / 2.0
    push = goal[:2] - base[:2]
    push = push / np.linalg.norm(push)
    surface = float(tee[2])
    return {
        "wrist": (np.array([*(base[:2] + 0.25 * push), surface + 0.45]), target, 60.0),
        "over": (np.array([*(base[:2] - 0.9 * push), surface + 0.9]), target, 70.0),
    }


def luminance(image: np.ndarray) -> np.ndarray:
    from sensor_sim.sensors.measurements import CHANNEL_NAMES

    rgb = np.stack([image[..., CHANNEL_NAMES.index(c)] for c in "RGB"], axis=-1)
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def solve_radiance(env_lum: np.ndarray, panel_lum: np.ndarray) -> tuple[float, float]:
    """Environment and panel radiance that meet ``TARGET_MEAN``, ``AMBIENT_SHARE`` and ``P99_MAX``.

    ``env_lum`` and ``panel_lum`` are luminance images rendered with each light alone at radiance 1.
    """
    env_mean = float(env_lum.mean())
    panel_mean = float(panel_lum.mean())
    if panel_mean <= 0.0:
        raise ValueError("reason=panel_invisible the panel does not light the calibration view")
    env = AMBIENT_SHARE * TARGET_MEAN / env_mean if env_mean > 0.0 else 0.0
    panel = (TARGET_MEAN - env * env_mean) / panel_mean
    p99 = float(np.percentile(env * env_lum + panel * panel_lum, 99))
    if p99 > P99_MAX:
        env, panel = env * P99_MAX / p99, panel * P99_MAX / p99
    return float(env), float(panel)


def _render(base_scene: dict, view, lighting: dict) -> np.ndarray:
    import mitsuba as mi

    origin, target, fov = view
    scene = dict(base_scene)
    apply_lighting(scene, lighting)
    scene["sensor"] = {
        "type": "perspective",
        "fov": float(fov),
        "to_world": mi.ScalarTransform4f().look_at(origin=origin.tolist(), target=target.tolist(), up=[0, 0, 1]),
        "sampler": {"type": "independent"},
        "film": {
            "type": "hdrfilm",
            "width": CALIBRATION_FILM_PX,
            "height": CALIBRATION_FILM_PX,
            "pixel_format": "rgb",
            "rfilter": {"type": "box"},
        },
    }
    return np.array(mi.render(mi.load_dict(scene), spp=CALIBRATION_SPP))  # default seed 0


def _stats(lum: np.ndarray) -> dict:
    return {
        "mean": round(float(lum.mean()), 4),
        "p50": round(float(np.median(lum)), 4),
        "p99": round(float(np.percentile(lum, 99)), 4),
        "above_1_frac": round(float((lum > 1.0).mean()), 4),
    }


def calibrate(scene: str, room_colors: bool = False) -> dict:
    """Place and calibrate the room's panel, write its lighting file and return the record. Needs the GPU."""
    from sensor_sim.paths import data_root
    from sensor_sim.scenes.bundle import bundle_meshes
    from sensor_sim.scenes.placement import load_placement
    from sensor_sim.scenes.support import RoomRaycaster
    from sensor_sim.sensors.mitsuba.wrist import MitsubaWrist
    from sensor_sim.utils.events import event_line

    placement = load_placement(scene)
    geometry = panel_geometry(placement, RoomRaycaster(bundle_meshes(data_root(), scene)))
    panel = {"center_m": geometry["center_m"], "size_m": geometry["size_m"]}
    views = calibration_views(placement)
    wrist = MitsubaWrist(scene, CALIBRATION_SPP, film_px=CALIBRATION_FILM_PX, seed=0, room_colors=room_colors)
    try:
        base = dict(wrist.scene)
        env_only = {"environment_radiance": 1.0, "panels": []}
        panel_only = {"environment_radiance": 0.0, "panels": [{**panel, "radiance": 1.0}]}
        lum = {
            name: (luminance(_render(base, view, env_only)), luminance(_render(base, view, panel_only)))
            for name, view in views.items()
        }
    finally:
        wrist.close()
    env, radiance = solve_radiance(*lum["wrist"])
    record = {
        "_doc": "Written by `sensor-sim scenes light`; see src/sensor_sim/scenes/lighting.py.",
        "environment_radiance": round(env, 6),
        "panels": [{**panel, "radiance": round(radiance, 6)}],
        "ceiling_z_m": geometry["ceiling_z_m"],
        "surface_z_m": geometry["surface_z_m"],
        "calibration": {
            "target_mean": TARGET_MEAN,
            "ambient_share": AMBIENT_SHARE,
            "p99_max": P99_MAX,
            "film_px": CALIBRATION_FILM_PX,
            "spp": CALIBRATION_SPP,
            "views": {
                name: {
                    "before": _stats(env_lum),
                    "after": _stats(env * env_lum + radiance * panel_lum),
                }
                for name, (env_lum, panel_lum) in lum.items()
            },
        },
    }
    (data_root() / "scenes" / scene / lighting_path(scene, room_colors).name).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    after = record["calibration"]["views"]["wrist"]["after"]
    event_line(
        "scene_light",
        scene=scene,
        room_colors=int(room_colors),
        environment_radiance=record["environment_radiance"],
        panel_radiance=record["panels"][0]["radiance"],
        panel_z_m=geometry["center_m"][2],
        wrist_mean=after["mean"],
        wrist_p99=after["p99"],
    )
    return record
