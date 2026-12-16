"""Reduced-contrast Kitchen1 push study. Keep the raised T and its physical edges."""

import numpy as np

CELLS = tuple(f"raised-{m}-{v}" for m in ("matte", "plastic") for v in ("nominal", "oblique"))
VIEWS = ("minus100", "plus80")
PAIRED = tuple(f"raised-{m}-{v}" for m in ("matte", "plastic") for v in VIEWS)
CELLS += PAIRED
WIDTH = 0.005


def lateral(camera, view):
    forward = np.subtract(camera["target_m"], camera["origin_m"])
    side = np.cross(forward, [0.0, 0.0, 1.0])
    length = np.linalg.norm(side)
    if not length:
        raise ValueError("vertical wrist axis")
    offset = {"minus100": -0.1, "plus80": 0.08}[view]
    return dict(camera, origin_m=(np.asarray(camera["origin_m"]) + offset * side / length).tolist())


def oblique(camera):
    forward = np.subtract(camera["target_m"], camera["origin_m"])
    forward[2] = 0
    length = np.linalg.norm(forward)
    if not length:
        raise ValueError("vertical wrist axis")
    origin = np.array(camera["origin_m"]) - 0.07 * forward / length - [0, 0, 0.04]
    return dict(camera, origin_m=origin.tolist())


def configure_raised(wrist, challenge):
    from sensor_sim.scenes.lighting import apply_lighting
    from sensor_sim.sensors.mitsuba.backend import override_bsdf

    if challenge not in CELLS:
        raise ValueError(challenge)
    for scene in (wrist.scene, wrist.rgb_scene, wrist.rgb_scene_fast, wrist.rgb_scene_right):
        for name in list(scene):
            if name.startswith(("mesh_", "group_mesh_")) and name not in ("mesh_25", "group_mesh_25_room"):
                del scene[name]
        apply_lighting(scene, {"environment_radiance": 0.6})
        diffuse = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.55] * 3}}
        scene["group_mesh_25_room"]["mesh"]["bsdf"] = {"type": "twosided", "bsdf": diffuse}
        scene["grp_dyn_t_stem"]["mesh"]["bsdf"] = (
            override_bsdf(diffuse, {"bsdf": "pplastic", "roughness": 0.2, "ior": 1.5})
            if challenge.startswith("raised-plastic-")
            else diffuse
        )
