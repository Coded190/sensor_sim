"""Reduced-contrast Kitchen1 push study. Keep the raised T and its physical edges."""

import numpy as np

CELLS = tuple(f"raised-{m}-{v}" for m in ("matte", "plastic") for v in ("nominal", "oblique"))
# Retired lateral offsets. Their approach frames lose the T. Kept so old evidence can be replayed.
LATERAL = ("minus100", "plus80")
CELLS += tuple(f"raised-{m}-{v}" for m in ("matte", "plastic") for v in LATERAL)
# Rear side mounts. A camera beside or ahead of the hand sees the hand mirrored in the T, which
# cancels the polarization signal. From behind, the mirror direction leaves over the far side.
# Metres in the wrist camera's horizontal frame: side, forward, up, aim forward, aim side. Then fov in degrees.
MOUNTS = {
    "left": (-0.22, -0.14, 0.075, 0.08, -0.055, 50.0),
    "right": (0.22, -0.14, 0.075, 0.08, 0.055, 54.0),
}
AIM_DROP_M = 0.15
VIEWS = tuple(MOUNTS)
PAIRED = tuple(f"raised-{m}-{v}" for m in ("matte", "plastic") for v in VIEWS)
FILM = tuple(f"film-control-{v}" for v in VIEWS)
NATIVE = tuple(f"retarder-control-{v}" for v in VIEWS)
CELLS += PAIRED + FILM + NATIVE
WIDTH = 0.005


def lateral(camera, view):
    forward = np.subtract(camera["target_m"], camera["origin_m"])
    side = np.cross(forward, [0.0, 0.0, 1.0])
    length = np.linalg.norm(side)
    if not length:
        raise ValueError("vertical wrist axis")
    offset = {"minus100": -0.1, "plus80": 0.08}[view]
    return dict(camera, origin_m=(np.asarray(camera["origin_m"]) + offset * side / length).tolist())


def mount(camera, view):
    side, forward, up, aim, aside, fov = MOUNTS[view]
    origin = np.asarray(camera["origin_m"], dtype=float)
    ahead = np.subtract(camera["target_m"], origin)
    ahead[2] = 0
    length = np.linalg.norm(ahead)
    if not length:
        raise ValueError("vertical wrist axis")
    ahead /= length
    right = np.cross(ahead, [0.0, 0.0, 1.0])
    return dict(
        camera,
        origin_m=(origin + side * right + forward * ahead + [0, 0, up]).tolist(),
        target_m=(origin + aim * ahead + aside * right - [0, 0, AIM_DROP_M]).tolist(),
        up=[0.0, 0.0, 1.0],
        fov_deg=fov,
    )


def adjust(camera, view):
    if view in MOUNTS:
        return mount(camera, view)
    return oblique(camera) if view == "oblique" else lateral(camera, view)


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
    for scene in (wrist.scene, wrist.rgb_scene, wrist.rgb_scene_approximate, wrist.rgb_scene_right):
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

        if challenge in NATIVE:
            backlight(scene)


def backlight(scene):
    """Ideal backlit table. T is a rotating lossless half-wave film on an index-matched support."""
    import mitsuba as mi

    t = mi.ScalarTransform4f

    def panel(z):
        return dict(type="rectangle", to_world=t.translate([-2.275, 0.1, z]) @ t.scale([0.28, 0.375, 1]))

    scene.pop("mesh_25")
    scene.pop("group_mesh_25_room")
    scene["backlight"] = dict(panel(-0.005), emitter=dict(type="area", radiance=0.65))
    scene["sheet"] = dict(panel(0.002), bsdf=dict(type="polarizer", theta=0.0))
    scene["grp_dyn_t_stem"] = {"type": "shapegroup"}
    for name, y, w, h in [("stem", -0.002, 0.0075, 0.018), ("bar", 0.022, 0.025, 0.006)]:
        scene["grp_dyn_t_stem"][name] = dict(
            type="rectangle",
            to_world=t.translate([0, y, 0.006]) @ t.scale([w, h, 1]),
            bsdf=dict(type="retarder", theta=0.0, delta=180.0),
        )
