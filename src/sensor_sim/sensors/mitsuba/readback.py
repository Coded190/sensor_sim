"""Read back the settings a Mitsuba sensor session actually uses, and compare them with the config.

``effective`` reads the loaded Mitsuba objects (film size, sampler, every integrator's path depth) and the session
and camera attributes that the renders and emulators read. Scenes are loaded at their first render, so call it after
one measurement. ``mismatches`` lists every difference from a ``SensorConfig``; an empty list means every field in
``READ_BACK`` reached the renderer. ``NOT_READ_BACK`` names the remaining fields and why, so a new config field
cannot be silently accepted and ignored (tests/test_render_controls.py checks that the two sets cover the config).
"""

from __future__ import annotations

import re

UNBOUNDED = 2**32 - 1  # Mitsuba prints max_depth -1 as this unsigned value
LEGACY_DEPTH = {"stokes": 8, "rgb": -1, "rgb_right": -1, "rgb_approximate": -1}

READ_BACK = (
    "film_px",
    "spp",
    "max_depth",
    "save_stokes",
    "analyzer_gain",
    "event_subframes",
    "indirect_itof",
    "itof_subpixels",
    "polarization_sensor",
    "room_material",
    "rectify_stereo",
    "stereo_parallel",
    "stereo_policy_res",
    "stereo_shared_film",
    "challenge",
)
NOT_READ_BACK = {
    "renderer": "selects the sensor backend; a wrong name fails at registry lookup",
    "extra": "names registered extra sensors; an unknown name fails at registry lookup",
    "room_colors": "changes scene materials and lights; covered by the scene provenance digest, not read back",
}


def _depths(text: str) -> list[int]:
    return [-1 if int(v) == UNBOUNDED else int(v) for v in re.findall(r"max_depth = (\d+)", text)]


def path_depths(integrator) -> list[int]:
    """Depth of every loaded path tracer, found by traversing nested integrators.

    The Stokes integrator prints no nested settings, so its string alone cannot be read back.
    """
    import mitsuba as mi

    class Children(mi.TraversalCallback):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def put(self, name, value, flags):
            self.out.append(value)

    found: list[int] = []

    def walk(node) -> None:
        text = str(node)
        if text.startswith("PathIntegrator"):
            found.extend(_depths(text))
            return
        children: list = []
        node.traverse(Children(children))
        for child in children:
            if isinstance(child, mi.Object):
                walk(child)

    walk(integrator)
    return found


def effective(session) -> dict:
    """What the loaded scenes, the wrist renderer, the session and the camera model will use."""
    from sensor_sim.sensors.mitsuba.backend import _BOUND, room_bsdf_counts

    wrist = session.render
    scenes = {}
    for name, scene in (
        ("stokes", wrist.scene),
        ("rgb", wrist.rgb_scene),
        ("rgb_right", wrist.rgb_scene_right),
        ("rgb_approximate", wrist.rgb_scene_approximate),
    ):
        bound = _BOUND.get(id(scene))
        if bound is None:
            continue
        loaded = bound[0]
        text = str(loaded.integrator())
        sensor = loaded.sensors()[0]
        scenes[name] = dict(
            variant=loaded.variant_name(),
            film=[int(v) for v in sensor.film().size()],
            max_depth=path_depths(loaded.integrator()),
            integrator=text.split("[", 1)[0].strip(),
            room_bsdfs=room_bsdf_counts(scene),
        )
    camera = session.camera
    return dict(
        scenes=scenes,
        wrist=dict(
            film_px=wrist.film_px,
            max_depth=getattr(wrist, "max_depth", 0),
            save_stokes=bool(getattr(wrist, "save_stokes", True)),
            analyzer_gain=int(wrist.analyzer_gain),
            room_material=str(getattr(wrist, "room_material", "diffuse")),
            stereo_policy_res=wrist.stereo_policy_res,
            stereo_shared_film=wrist.stereo_shared_film,
            raised_view=wrist.raised_view,
            retarder=wrist.retarder,
            light_transition=wrist.light_scale is not None,
        ),
        session=dict(
            spp=session.spp,
            event_subframes=session.event_subframes,
            indirect_itof=session.indirect_itof,
            itof_subpixels=session.itof_subpixels,
            wrist_itof_subpixels=int(getattr(wrist, "itof_subpixels", 0)),
            rectify_stereo=session.rectify_stereo,
            stereo_parallel=session.stereo_parallel,
            polarization_sensor=str(getattr(session, "polarization_sensor", "ideal")),
        ),
        camera=dict(max_e_per_unit=camera.max_e_per_unit),
    )


def mismatches(state: dict, sensors) -> list[str]:
    """Differences between ``effective`` output and the ``SensorConfig`` that built the session."""
    from sensor_sim.scenes.challenges import DIM_MAX_E_PER_UNIT
    from sensor_sim.scenes.reduced import CELLS

    errors = []
    w, s = state["wrist"], state["session"]
    if not state["scenes"]:
        errors.append("no loaded scene; render once before reading back")
    for name, scene in state["scenes"].items():
        from sensor_sim.sensors.mitsuba.variant import RGB_VARIANT, VARIANT

        if scene["variant"] != (VARIANT if name == "stokes" else RGB_VARIANT):
            errors.append(f"{name}.variant mismatch")
        expected_depth = LEGACY_DEPTH[name] if sensors.max_depth == 0 else sensors.max_depth
        if scene["max_depth"] != [expected_depth]:
            errors.append(f"{name}.max_depth {scene['max_depth']} != [{expected_depth}]")
        policy_res = sensors.stereo_policy_res and name != "stokes"
        px = 128 if policy_res else sensors.film_px
        if scene["film"] != [px, px]:
            errors.append(f"{name}.film {scene['film']} != {[px, px]}")
        # pplastic leaves no matte room surface; the scene dict is what Mitsuba loaded.
        if sensors.room_material == "pplastic" and scene["room_bsdfs"].get("diffuse", 0):
            errors.append(f"{name}.room_bsdfs has {scene['room_bsdfs']['diffuse']} diffuse meshes under pplastic")
    for key, actual in (
        ("film_px", w["film_px"]),
        ("max_depth", w["max_depth"]),
        ("save_stokes", w["save_stokes"]),
        ("analyzer_gain", w["analyzer_gain"]),
        ("room_material", w["room_material"]),
        ("polarization_sensor", s["polarization_sensor"]),
        ("stereo_policy_res", w["stereo_policy_res"]),
        ("stereo_shared_film", w["stereo_shared_film"]),
        ("spp", s["spp"]),
        ("event_subframes", s["event_subframes"]),
        ("indirect_itof", s["indirect_itof"]),
        ("itof_subpixels", s["itof_subpixels"]),
        ("itof_subpixels", s["wrist_itof_subpixels"]),
        ("rectify_stereo", s["rectify_stereo"]),
        ("stereo_parallel", s["stereo_parallel"]),
    ):
        if actual != getattr(sensors, key):
            errors.append(f"{key} {actual!r} != {getattr(sensors, key)!r}")
    challenge = sensors.challenge
    expected = dict(
        raised_view=challenge.split("-")[-1] if challenge in CELLS else "",
        retarder=challenge.startswith("retarder-control-"),
        light_transition=challenge == "light-transition",
    )
    for key, value in expected.items():
        if w[key] != value:
            errors.append(f"challenge {challenge!r}: {key} {w[key]!r} != {value!r}")
    exposure = DIM_MAX_E_PER_UNIT if challenge == "dim" else None
    if state["camera"]["max_e_per_unit"] != exposure:
        errors.append(f"camera.max_e_per_unit {state['camera']['max_e_per_unit']!r} != {exposure!r}")
    return errors
