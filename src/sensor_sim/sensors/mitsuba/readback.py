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
    "event_subframes_max",
    "event_response",
    "indirect_itof",
    "itof_subpixels",
    "itof_model",
    "itof_frequencies_mhz",
    "itof_max_depth",
    "itof_spp",
    "polarization_sensor",
    "room_material",
    "arm_material",
    "camera_pixels",
    "imu_model",
    "approximate_render",
    "rgb_exposure_ms",
    "rgb_exposure_subframes",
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
    from sensor_sim.sensors.mitsuba.backend import _BOUND, arm_bsdf_counts, room_bsdf_counts

    wrist = session.render
    scenes = {}
    for name, scene in (
        ("stokes", wrist.scene),
        ("rgb", wrist.rgb_scene),
        ("rgb_right", wrist.rgb_scene_right),
        ("rgb_approximate", wrist.rgb_scene_approximate),
        *((("rgb_cheap", wrist.rgb_scene_cheap),) if getattr(wrist, "rgb_scene_cheap", None) is not None else ()),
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
            arm_bsdfs=arm_bsdf_counts(scene),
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
            arm_material=str(getattr(wrist, "arm_material", "diffuse")),
            approximate_render=str(getattr(wrist, "approximate_render", "matched")),
            stereo_policy_res=wrist.stereo_policy_res,
            stereo_shared_film=wrist.stereo_shared_film,
            raised_view=wrist.raised_view,
            retarder=wrist.retarder,
            light_transition=wrist.light_scale is not None,
        ),
        session=dict(
            spp=session.spp,
            event_subframes=session.event_subframes,
            event_subframes_max=int(getattr(session, "event_subframes_max", 16)),
            event_response=str(getattr(session, "event_response", "linlog")),
            event_light_scale=float(getattr(session, "event_light_scale", 1.0)),
            indirect_itof=session.indirect_itof,
            itof_subpixels=session.itof_subpixels,
            wrist_itof_subpixels=int(getattr(wrist, "itof_subpixels", 0)),
            itof_model=str(getattr(session, "itof_model", "samples")),
            wrist_itof_model=str(getattr(wrist, "itof_model", "samples")),
            itof_frequencies_mhz=tuple(f"{f / 1e6:g}" for f in getattr(wrist, "itof_frequencies_hz", (20e6,))),
            itof_max_depth=int(getattr(wrist, "itof_max_depth", 3)),
            itof_spp=int(getattr(wrist, "itof_spp", 16)),
            rectify_stereo=session.rectify_stereo,
            stereo_parallel=session.stereo_parallel,
            polarization_sensor=str(getattr(session, "polarization_sensor", "ideal")),
            imu_model=str(getattr(session, "imu_model", "visionsim")),
            rgb_exposure_ms=round(float(getattr(session, "rgb_exposure_s", 0.0)) * 1000.0, 6),
            rgb_exposure_subframes=int(getattr(session, "rgb_exposure_subframes", 4)),
        ),
        camera=dict(
            max_e_per_unit=camera.max_e_per_unit,
            camera_pixels="film" if getattr(camera, "rgb_sensor_width_px", None) is None else "sensor",
            rgb_sensor_width_px=getattr(camera, "rgb_sensor_width_px", None),
            polarization_sensor_width_px=getattr(camera, "polarization_sensor_width_px", None),
        ),
    )


def mismatches(state: dict, sensors) -> list[str]:
    """Differences between ``effective`` output and the ``SensorConfig`` that built the session."""
    from sensor_sim.scenes.challenges import DIM_FACTOR, DIM_MAX_E_PER_UNIT
    from sensor_sim.scenes.reduced import CELLS

    errors = []
    w, s = state["wrist"], state["session"]
    if not state["scenes"]:
        errors.append("no loaded scene; render once before reading back")
    for name, scene in state["scenes"].items():
        from sensor_sim.sensors.mitsuba.variant import RGB_VARIANT, VARIANT

        if scene["variant"] != (VARIANT if name == "stokes" else RGB_VARIANT):
            errors.append(f"{name}.variant mismatch")
        if name == "rgb_cheap":
            from sensor_sim.sensors.mitsuba.wrist import CHEAP_MAX_DEPTH

            expected_depth = CHEAP_MAX_DEPTH
        else:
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
        arm = scene.get("arm_bsdfs", {})
        if sensors.arm_material == "pplastic" and arm.get("diffuse", 0):
            errors.append(f"{name}.arm_bsdfs has {arm['diffuse']} diffuse links under pplastic")
        if sensors.arm_material == "diffuse" and arm.get("pplastic", 0):
            errors.append(f"{name}.arm_bsdfs has {arm['pplastic']} plastic links under diffuse")
    for key, actual in (
        ("film_px", w["film_px"]),
        ("max_depth", w["max_depth"]),
        ("save_stokes", w["save_stokes"]),
        ("analyzer_gain", w["analyzer_gain"]),
        ("room_material", w["room_material"]),
        ("arm_material", w["arm_material"]),
        ("approximate_render", w["approximate_render"]),
        ("polarization_sensor", s["polarization_sensor"]),
        ("stereo_policy_res", w["stereo_policy_res"]),
        ("stereo_shared_film", w["stereo_shared_film"]),
        ("spp", s["spp"]),
        ("event_subframes", s["event_subframes"]),
        ("event_subframes_max", s["event_subframes_max"]),
        ("event_response", s["event_response"]),
        ("indirect_itof", s["indirect_itof"]),
        ("itof_subpixels", s["itof_subpixels"]),
        ("itof_subpixels", s["wrist_itof_subpixels"]),
        ("itof_model", s["itof_model"]),
        ("itof_model", s["wrist_itof_model"]),
        ("itof_max_depth", s["itof_max_depth"]),
        ("itof_spp", s["itof_spp"]),
        ("rectify_stereo", s["rectify_stereo"]),
        ("stereo_parallel", s["stereo_parallel"]),
        ("camera_pixels", state["camera"]["camera_pixels"]),
        ("imu_model", s["imu_model"]),
        ("rgb_exposure_ms", s["rgb_exposure_ms"]),
        ("rgb_exposure_subframes", s["rgb_exposure_subframes"]),
    ):
        if actual != getattr(sensors, key):
            errors.append(f"{key} {actual!r} != {getattr(sensors, key)!r}")
    wanted = tuple(f"{float(value):g}" for value in sensors.itof_frequencies_mhz)
    if s["itof_frequencies_mhz"] != wanted:
        errors.append(f"itof_frequencies_mhz {s['itof_frequencies_mhz']!r} != {wanted!r}")
    challenge = sensors.challenge
    expected = dict(
        raised_view=challenge.split("-")[-1] if challenge in CELLS else "",
        retarder=challenge.startswith("retarder-control-"),
        light_transition=challenge == "light-transition",
    )
    for key, value in expected.items():
        if w[key] != value:
            errors.append(f"challenge {challenge!r}: {key} {w[key]!r} != {value!r}")
    light = DIM_FACTOR if challenge == "dim" else 1.0
    if s["event_light_scale"] != light:
        errors.append(f"challenge {challenge!r}: event_light_scale {s['event_light_scale']!r} != {light!r}")
    exposure = DIM_MAX_E_PER_UNIT if challenge == "dim" else None
    if state["camera"]["max_e_per_unit"] != exposure:
        errors.append(f"camera.max_e_per_unit {state['camera']['max_e_per_unit']!r} != {exposure!r}")
    return errors
