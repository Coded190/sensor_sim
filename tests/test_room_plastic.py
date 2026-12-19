"""Sensor method audit B1: matte room surfaces become GGX polarizing plastic, and both stacks then model one physics."""

import numpy as np
import pytest

from sensor_sim.sensors.mitsuba.backend import (
    _VISUALS,
    ROOM_PLASTIC_DISTRIBUTION,
    ROOM_PLASTIC_IOR,
    ROOM_PLASTIC_ROUGHNESS,
    MitsubaStepError,
    apply_arm_material,
    apply_room_material,
    arm_bsdf_counts,
    room_bsdf_counts,
)

GRAY = {"type": "rgb", "value": [0.4, 0.4, 0.4]}


def _room() -> dict:
    return {
        "type": "scene",
        "group_a": {"type": "shapegroup", "mesh": {"type": "ply", "bsdf": {"type": "diffuse", "reflectance": GRAY}}},
        "group_b": {
            "type": "shapegroup",
            "mesh": {
                "type": "ply",
                "bsdf": {"type": "twosided", "bsdf": {"type": "normalmap", "bsdf": {"type": "diffuse"}}},
            },
        },
        "group_glass": {"type": "shapegroup", "mesh": {"type": "ply", "bsdf": {"type": "dielectric"}}},
        "group_metal": {"type": "shapegroup", "mesh": {"type": "ply", "bsdf": {"type": "roughconductor"}}},
    }


def test_room_plastic_replaces_only_matte_surfaces_and_keeps_their_albedo():
    scene = _room()
    assert apply_room_material(scene, "pplastic") == 2
    plastic = scene["group_a"]["mesh"]["bsdf"]
    assert plastic == {
        "type": "pplastic",
        "diffuse_reflectance": GRAY,
        "alpha": ROOM_PLASTIC_ROUGHNESS**2,
        "int_ior": ROOM_PLASTIC_IOR,
        "distribution": ROOM_PLASTIC_DISTRIBUTION,
    }
    wrapped = scene["group_b"]["mesh"]["bsdf"]
    assert wrapped["type"] == "twosided" and wrapped["bsdf"]["bsdf"]["type"] == "pplastic"
    assert room_bsdf_counts(scene) == {"pplastic": 2, "dielectric": 1, "roughconductor": 1}
    # The arm's painted links, added after the room, stay diffuse and are not room surfaces.
    scene["grp_link0"] = {"type": "shapegroup", "mesh": {"type": "obj", "bsdf": {"type": "diffuse"}}}
    assert room_bsdf_counts(scene) == {"pplastic": 2, "dielectric": 1, "roughconductor": 1}
    legacy = _room()
    assert apply_room_material(legacy, "diffuse") == 0 and room_bsdf_counts(legacy)["diffuse"] == 2
    with pytest.raises(MitsubaStepError, match="unknown_room_material"):
        apply_room_material(_room(), "lambert")


def test_arm_plastic_converts_the_painted_links_only():
    from types import SimpleNamespace

    scene = _room()
    apply_room_material(scene, "diffuse")
    white = {"type": "rgb", "value": [0.9, 0.9, 0.9]}
    for group in ("grp_link0", "grp_link1"):
        scene[group] = {
            "type": "shapegroup",
            "mesh": {"type": "obj", "bsdf": {"type": "diffuse", "reflectance": white}},
        }
    _VISUALS[id(scene)] = [SimpleNamespace(group="grp_link0"), SimpleNamespace(group="grp_link1")]
    try:
        assert arm_bsdf_counts(scene) == {"diffuse": 2}
        assert apply_arm_material(scene, "pplastic") == 2
        link = scene["grp_link0"]["mesh"]["bsdf"]
        assert link["type"] == "pplastic" and link["diffuse_reflectance"] == white
        assert arm_bsdf_counts(scene) == {"pplastic": 2}
        # The room keeps its own setting.
        assert room_bsdf_counts(scene)["diffuse"] == 2
        with pytest.raises(MitsubaStepError, match="unknown_arm_material"):
            apply_arm_material(scene, "metal")
    finally:
        _VISUALS.pop(id(scene), None)


def _fresnel_reflection_dolp(theta: float, n: float = 1.5) -> float:
    c, s = np.cos(theta), np.sin(theta)
    t = np.sqrt(1.0 - (s / n) ** 2)
    rs, rp = ((c - n * t) / (c + n * t)) ** 2, ((n * c - t) / (n * c + t)) ** 2
    return float((rs - rp) / (rs + rp))


def _plane(theta_deg: float, diffuse: float, light: str) -> tuple[dict, dict]:
    """GGX pplastic plane (normal +z) seen at ``theta_deg`` from its normal, under one directional light.

    ``normal`` lights it from straight above, so the narrow specular lobe misses the camera and only diffuse
    light arrives. ``mirror`` puts the light at the mirror direction of the view, with no diffuse layer.
    """
    import mitsuba as mi

    t = np.radians(theta_deg)
    origin = [2.0 * np.sin(t), 0.0, 2.0 * np.cos(t)]
    direction = [0.0, 0.0, -1.0] if light == "normal" else [np.sin(t), 0.0, -np.cos(t)]
    wrist = {"origin_m": origin, "target_m": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0], "fov_deg": 2.0}
    scene = {
        "type": "scene",
        "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 2}},
        "sensor": {
            "type": "perspective",
            "fov": wrist["fov_deg"],
            "fov_axis": "x",
            "to_world": mi.ScalarTransform4f.look_at(origin=origin, target=wrist["target_m"], up=wrist["up"]),
            "sampler": {"type": "independent", "sample_count": 256},
            "film": {"type": "hdrfilm", "width": 8, "height": 8, "rfilter": {"type": "box"}},
        },
        "plane": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f.scale([5.0, 5.0, 1.0]),
            "bsdf": {
                "type": "pplastic",
                "distribution": ROOM_PLASTIC_DISTRIBUTION,
                "alpha": 0.01,  # narrower than the room's 0.16, so the two lobes separate cleanly
                "int_ior": ROOM_PLASTIC_IOR,
                "diffuse_reflectance": {"type": "rgb", "value": [diffuse] * 3},
            },
        },
        "sun": {"type": "directional", "direction": direction, "irradiance": {"type": "rgb", "value": 1.0}},
    }
    return scene, wrist


@pytest.mark.gpu
@pytest.mark.parametrize("theta_deg", [20.0, 40.0, 60.0, 70.0])
def test_room_plastic_polarizes_as_both_stacks_assume(theta_deg):
    """Diffuse DoLP follows Atkinson & Hancock (the approximate formula), specular DoLP follows Fresnel
    reflection, and their angles differ by 90 degrees. Measured 2026-12-18: every DoLP within 0.0004."""
    mi = pytest.importorskip("mitsuba")
    from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES, VARIANT, require_variant
    from sensor_sim.sensors.polarization import diffuse_dolp, fresnel_diffuse_stokes, stokes_from_film

    require_variant(VARIANT)

    def measured(scene: dict) -> tuple[float, float]:
        stokes = stokes_from_film(np.asarray(mi.render(mi.load_dict(scene))), CHANNEL_NAMES)
        s0, s1, s2 = (float(np.mean(stokes[k][2:6, 2:6])) for k in ("s0", "s1", "s2"))
        return float(np.hypot(s1, s2) / s0), float(np.degrees(0.5 * np.arctan2(s2, s1)))

    theta = np.radians(theta_deg)
    diffuse_scene, wrist = _plane(theta_deg, 0.5, "normal")
    diffuse_dolp_measured, diffuse_angle = measured(diffuse_scene)
    specular_dolp, specular_angle = measured(_plane(theta_deg, 0.0, "mirror")[0])
    assert diffuse_dolp_measured == pytest.approx(float(diffuse_dolp(np.cos(theta))), abs=0.002)
    assert specular_dolp == pytest.approx(_fresnel_reflection_dolp(theta), abs=0.005)
    assert abs((diffuse_angle - specular_angle + 90.0) % 180.0 - 90.0) == pytest.approx(90.0, abs=1.0)

    # The approximate stack on the same view: same DoLP and the same angle as the physical diffuse light.
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (8, 8, 3))
    approximate = fresnel_diffuse_stokes(np.full((8, 8, 3), 0.3), normals, wrist)
    s0, s1, s2 = (float(np.mean(approximate[k][2:6, 2:6])) for k in ("s0", "s1", "s2"))
    approximate_angle = float(np.degrees(0.5 * np.arctan2(s2, s1)))
    assert np.hypot(s1, s2) / s0 == pytest.approx(diffuse_dolp_measured, abs=0.002)
    assert abs((approximate_angle - diffuse_angle + 90.0) % 180.0 - 90.0) < 1.0
