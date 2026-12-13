"""The T mesh faces outward and kitchen1's glossy surfaces polarize."""

from __future__ import annotations

import numpy as np
import pytest

from sensor_sim.paths import data_root
from sensor_sim.scenes.layout import load_setup_tee, outward_faces, signed_volume, write_centered_obj
from sensor_sim.scenes.preview_geometry import t_triangles
from sensor_sim.sensors.mitsuba.backend import apply_material_overrides, override_bsdf, scene_materials


def test_preview_t_triangles_wind_outward():
    triangles = t_triangles(np.zeros(3), 0.0).reshape(-1, 3, 3)
    volume = sum(float(np.dot(a, np.cross(b, c))) for a, b, c in triangles) / 6.0
    assert volume == pytest.approx((0.015 * 0.04 + 0.05 * 0.012) * 0.012)


def test_the_mitsuba_t_mesh_is_wound_outward(tmp_path):
    tee = load_setup_tee(data_root(), "kitchen1")
    # The tracked mesh winds inward; Mitsuba's one-sided BSDFs then render it black.
    assert signed_volume(tee["vertices"], tee["faces"]) < 0.0
    path = write_centered_obj(tee, tmp_path / "tee.obj")
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append([float(value) for value in line.split()[1:]])
        elif line.startswith("f "):
            faces.append([int(value) - 1 for value in line.split()[1:]])
    assert signed_volume(np.asarray(vertices), faces) == pytest.approx(14.4e-6, rel=1e-3)


def test_outward_faces_leaves_an_outward_mesh_alone():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    assert signed_volume(vertices, faces) > 0
    assert outward_faces(vertices, faces) == faces
    assert signed_volume(vertices, outward_faces(vertices, [face[::-1] for face in faces])) > 0


def test_kitchen1_keeps_the_room_matte_and_blends_copper_into_the_t():
    from sensor_sim.scenes.bundle import bundle_dir

    materials = scene_materials(bundle_dir(data_root(), "kitchen1"))
    assert materials["tee"]["type"] == "blendbsdf"
    assert materials["tee"]["bsdf_1"] == {"type": "conductor", "material": "Cu"}
    assert materials["shapes"] == {}
    # The bundle's vertex normals are wrong: they blacken the ceiling that the copper T mirrors.
    assert materials["room_face_normals"] is True


def test_overrides_keep_the_reflectance_and_flat_shade_the_room():
    reflectance = {"type": "rgb", "value": [0.6, 0.6, 0.6]}
    scene = {
        "group_mesh_1_room": {
            "type": "shapegroup",
            "mesh": {"type": "ply", "bsdf": {"type": "diffuse", "reflectance": reflectance}},
        },
        "mesh_1": {"type": "instance", "shapegroup": {"type": "ref", "id": "group_mesh_1_room"}},
        "group_mesh_2_room": {
            "type": "shapegroup",
            "mesh": {"type": "ply", "bsdf": {"type": "diffuse", "reflectance": reflectance}},
        },
        "mesh_2": {"type": "instance", "shapegroup": {"type": "ref", "id": "group_mesh_2_room"}},
    }
    changed = apply_material_overrides(
        scene, {"mesh_1": {"bsdf": "pplastic", "roughness": 0.3}}, room_face_normals=True
    )
    assert changed == ["mesh_1"]
    bsdf = scene["group_mesh_1_room"]["mesh"]["bsdf"]
    assert bsdf["type"] == "pplastic" and bsdf["diffuse_reflectance"] == reflectance
    assert bsdf["alpha"] == pytest.approx(0.09)
    assert scene["group_mesh_2_room"]["mesh"]["bsdf"]["type"] == "diffuse"
    assert all(scene[f"group_mesh_{index}_room"]["mesh"]["face_normals"] for index in (1, 2))
    wrapped = override_bsdf(
        {"type": "normalmap", "bsdf": {"type": "diffuse", "reflectance": reflectance}}, {"bsdf": "pplastic"}
    )
    assert wrapped["type"] == "normalmap" and wrapped["bsdf"]["type"] == "pplastic"


@pytest.mark.gpu
def test_kitchen1_polarization_is_finite_and_the_t_polarizes():
    import mitsuba as mi

    from sensor_sim.sensors.measurements import CHANNEL_NAMES
    from sensor_sim.sensors.mitsuba.wrist import MitsubaWrist
    from sensor_sim.sensors.polarization import stokes_from_film

    wrist = MitsubaWrist("kitchen1", 16, film_px=128, seed=0)
    try:
        scene = dict(wrist.scene)
        tee = wrist.scene["dyn_t_stem"]
        # Look down at the T, posed 3 m above the origin, clear of the room meshes, from 25 cm at 45 degrees.
        scene["dyn_t_stem"] = {**tee, "to_world": mi.ScalarTransform4f().translate([0.0, 0.0, 3.0])}
        scene["sensor"] = {
            **scene["sensor"],
            "to_world": mi.ScalarTransform4f().look_at(origin=[0.0, -0.18, 3.18], target=[0.0, 0.0, 3.0], up=[0, 0, 1]),
            "film": {"type": "hdrfilm", "width": 64, "height": 64, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        }
        image = np.array(mi.render(mi.load_dict(scene), spp=16))[..., : len(CHANNEL_NAMES)]
    finally:
        wrist.close()
    assert np.isfinite(image).all()
    stokes = stokes_from_film(image, CHANNEL_NAMES)
    centre = slice(24, 40)
    s0 = stokes["s0"][centre, centre]
    dolp = np.hypot(stokes["s1"], stokes["s2"])[centre, centre] / np.maximum(s0, 1e-9)
    assert float(np.median(s0)) > 1e-4  # the T is lit, not black
    assert float(dolp.max()) > 0.05  # the copper T covers a few centre pixels; diffuse room is 0


@pytest.mark.gpu
def test_kitchen1_room_lights_the_top_of_the_t():
    """Seen from 45 degrees, the T's copper mirrors the ceiling, so a black ceiling leaves its top unpolarized."""
    import mitsuba as mi

    from sensor_sim.scenes.placement import load_placement
    from sensor_sim.sensors.measurements import CHANNEL_NAMES
    from sensor_sim.sensors.mitsuba.wrist import MitsubaWrist
    from sensor_sim.sensors.polarization import stokes_from_film

    centre = np.asarray(load_placement("kitchen1")["t_position_m"], dtype=float)
    wrist = MitsubaWrist("kitchen1", 64, film_px=128, seed=0)
    try:
        scene = dict(wrist.scene)
        scene["dyn_t_stem"] = {**scene["dyn_t_stem"], "to_world": mi.ScalarTransform4f().translate(centre.tolist())}
        scene["sensor"] = {
            "type": "perspective",
            "fov": 4.0,
            "to_world": mi.ScalarTransform4f().look_at(
                origin=(centre + [0.0, -0.15, 0.15]).tolist(),
                target=(centre + [0.0, 0.0, 0.006]).tolist(),
                up=[0, 0, 1],
            ),
            "film": {"type": "hdrfilm", "width": 32, "height": 32, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        }
        image = np.array(mi.render(mi.load_dict(scene), spp=64))[..., : len(CHANNEL_NAMES)]
    finally:
        wrist.close()
    assert np.isfinite(image).all()
    stokes = stokes_from_film(image, CHANNEL_NAMES)
    mean = {name: float(value.mean()) for name, value in stokes.items()}
    assert np.hypot(mean["s1"], mean["s2"]) / mean["s0"] > 0.01  # 0.021 measured; exactly 0 with the bundle normals
