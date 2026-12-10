"""Mitsuba wrist rendering: reuse graph, denoise guides, dynamic arm and T instances."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sensor_sim.paths import mitsuba_source_root, repo_path
from sensor_sim.policy.franka_placement import PANDA_URDF
from sensor_sim.policy.mitsuba_step import (
    _t_piece_matrices,
    arm_visuals,
    enable_denoise_guides,
    enable_reuse_graph,
    ensure_dynamic,
    fill_dark_albedo,
    load_bound_scene,
    source_mitsuba_build,
    split_stokes_and_guides,
)
from sensor_sim.policy.robot_meshes import material_rgb, visual_matrix
from sensor_sim.robots.kinematics import load_urdf, visual_world
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES, require_variant


def test_reuse_graph_is_only_set_for_the_source_build():

    scene = {"integrator": {"type": "stokes", "integrator": {"type": "path"}}}
    source = str(mitsuba_source_root() / "build/python/mitsuba/mitsuba_alias.so")
    assert source_mitsuba_build(source)
    assert enable_reuse_graph(scene, source)
    assert scene["integrator"]["reuse_graph"] is True

    # Pure wheel path with no editable direct_url.json beside it.
    wheel = {"integrator": {"type": "stokes"}}
    wheel_file = str(repo_path("outputs/.fake_wheel/mitsuba/mitsuba_alias.so"))
    assert not source_mitsuba_build(wheel_file)
    assert enable_reuse_graph(wheel, wheel_file) is False
    assert "reuse_graph" not in wheel["integrator"]


def test_denoise_guides_keep_the_stokes_order():
    scene = {"integrator": {"type": "stokes", "integrator": {"type": "path"}}}
    assert enable_denoise_guides(scene)
    wrapped = scene["integrator"]["integrator"]
    assert wrapped["type"] == "aov"
    assert wrapped["aovs"] == "albedo:albedo,sh_normal:sh_normal"
    assert wrapped["path"]["type"] == "path"
    assert enable_denoise_guides(scene) is False
    assert enable_denoise_guides({"integrator": {"type": "path"}}) is False

    names = list(CHANNEL_NAMES) + ["albedo.R", "albedo.G", "albedo.B", "sh_normal.X", "sh_normal.Y", "sh_normal.Z"]
    image = np.zeros((2, 2, len(names)), dtype=np.float32)
    image[:, :, 0] = 3.0
    image[:, :, 15:18] = 0.4
    image[:, :, 18] = 0.0
    image[:, :, 19] = 1.0
    image[:, :, 20] = 0.0
    stokes, albedo, normals = split_stokes_and_guides(image, names)
    assert stokes.shape == (2, 2, 15)
    assert stokes[0, 0, 0] == 3.0
    np.testing.assert_allclose(albedo[0, 0], [0.4, 0.4, 0.4])
    np.testing.assert_allclose(normals[0, 0], [0.0, 1.0, 0.0])
    bare, no_albedo, no_normals = split_stokes_and_guides(np.zeros((2, 2, 15), dtype=np.float32), list(CHANNEL_NAMES))
    assert bare.shape == (2, 2, 15)
    assert no_albedo is None and no_normals is None


def test_dark_albedo_pixels_become_white():

    albedo = np.zeros((2, 2, 3), dtype=np.float32)
    albedo[0, 0] = [0.2, 0.4, 0.6]
    filled, fraction = fill_dark_albedo(albedo)
    assert fraction == 0.75
    np.testing.assert_allclose(filled[0, 0], [0.2, 0.4, 0.6])
    np.testing.assert_allclose(filled[1, 1], [1.0, 1.0, 1.0])
    assert albedo[1, 1, 0] == 0.0


def test_material_colors_match_the_urdf():
    assert material_rgb("3d_printed") == (1.0, 0.82, 0.12)
    assert material_rgb("sts3215") == (0.1, 0.1, 0.1)


def test_panda_visual_instances_and_one_visual_matrix():
    if not Path(PANDA_URDF).is_file():
        pytest.skip(f"Panda URDF not found: {PANDA_URDF}")
    model = load_urdf(PANDA_URDF)
    scene = {"type": "scene"}
    ensure_dynamic(scene, list(model.links), model=model, urdf_path=PANDA_URDF)
    records = arm_visuals(scene)
    assert len(records) == len(model.visuals) > 0
    link = np.eye(4)
    link[:3, 3] = (1.0, 2.0, 3.0)
    element = records[0].element
    got = visual_matrix(link, element, hide=False)
    np.testing.assert_allclose(got, visual_world(link, element))
    hidden = visual_matrix(link, element, hide=True)
    assert hidden[2, 3] == -10.0
    assert "dyn_t_stem" in scene
    assert scene["grp_dyn_t_stem"]["mesh"]["bsdf"]["material"] == "Cu"


def test_instance_move_changes_the_image_and_the_copper_t_has_s1():
    mi = pytest.importorskip("mitsuba")
    require_variant()
    scene = {
        "type": "scene",
        "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 3}},
        "sensor": {
            "type": "perspective",
            "fov": 40,
            "to_world": mi.ScalarTransform4f.look_at(origin=[0, -2, 0.6], target=[0, 0, 0.2], up=[0, 0, 1]),
            "sampler": {"type": "independent"},
            "film": {"type": "hdrfilm", "width": 24, "height": 24, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        },
        "light": {"type": "constant", "radiance": {"type": "rgb", "value": 1.0}},
    }
    if not Path(PANDA_URDF).is_file():
        pytest.skip(f"Panda URDF not found: {PANDA_URDF}")
    ensure_dynamic(scene, [])
    assert scene["grp_dyn_t_stem"]["mesh"]["bsdf"]["material"] == "Cu"
    stem, _bar = _t_piece_matrices(np.eye(4))
    assert abs(stem[1, 2]) > 0.002
    pose = np.eye(4)
    pose[:3, :3] = np.diag([0.15, 0.04, 0.08])
    pose[:3, 3] = (0.0, 0.0, 0.2)
    scene["dyn_t_stem"]["to_world"] = mi.ScalarTransform4f(pose)
    scene["dyn_t_bar"]["to_world"] = mi.ScalarTransform4f.translate([0, 0, -20]) @ mi.ScalarTransform4f.scale(0.01)
    loaded = load_bound_scene(scene)
    params = mi.traverse(loaded)
    before = np.array(mi.render(loaded, spp=8, seed=1))
    assert before.shape[2] == 15
    assert float(np.max(np.abs(before[:, :, 6:9]))) > 0.0
    params["dyn_t_stem.to_world"] = mi.Transform4f(
        np.array([[0.15, 0, 0, 6], [0, 0.04, 0, 0], [0, 0, 0.08, 0.2], [0, 0, 0, 1]], dtype=np.float32)
    )
    params.update()
    after = np.array(mi.render(loaded, spp=8, seed=1))
    assert float(np.mean(np.abs(before - after))) > 0.0
