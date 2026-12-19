"""Mitsuba wrist rendering: reuse graph, denoise guides, dynamic arm and T instances."""

from __future__ import annotations

import gc
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sensor_sim.paths import mitsuba_source_root, repo_path
from sensor_sim.robots.franka.meshes import material_rgb, visual_matrix
from sensor_sim.robots.franka.spec import PANDA_URDF
from sensor_sim.robots.kinematics import load_urdf, visual_world
from sensor_sim.sensors.emulated import stereo_offsets
from sensor_sim.sensors.mitsuba import backend
from sensor_sim.sensors.mitsuba.backend import (
    _t_piece_matrices,
    arm_visuals,
    enable_denoise_guides,
    enable_reuse_graph,
    ensure_dynamic,
    fill_dark_albedo,
    load_bound_scene,
    release_scene,
    rgb_integrator,
    source_mitsuba_build,
    split_stokes_and_guides,
)
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES, require_variant
from sensor_sim.sensors.mitsuba.wrist import MitsubaWrist, _is_right_eye, render_seed
from sensor_sim.sensors.stream import SensorSession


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


@pytest.mark.parametrize("guided", [False, True])
def test_denoiser_only_changes_beauty_rgb(monkeypatch, guided):
    from sensor_sim.sensors.mitsuba import variant

    calls = []

    def denoise(block, *guides):
        assert block.min() >= 0
        calls.append(len(guides))
        return block + 1

    fake = SimpleNamespace(
        OptixDenoiser=lambda *args, **kwargs: denoise,
        ScalarVector2u=lambda w, h: (w, h),
        TensorXf=np.asarray,
    )
    monkeypatch.setitem(sys.modules, "mitsuba", fake)
    monkeypatch.setattr(variant, "require_variant", lambda: None)
    film = np.arange(90, dtype=np.float32).reshape(2, 3, 15) - 10
    original = film.copy()
    guides = dict(albedo=film[..., :3], normals=film[..., :3], to_sensor=object()) if guided else {}
    result = backend.denoise_stokes_image(film, **guides)

    assert calls == [3 if guided else 0]
    np.testing.assert_array_equal(film, original)
    np.testing.assert_array_equal(result[..., :3], original[..., :3] + 1)
    np.testing.assert_array_equal(result[..., 3:], original[..., 3:])


@pytest.mark.gpu
def test_optix_preserves_signed_stokes_channels():
    film = np.random.default_rng(0).standard_normal((128, 128, 15), dtype=np.float32)
    film[..., :6] = np.abs(film[..., :6])
    expected = film[..., 3:].copy()
    result = backend.denoise_stokes_image(film)
    np.testing.assert_array_equal(result[..., 3:], expected)
    assert np.any(result[..., :3] != film[..., :3])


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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
def test_loaded_scenes_keep_thread_reordering_off():
    import mitsuba as mi

    require_variant()
    scene = {"type": "scene", "shape": {"type": "sphere"}}
    loaded = backend.load_bound_scene(scene)
    try:
        assert mi.traverse(loaded)["allow_thread_reordering"] is False
        assert "allow_thread_reordering" not in scene
    finally:
        backend.release_scene(scene)


@pytest.mark.gpu
def test_release_scene_frees_the_loaded_scene():
    # A scene kept after its session stays in the Dr.Jit registry and is traced by every later record.
    pytest.importorskip("mitsuba")
    require_variant()
    scene = {"type": "scene", "integrator": {"type": "path"}, "light": {"type": "constant"}}
    load_bound_scene(scene)
    # mitsuba.Scene takes no weak reference; the traversed parameters hold the scene and do.
    params = weakref.ref(backend._BOUND[id(scene)][1])
    assert params() is not None
    release_scene(scene)
    gc.collect()
    assert id(scene) not in backend._BOUND
    assert params() is None
    release_scene(scene)


def test_closing_a_session_releases_every_wrist_scene():
    wrist = object.__new__(MitsubaWrist)
    names = ("scene", "rgb_scene", "rgb_scene_right", "rgb_scene_approximate")
    for name in names:
        scene = {}
        setattr(wrist, name, scene)
        backend._BOUND[id(scene)] = (None, None)
        backend._TEE_MESH.add(id(scene))
    wrist._last_rgb_snapshot = {}
    wrist._closed = False
    session = SensorSession(wrist)
    session.close()
    session.close()
    for name in names:
        assert id(getattr(wrist, name)) not in backend._BOUND
        assert id(getattr(wrist, name)) not in backend._TEE_MESH
    with pytest.raises(RuntimeError, match="wrist_closed"):
        session.render({}, camera="rgb")


def test_stereo_eyes_and_snapshots_get_their_own_seed():
    seeds = {render_seed(0, step, right_eye=eye) for step in range(4) for eye in (False, True)}
    seeds |= {render_seed(7, step, right_eye=eye) for step in range(4) for eye in (False, True)}
    assert len(seeds) == 16
    assert render_seed(7, 3, right_eye=True) == render_seed(7, 3, right_eye=True)
    packet = {"hand_pose": np.diag([-1.0, 1.0, -1.0, 1.0])}
    left, right = stereo_offsets(packet["hand_pose"])
    assert not _is_right_eye(packet, None)
    assert not _is_right_eye(packet, left)
    assert _is_right_eye(packet, right)


def _noisy_scene(mi, reuse_graph: bool) -> dict:
    """A sphere over a floor under a small light: 4 spp leaves visible Monte Carlo noise."""
    return {
        "type": "scene",
        "integrator": rgb_integrator(reuse_graph),
        "sensor": {
            "type": "perspective",
            "fov": 40,
            "to_world": mi.ScalarTransform4f.look_at(origin=[0, -4, 2], target=[0, 0, 0.5], up=[0, 0, 1]),
            "sampler": {"type": "independent"},
            "film": {"type": "hdrfilm", "width": 32, "height": 32, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        },
        "light": {"type": "constant", "radiance": {"type": "rgb", "value": 1.0}},
        "floor": {"type": "rectangle", "to_world": mi.ScalarTransform4f.scale(4.0)},
        "ball": {"type": "sphere", "center": [0, 0, 0.5], "radius": 0.5},
    }


@pytest.mark.gpu
def test_a_replay_uses_the_requested_seed():
    # The seed was once fixed inside the recorded graph, so every replay repeated the recorded noise.
    mi = pytest.importorskip("mitsuba")
    require_variant()
    if not source_mitsuba_build(mi.__file__):
        pytest.skip("graph reuse needs the patched Mitsuba build")
    reused = mi.load_dict(_noisy_scene(mi, True))
    traced = mi.load_dict(_noisy_scene(mi, False))

    def render(scene, seed):
        return np.array(mi.render(scene, spp=4, seed=seed), dtype=np.float64)[:, :, :3]

    def difference(a, b):
        return float(np.mean(np.abs(a - b)) / np.mean(np.abs(b)))

    recorded, other, repeated = (render(reused, seed) for seed in (11, 22, 11))
    noise = difference(render(traced, 22), render(traced, 11))
    assert noise > 1e-3
    assert difference(repeated, recorded) < 1e-4
    assert difference(other, recorded) > 0.5 * noise
    assert difference(other, render(traced, 22)) < 1e-4


def _plane_scene(mi, film: int, shift_m: float = 0.0) -> dict:
    """A textured plane 0.2 m in front of the wrist camera's lens, under a ceiling.

    The ceiling blocks most of the sky, so light paths often miss it and the film is as noisy as indoors.
    """
    texture = np.random.default_rng(0).uniform(0.1, 0.9, (16, 16, 3)).astype(np.float32)
    integrator = rgb_integrator(source_mitsuba_build(mi.__file__), normals=True)
    return {
        "type": "scene",
        "integrator": integrator,
        "sensor": {
            "type": "perspective",
            "fov": 77.3,
            "fov_axis": "x",
            "to_world": mi.ScalarTransform4f().look_at(origin=[shift_m, 0, 0.2], target=[shift_m, 0, 0], up=[0, 1, 0]),
            "sampler": {"type": "independent"},
            "film": {
                "type": "hdrfilm",
                "width": film,
                "height": film,
                "pixel_format": "rgb",
                "rfilter": {"type": "box"},
            },
        },
        "sky": {"type": "constant", "radiance": {"type": "rgb", "value": 3.0}},
        "ceiling": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 0, 0.5]).rotate([0, 1, 0], 180).scale(4),
        },
        "block": {"type": "cube", "to_world": mi.ScalarTransform4f().translate([0, 0.05, 0]).scale(0.02)},
        "plane": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().scale(0.5),
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "bitmap", "bitmap": mi.Bitmap(texture), "filter_type": "nearest"},
            },
        },
    }


@pytest.mark.gpu
def test_distance_is_measured_from_the_lens():
    # The depth AOV starts at the near clip plane: it read 10 mm short at the centre and 15 mm at the corner.
    mi = pytest.importorskip("mitsuba")
    require_variant()
    scene = _plane_scene(mi, 33)
    scene.pop("block")
    try:
        # Each pixel is 10 mm wide here, so few samples leave the mean distance noisy.
        distance = backend.render_rgb_products(scene, 4096, 0)["distance_m"]
    finally:
        release_scene(scene)
    half = np.tan(np.radians(77.3 / 2)) * ((np.arange(33) + 0.5) / 33 * 2 - 1)
    expected = 0.2 * np.sqrt(1 + half[None, :] ** 2 + half[:, None] ** 2)
    assert distance[16, 16] == pytest.approx(0.2, abs=5e-4)
    assert np.abs(distance - expected).max() < 5e-4


@pytest.mark.gpu
def test_denoised_event_frames_fire_fewer_false_events():
    mi = pytest.importorskip("mitsuba")
    require_variant()
    from sensor_sim.sensors.methods import event_log_level, ideal_event_counts

    def events(spp, denoise):
        frames = []
        for shift in (0.0, 0.004):
            scene = _plane_scene(mi, 128, shift)
            try:
                product = backend.render_rgb_products(scene, spp, 0, denoise_intensity=denoise)
            finally:
                release_scene(scene)
            frames.append(product["intensity"])
        positive, negative, _reference = ideal_event_counts(event_log_level(frames[0]), frames[1])
        return np.stack([positive, negative])

    reference = events(4096, False)
    # At 4 spp the noise here is close to the 20 % contrast, as it is in the dark parts of a room at 32 spp.
    raw, denoised = (np.abs(events(4, denoise) - reference).mean() for denoise in (False, True))
    assert raw > 0.0
    assert denoised < 0.5 * raw


def test_event_renders_keep_one_seed_and_other_cameras_change_it():
    wrist = object.__new__(MitsubaWrist)
    wrist.scene, wrist.rgb_scene, wrist.rgb_scene_right, wrist.rgb_scene_approximate = {}, {}, {}, {}
    wrist.spp, wrist.seed, wrist._closed = 32, 7, False
    wrist.stereo_policy_res = wrist.stereo_shared_film = False
    wrist.film_px = None
    wrist._force_eye, wrist._last_rgb_snapshot = threading.local(), {}
    wrist.apply = lambda *_args: None
    wrist.render_rgb = lambda _scene, _spp, seed, denoise_intensity: (seed, denoise_intensity)

    def seeds(camera):
        pose = {"wrist_camera": {}, "link_matrices": {}, "t_matrix": None}
        packets = [{"mitsuba_snapshot": pose, "physics_step": step, "snapshot_id": str(step)} for step in (0, 25, 50)]
        return {wrist(packet, camera=camera) for packet in packets}

    # One seed for every event frame, and only event frames are denoised.
    assert len(seeds("intensity")) == 1 and all(denoised for _seed, denoised in seeds("intensity"))
    assert len(seeds("depth")) == 3 and not any(denoised for _seed, denoised in seeds("depth"))
