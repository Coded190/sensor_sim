"""Arm predicates and the second-image connection, without a Mitsuba render."""

from __future__ import annotations

import numpy as np
import torch

from sensor_sim.policy.arm import _wrap, carried_tilt
from sensor_sim.policy.mitsuba_step import (
    enable_denoise_guides,
    enable_reuse_graph,
    source_mitsuba_build,
    split_stokes_and_guides,
)
from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES
from sensor_sim.policy.nets import denoise_epsilon
from sensor_sim.policy.observe import pose_matrix
from sensor_sim.policy.tasks import scripted_episode, success
from sensor_sim.policy.train import assert_second_image_is_connected


def test_reuse_graph_is_only_set_for_the_source_build():
    from sensor_sim.paths import mitsuba_source_root, repo_path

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
    from sensor_sim.policy.mitsuba_step import fill_dark_albedo

    albedo = np.zeros((2, 2, 3), dtype=np.float32)
    albedo[0, 0] = [0.2, 0.4, 0.6]
    filled, fraction = fill_dark_albedo(albedo)
    assert fraction == 0.75
    np.testing.assert_allclose(filled[0, 0], [0.2, 0.4, 0.6])
    np.testing.assert_allclose(filled[1, 1], [1.0, 1.0, 1.0])
    assert albedo[1, 1, 0] == 0.0


def test_pose_matrix_moves_the_catalog_point():
    matrix = pose_matrix((0.1, -0.02), 0.0, (-0.03, 0.04), 0.0, 0.0, 0.05)
    moved = matrix @ np.array([0.1, -0.02, 0.05, 1.0])
    assert np.allclose(moved[:3], [-0.03, 0.04, 0.05], atol=1e-6)


def test_expert_succeeds_on_the_three_tasks():
    for task, family, xy in (
        ("lift", "cone", (0.0, 0.02)),
        ("tip", "capsule", (0.02, 0.0)),
        ("slot", "ellipsoid", (-0.02, 0.03)),
    ):
        episode = scripted_episode(task, family, xy, 0.4, 0.04)
        assert episode["success"], task
        assert episode["actions"].shape == (40, 5)


def test_lift_requires_a_held_rise():
    rest = {"position": np.array([0.0, 0.0, 0.04]), "yaw": 0.0, "tilt": 0.0, "attached": True}
    low = [rest] * 6
    assert success("lift", "cone", 0.04, low) is False
    raised = dict(rest)
    raised["position"] = np.array([0.0, 0.0, 0.07])
    assert success("lift", "cone", 0.04, [rest, raised, raised, raised, raised, raised]) is True


def test_tilt_clears_only_after_two_centimeters_of_rise():
    assert carried_tilt(1.2, 0.0) == 1.2
    assert abs(carried_tilt(1.2, 0.01) - 0.6) < 1e-9
    assert carried_tilt(1.2, 0.02) == 0.0


def test_yaw_command_uses_the_short_arc():
    current = -np.pi + 0.1
    target = np.pi - 0.1
    assert abs(target - current) > 6.0
    assert abs(_wrap(target - current)) < 0.3


def test_denoiser_recovers_a_clean_action_from_the_true_epsilon():
    clean = torch.tensor([0.2, -0.1, 0.05, 0.4, 0.0])
    epsilon = torch.tensor([0.3, -0.2, 0.1, 0.0, -0.4])
    start = clean + epsilon

    def predict(sample, scale):
        return (sample - clean) / scale

    recovered = denoise_epsilon(start, predict)
    assert torch.allclose(recovered, clean, atol=1e-5)


def test_second_image_changes_the_action_only_after_an_update():
    torch.manual_seed(0)
    assert_second_image_is_connected("cpu")
