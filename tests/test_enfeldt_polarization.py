"""Invariants for the Enfeldt and Goswami polarizing-filter approximation."""

from __future__ import annotations

import math

import pytest
import torch

from sensor_sim.polarization.enfeldt import (
    ANALYZER_RADIANS,
    DEFAULT_IOR,
    apply_dominant_mirror,
    apply_dominant_mirror_stokes,
    camera_x,
    conductor_psi,
    dielectric_psi,
    dielectric_transmission_psi,
    fresnel_reflectance,
    filter_per_light,
    geometry_from_gbuffer,
    ior_from_r0,
    normal_to_world,
    polarizer_factor,
    polarization_strength,
    reconstruction_accepted,
    reconstruction_metrics,
    relative_angle,
    stokes_from_physical,
    surface_x,
    view_direction,
)

DT = torch.float64


def _ct(value: float) -> torch.Tensor:
    return torch.tensor(value, dtype=DT)


def test_no_glossy_leaves_analyzers_equal_and_unpolarized():
    diffuse = torch.tensor([[[0.2, 0.4, 0.1]]], dtype=DT)
    zeros = torch.zeros_like(diffuse)
    normal = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=DT)
    position = torch.tensor([[[0.0, 0.0, -2.0]]], dtype=DT)
    c2w = torch.eye(4, dtype=DT)
    result = apply_dominant_mirror(
        diffuse=diffuse,
        glossy_direct=zeros,
        glossy_indirect=zeros,
        normal_camera=normal,
        position_world=position,
        c2w=c2w,
    )
    assert torch.allclose(result["normalized"][0], result["normalized"][1])
    assert torch.allclose(result["normalized"][0], result["normalized"][2])
    assert torch.allclose(result["normalized"][0], result["normalized"][3])
    assert torch.allclose(result["s1"], torch.zeros_like(result["s1"]))
    assert torch.allclose(result["s2"], torch.zeros_like(result["s2"]))
    assert torch.allclose(result["dolp"], torch.zeros_like(result["dolp"]))


def test_normal_incidence_has_zero_polarization_and_stable_omega():
    psi = dielectric_psi(_ct(1.0), _ct(DEFAULT_IOR))
    assert float(psi) == pytest.approx(0.0, abs=1e-12)
    for analyzer in ANALYZER_RADIANS:
        omega = polarizer_factor(psi, torch.tensor(analyzer, dtype=DT))
        assert float(omega) == pytest.approx(1.0, abs=1e-12)
        assert torch.isfinite(omega)
    half = torch.tensor([0.0, 0.0, 1.0], dtype=DT)
    view = half.clone()
    surface, valid = surface_x(half, view)
    assert not bool(valid)
    angle = relative_angle(surface, torch.tensor([1.0, 0.0, 0.0], dtype=DT), view, 0.3, valid)
    assert float(angle) == pytest.approx(0.0)
    assert torch.isfinite(angle)


def test_grazing_dielectric_polarization_returns_to_zero():
    psi = dielectric_psi(_ct(0.0), _ct(DEFAULT_IOR))
    assert float(psi) == pytest.approx(0.0, abs=1e-12)
    assert 0.0 <= float(psi) <= 1.0


def test_dielectric_peaks_near_brewster_and_stays_in_range():
    brewster = math.atan(DEFAULT_IOR)
    samples = torch.linspace(0.0, 1.0, 21, dtype=DT)
    values = dielectric_psi(samples, torch.full_like(samples, DEFAULT_IOR))
    assert torch.all(values >= 0.0) and torch.all(values <= 1.0)
    at_brewster = dielectric_psi(_ct(math.cos(brewster)), _ct(DEFAULT_IOR))
    assert float(at_brewster) > 0.99
    assert float(values[0]) == pytest.approx(0.0, abs=1e-12)
    assert float(values[-1]) == pytest.approx(0.0, abs=1e-12)


def test_analyzer_rotation_of_ninety_degrees_flips_modulation_sign():
    psi = torch.tensor(0.4, dtype=DT)
    angle = torch.tensor(0.3, dtype=DT)
    first = polarizer_factor(psi, angle) - 1.0
    second = polarizer_factor(psi, angle + math.pi / 2.0) - 1.0
    assert float(first) == pytest.approx(-float(second), abs=1e-12)


def test_two_lights_are_filtered_before_they_are_summed():
    view = torch.tensor([[0.0, 0.0, 1.0]], dtype=DT)
    reference = torch.tensor([[1.0, 0.0, 0.0]], dtype=DT)
    light_a = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0, 1.0]], dtype=DT), dim=-1)
    light_b = torch.nn.functional.normalize(torch.tensor([[0.0, 1.0, 1.0]], dtype=DT), dim=-1)
    glossy = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=DT)
    diffuse = torch.zeros_like(glossy)
    separate = filter_per_light(
        diffuse=diffuse,
        emission=diffuse,
        glossy_lights=[(glossy, light_a), (glossy, light_b)],
        view=view,
        camera_reference=reference,
        ior=DEFAULT_IOR,
    )
    summed = filter_per_light(
        diffuse=diffuse,
        emission=diffuse,
        glossy_lights=[(glossy + glossy, light_a)],
        view=view,
        camera_reference=reference,
        ior=DEFAULT_IOR,
    )
    assert not torch.allclose(separate["normalized"][0], summed["normalized"][0], atol=1e-6)


def test_conductor_follows_equation_16_and_not_a_dielectric_with_the_same_r0():
    cosine = _ct(0.5)
    reflectance = _ct(0.5)
    sine_sq = 1.0 - 0.25
    beta = 0.1 / (1.095 - 0.5) ** 3 + 5.4 * 0.25 + 1.0
    gamma = 0.16 * 0.25 / (1.18 - 0.5) ** 2 + 0.35 * (1.18 - 0.5)
    expected = (0.5 * sine_sq) / (beta * 0.25 + gamma * sine_sq * sine_sq)
    assert float(conductor_psi(cosine, reflectance)) == pytest.approx(expected, rel=1e-12)
    metallic = polarization_strength(cosine, metalness=0.8, r0=reflectance, ior=1.5)
    dielectric = polarization_strength(cosine, metalness=0.2, r0=reflectance, ior=1.5)
    assert float(metallic) == pytest.approx(expected, rel=1e-12)
    assert float(dielectric) != pytest.approx(expected, rel=1e-3)
    assert float(dielectric) == pytest.approx(float(dielectric_psi(cosine, _ct(1.5))), rel=1e-12)
    # metalness at the boundary stays dielectric; the paper's condition is strict.
    boundary = polarization_strength(cosine, metalness=0.5, r0=reflectance, ior=1.5)
    assert float(boundary) == pytest.approx(float(dielectric), rel=1e-12)


def test_ior_from_r0_round_trips_normal_incidence_dielectric():
    index = ior_from_r0(_ct(0.04))
    fresnel_r0 = ((index - 1.0) / (index + 1.0)) ** 2
    assert float(fresnel_r0) == pytest.approx(0.04, abs=1e-6)


def test_beauty_stokes_and_analyzer_average_reconstruct():
    diffuse = torch.tensor([[[0.3, 0.2, 0.1]]], dtype=DT)
    emission = torch.tensor([[[0.05, 0.0, 0.0]]], dtype=DT)
    direct = torch.tensor([[[0.4, 0.1, 0.0]]], dtype=DT)
    indirect = torch.tensor([[[0.1, 0.2, 0.05]]], dtype=DT)
    normal = torch.tensor([[[0.2, 0.0, 0.8]]], dtype=DT)
    position = torch.tensor([[[0.4, -0.2, -3.0]]], dtype=DT)
    c2w = torch.eye(4, dtype=DT)
    result = apply_dominant_mirror(
        diffuse=diffuse,
        emission=emission,
        glossy_direct=direct,
        glossy_indirect=indirect,
        normal_camera=normal,
        position_world=position,
        c2w=c2w,
        ior=DEFAULT_IOR,
    )
    beauty = diffuse + emission + direct + indirect
    assert torch.allclose(result["beauty"], beauty)
    physical = result["physical"]
    assert torch.allclose(physical.mean(dim=0), 0.5 * beauty, atol=1e-10)
    s0, s1, s2 = stokes_from_physical(physical[0], physical[1], physical[2], physical[3])
    assert torch.allclose(s0, physical[0] + physical[2], atol=1e-10)
    assert torch.allclose(s0, physical[1] + physical[3], atol=1e-10)
    assert torch.allclose(s0, beauty, atol=1e-10)
    assert torch.allclose(result["s0"], s0)
    assert torch.isfinite(result["normalized"]).all()
    assert torch.isfinite(result["dolp"]).all()
    assert torch.isfinite(result["aolp"]).all()


def test_camera_x_is_perpendicular_and_matches_image_right_on_axis():
    rotation = torch.eye(3, dtype=DT)
    on_axis = torch.tensor([[0.0, 0.0, 1.0]], dtype=DT)
    reference = camera_x(rotation, on_axis)
    assert torch.allclose(reference, torch.tensor([[1.0, 0.0, 0.0]], dtype=DT), atol=1e-10)
    assert abs(float((reference * on_axis).sum())) < 1e-10
    off_axis = torch.nn.functional.normalize(torch.tensor([[0.3, -0.1, 1.0]], dtype=DT), dim=-1)
    off_reference = camera_x(rotation, off_axis)
    assert abs(float((off_reference * off_axis).sum())) < 1e-8
    assert not torch.allclose(off_reference, reference, atol=1e-3)
    yaw = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        dtype=DT,
    )
    rotated_view = yaw @ on_axis[0]
    rotated_reference = camera_x(yaw, rotated_view[None, :])
    assert torch.allclose(rotated_reference[0], yaw[:, 0], atol=1e-8)
    assert not torch.allclose(rotated_reference, reference, atol=1e-3)


def test_camera_facing_normal_points_toward_the_camera_after_conversion():
    c2w = torch.tensor(
        [
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 2.0],
            [-1.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=DT,
    )
    # A camera-facing world normal is the camera +Z axis. The EXR stores R @ that
    # vector, and the checked conversion is R.T.
    facing_world = c2w[:3, 2]
    normal_exr = (c2w[:3, :3] @ facing_world)[None, :]
    world = normal_to_world(normal_exr, c2w[:3, :3])
    camera_position = c2w[:3, 3]
    forward = -c2w[:3, 2]
    position = camera_position + 4.0 * forward
    view = view_direction(position[None, :], camera_position)
    assert float((world * view).sum()) > 0.0
    assert torch.allclose(world, facing_world[None, :], atol=1e-8)
    geometry = geometry_from_gbuffer(normal_exr[None, :, :], position[None, None, :], c2w)
    assert float(geometry["facing_dot"]) > 0.0


def test_invalid_pixels_stay_finite_and_keep_beauty():
    diffuse = torch.tensor([[[0.2, 0.1, 0.0]]], dtype=DT)
    glossy = torch.tensor([[[0.3, 0.0, 0.0]]], dtype=DT)
    result = apply_dominant_mirror(
        diffuse=diffuse,
        glossy_direct=glossy,
        glossy_indirect=torch.zeros_like(glossy),
        normal_camera=torch.zeros_like(diffuse),
        position_world=torch.full_like(diffuse, torch.inf),
        c2w=torch.eye(4, dtype=DT),
    )
    assert not bool(result["valid"])
    assert torch.allclose(result["normalized"][0], result["beauty"])
    assert torch.isfinite(result["normalized"]).all()
    assert torch.isfinite(result["s0"]).all()
    assert torch.isfinite(result["dolp"]).all()


def test_reconstruction_metrics_match_a_known_residual():
    combined = torch.tensor([[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]], dtype=DT)
    reconstruction = combined.clone()
    reconstruction[0, 0] = combined[0, 0] + torch.tensor([0.1, -0.1, 0.1], dtype=DT)
    valid = torch.tensor([[True, True]])
    metrics = reconstruction_metrics(reconstruction, combined, valid)
    assert metrics["valid_pixels"] == 2
    assert metrics["maximum_absolute_error"] == pytest.approx(0.1)
    assert metrics["mean_absolute_error"] == pytest.approx(0.05)
    assert metrics["relative_rmse"] > 0.0
    assert reconstruction_accepted(
        {
            "relative_rmse_luma": 0.01,
            "signed_mean_residual_luma": 0.001,
            "mean_combined_luma": 1.0,
        }
    )
    assert not reconstruction_accepted(
        {
            "relative_rmse_luma": 0.2,
            "signed_mean_residual_luma": 0.0,
            "mean_combined_luma": 1.0,
        }
    )


def _facing_scene(dtype: torch.dtype, height: int = 6, width: int = 5) -> dict[str, torch.Tensor]:
    """A tilted patch so the polarizer angle is nonzero on dielectric and conductor pixels."""
    c2w = torch.eye(4, dtype=dtype)
    normal = torch.tensor([0.2, 0.1, 0.9], dtype=dtype)
    normal = (normal / torch.linalg.vector_norm(normal)).view(1, 1, 3).expand(height, width, 3).contiguous()
    position = torch.zeros(height, width, 3, dtype=dtype)
    position[..., 0] = torch.linspace(-0.4, 0.4, width, dtype=dtype)
    position[..., 1] = torch.linspace(-0.3, 0.3, height, dtype=dtype).unsqueeze(1)
    position[..., 2] = -3.0
    generator = torch.Generator().manual_seed(11)
    diffuse = torch.rand(height, width, 3, generator=generator, dtype=dtype) + 0.05
    glossy_direct = torch.rand(height, width, 3, generator=generator, dtype=dtype) + 0.05
    glossy_indirect = torch.rand(height, width, 3, generator=generator, dtype=dtype) * 0.25
    metalness = torch.zeros(height, width, dtype=dtype)
    metalness[: height // 2] = 1.0
    reflectance = torch.zeros(height, width, dtype=dtype)
    reflectance[: height // 2] = 0.6825330733735788
    return {
        "diffuse": diffuse,
        "glossy_direct": glossy_direct,
        "glossy_indirect": glossy_indirect,
        "normal_camera": normal,
        "position_world": position,
        "c2w": c2w,
        "ior": 1.5,
        "metalness": metalness,
        "r0": reflectance,
    }


def test_transmission_psi_matches_fresnel_components():
    """psi_t = |Tp - Ts| / (Tp + Ts), with Ts = 1 - Rs and Tp = 1 - Rp."""
    cosine = torch.tensor([1.0, 0.8, 0.55, 0.2, 0.0], dtype=DT)
    index = torch.full_like(cosine, DEFAULT_IOR)
    rs, rp = fresnel_reflectance(cosine, index)
    expected = (rs - rp).abs() / (2.0 - rs - rp).clamp(min=1e-8)
    got = dielectric_transmission_psi(cosine, index)
    assert torch.allclose(got, expected, atol=1e-8)
    assert float(got[0]) == pytest.approx(0.0, abs=1e-8)
    assert float(got[-1]) == pytest.approx(0.0, abs=1e-8)
    reflection = (rs - rp).abs() / (rs + rp).clamp(min=1e-8)
    assert float(reflection[2]) > float(got[2])


def test_transmission_opposes_glossy_and_emission_stays_unpolarized():
    scene = _facing_scene(DT, height=2, width=2)
    zeros = torch.zeros_like(scene["diffuse"])
    dielectric = torch.zeros(2, 2, dtype=DT)
    shared = {
        "normal_camera": scene["normal_camera"],
        "position_world": scene["position_world"],
        "c2w": scene["c2w"],
        "ior": 1.5,
        "metalness": dielectric,
    }
    glossy = apply_dominant_mirror(
        diffuse=zeros,
        glossy_direct=scene["glossy_direct"],
        glossy_indirect=zeros,
        emission=zeros,
        **shared,
    )
    transmitted = apply_dominant_mirror(
        diffuse=zeros,
        glossy_direct=zeros,
        glossy_indirect=zeros,
        emission=zeros,
        transmission=scene["glossy_direct"],
        **shared,
    )
    emitted = apply_dominant_mirror(
        diffuse=zeros,
        glossy_direct=zeros,
        glossy_indirect=zeros,
        emission=scene["glossy_direct"],
        **shared,
    )
    assert float(glossy["dolp"].mean()) > 0.0
    assert float(transmitted["psi_transmission"].mean()) > 0.0
    assert torch.allclose(glossy["dolp"], transmitted["dolp"], atol=1e-8)
    assert float((glossy["s1"] * transmitted["s1"]).mean()) > 0.0
    assert torch.allclose(emitted["dolp"], torch.zeros_like(emitted["dolp"]))
    assert torch.allclose(emitted["s0"], scene["glossy_direct"])


def test_transmission_moved_into_emission_leaves_s1_and_lowers_dolp():
    """Unpolarized transmission stays in S0 and drops out of S1, so DoLP falls."""
    scene = _facing_scene(DT, height=2, width=2)
    zeros = torch.zeros_like(scene["diffuse"])
    dielectric = torch.zeros(2, 2, dtype=DT)
    shared = {
        "normal_camera": scene["normal_camera"],
        "position_world": scene["position_world"],
        "c2w": scene["c2w"],
        "ior": 1.5,
        "metalness": dielectric,
    }
    glossy_only = apply_dominant_mirror(
        diffuse=zeros,
        glossy_direct=scene["glossy_direct"],
        glossy_indirect=zeros,
        emission=zeros,
        **shared,
    )
    polarized = apply_dominant_mirror(
        diffuse=zeros,
        glossy_direct=scene["glossy_direct"],
        glossy_indirect=zeros,
        emission=zeros,
        transmission=scene["glossy_direct"],
        **shared,
    )
    unpolarized = apply_dominant_mirror(
        diffuse=zeros,
        glossy_direct=scene["glossy_direct"],
        glossy_indirect=zeros,
        emission=scene["glossy_direct"],
        transmission=zeros,
        **shared,
    )
    assert torch.allclose(unpolarized["s0"], polarized["s0"], atol=1e-6)
    assert torch.allclose(unpolarized["s1"], glossy_only["s1"], atol=1e-6)
    assert torch.allclose(unpolarized["s2"], glossy_only["s2"], atol=1e-6)
    assert float(polarized["dolp"].mean()) > float(unpolarized["dolp"].mean()) + 0.05


def test_stokes_only_matches_full_filter_relative_to_peak():
    """Maximum absolute difference stays under 1e-5 of each image's peak."""
    for dtype in (torch.float64, torch.float32):
        scene = _facing_scene(dtype)
        full = apply_dominant_mirror(**scene)
        slim = apply_dominant_mirror_stokes(**scene)
        assert set(slim) == {"s0", "s1", "s2", "dolp", "aolp"}
        for name in ("s0", "s1", "s2"):
            peak = float(full[name].abs().max())
            assert peak > 0.0
            difference = float((full[name] - slim[name]).abs().max())
            assert difference <= 1e-5 * peak
        assert float((full["dolp"] - slim["dolp"]).abs().max()) <= 1e-5
        assert float((full["aolp"] - slim["aolp"]).abs().max()) <= 1e-5
