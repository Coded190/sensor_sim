"""Physical iToF phasor model (sensor method audit C1): taps, dual-frequency unwrapping, and the GPU tracer."""

import numpy as np
import pytest

from sensor_sim.sensors.itof_phasor import (
    SPEED_OF_LIGHT,
    base_frequency,
    base_taps,
    phasor_from_taps,
    taps_from_phasor,
    unambiguous_range,
    unwrap_two,
)
from sensor_sim.sensors.policy_inputs import itof_iq


def _wrapped(distance: np.ndarray, frequency: float) -> np.ndarray:
    return np.mod(2.0 * frequency * distance / SPEED_OF_LIGHT, 1.0)


def test_single_return_taps_equal_visionsim():
    """One return at one frequency: the phasor taps are VisionSIM's taps (fit residual below 1e-4 of the tap)."""
    from sensor_sim.sensors.emulated import _visionsim, itof_taps

    _visionsim()
    from visionsim.emulate.itof.simulation import simulate_measurements

    distance = np.linspace(0.02, 7.3, 300)
    albedo = np.full_like(distance, 0.6)
    beta = albedo / distance**2
    angle = 2.0 * np.pi * 20e6 * 2.0 * distance / SPEED_OF_LIGHT
    ours = taps_from_phasor(beta, beta * np.cos(angle), beta * np.sin(angle), albedo)
    reference = itof_taps(distance, albedo, simulate_measurements)
    assert np.abs(ours - reference).max() < 1e-4 * np.abs(reference).max()
    phase, amplitude = phasor_from_taps(ours)
    assert np.allclose(phase * unambiguous_range(20e6), distance, atol=1e-9)
    assert np.allclose(amplitude, 0.25 * beta)


def test_dual_frequency_unwraps_over_the_common_divisor():
    assert base_frequency((100e6, 120e6)) == 20e6
    distance = np.linspace(0.01, 7.45, 2000)
    found, residual, ok = unwrap_two(_wrapped(distance, 100e6), _wrapped(distance, 120e6), 100e6, 120e6)
    assert ok.all() and np.abs(found - distance).max() < 1e-9 and residual.max() < 1e-9


def test_dual_frequency_unwrapping_survives_millimetre_noise():
    """3 mm of phase noise per frequency (about the scene noise at 100 MHz) gives no wrap error."""
    rng = np.random.default_rng(0)
    distance = rng.uniform(0.02, 7.4, 20000)
    noisy = [
        np.mod(_wrapped(distance, f) + rng.normal(0.0, 0.003 / unambiguous_range(f), distance.size), 1.0)
        for f in (100e6, 120e6)
    ]
    found, _residual, ok = unwrap_two(*noisy, 100e6, 120e6)
    error = np.abs((found - distance + 3.75) % 7.4948 - 3.75)
    assert ok.all() and error.max() < 0.02


def test_disagreeing_phases_are_invalid():
    distance = np.array([1.0, 1.0])
    phase_a = _wrapped(distance, 100e6)
    phase_b = _wrapped(distance + np.array([0.0, 0.12]), 120e6)
    _found, _residual, ok = unwrap_two(phase_a, phase_b, 100e6, 120e6)
    assert ok.tolist() == [True, False]


def test_policy_taps_carry_the_unwrapped_phase_at_the_base_frequency():
    distance = np.array([[0.3, 4.0]])
    amplitude = np.array([[0.2, 0.01]])
    taps = base_taps(distance, amplitude, 20e6, np.array([[True, False]]))
    i, q = itof_iq(taps)
    assert np.isclose(np.mod(np.arctan2(q, i)[0, 0] / (2 * np.pi), 1.0), 0.3 / unambiguous_range(20e6))
    assert np.isclose(np.hypot(i, q)[0, 0], 0.2)
    assert np.all(taps[:, 0, 1] == 0.0)


def _camera(T, target, fov, px):
    return {
        "type": "perspective",
        "fov": fov,
        "near_clip": 0.001,
        "to_world": T().look_at(origin=[0, 0, 0], target=list(target), up=[0, 1, 0]),
        "film": {"type": "hdrfilm", "width": px, "height": px},
    }


def _diffuse(value):
    return {"type": "diffuse", "reflectance": {"type": "rgb", "value": [value] * 3}}


@pytest.mark.gpu
def test_phasor_tracer_matches_visionsim_on_a_plane_and_quadrature_in_a_corner():
    """Measured 2026-12-18: plane taps within 1.5 % of VisionSIM (0.66 % with the emitter at the lens); corner
    one-bounce phasor within 0.04 %."""
    mi = pytest.importorskip("mitsuba")
    from sensor_sim.sensors.emulated import _visionsim, itof_taps
    from sensor_sim.sensors.mitsuba.backend import NEAR_CLIP_M, trace_itof_phasor
    from sensor_sim.sensors.mitsuba.variant import RGB_VARIANT, require_variant

    require_variant(RGB_VARIANT)
    _visionsim()
    from visionsim.emulate.itof.simulation import simulate_measurements

    T = mi.ScalarTransform4f
    frequencies = (20e6, 100e6, 120e6)
    plane = mi.load_dict(
        {
            "type": "scene",
            "wall": {
                "type": "rectangle",
                "to_world": T().translate([0, 0, 1.2]).scale(5).rotate([0, 1, 0], 180),
                "bsdf": _diffuse(0.5),
            },
            "sensor": _camera(T, [0.2, 0.1, 1.2], 30, 32),
        }
    )
    out = trace_itof_phasor(
        plane, plane.sensors()[0], frequencies_hz=frequencies, max_depth=2, spp=64, seed=1, light_offset_m=0.0
    )
    distance = out["distance_m"]
    reference = itof_taps(distance, out["albedo"] * 1.2 / distance, simulate_measurements)
    ours = taps_from_phasor(out["power"], out["real"][0], out["imag"][0], out["albedo"])
    # VisionSIM puts the emitter at the lens; ours sits on the front face, NEAR_CLIP_M (10 mm) ahead, which shortens
    # the return path by about 1 cm at 1.2 m and raises the power by about 1.7 %. Measured: 1.5 % of the peak tap.
    assert np.abs(ours - reference).max() < 0.02 * np.abs(reference).max()

    corner = mi.load_dict(
        {
            "type": "scene",
            "back": {
                "type": "rectangle",
                "to_world": T().translate([0, 0, 1]).scale([2, 2, 1]).rotate([0, 1, 0], 180),
                "bsdf": _diffuse(0.5),
            },
            "side": {
                "type": "rectangle",
                "to_world": T().translate([0.3, 0, 0.5]).rotate([0, 1, 0], -90).scale([0.5, 0.5, 1]),
                "bsdf": _diffuse(0.5),
            },
            "sensor": _camera(T, [0.2, 0.0, 1.0], 0.05, 1),
        }
    )
    kwargs = {"frequencies_hz": frequencies, "light_offset_m": 0.0}
    direct = trace_itof_phasor(corner, corner.sensors()[0], max_depth=2, spp=1 << 14, seed=2, **kwargs)
    both = trace_itof_phasor(corner, corner.sensors()[0], max_depth=3, spp=1 << 21, seed=3, **kwargs)
    point = np.array([0.2, 0.0, 1.0])
    n = 800
    ys, zs = (np.arange(n) + 0.5) / n - 0.5, (np.arange(n) + 0.5) / n
    grid_y, grid_z = np.meshgrid(ys, zs)
    q = np.stack([np.full_like(grid_y, 0.3), grid_y, grid_z], -1)
    to_q = q - point
    d_pq = np.linalg.norm(to_q, axis=-1)
    u = to_q / d_pq[..., None]
    cos_p, cos_q = np.clip(-u[..., 2], 0, None), np.clip(u[..., 0], 0, None)
    # The emitter sits on the front face, NEAR_CLIP_M ahead of the lens (at the origin) along the optical axis.
    light = NEAR_CLIP_M * point / np.linalg.norm(point)
    to_l = q - light
    d_ql = np.linalg.norm(to_l, axis=-1)
    cos_ql = np.clip(to_l[..., 0] / d_ql, 0, None)
    weight = (0.5 / np.pi) * (0.5 * cos_ql / d_ql**2) * cos_p * cos_q / d_pq**2 / n**2
    length = np.linalg.norm(point) + d_pq + d_ql
    d_pl = np.linalg.norm(point - light)
    assert direct["power"][0, 0] == pytest.approx(0.5 * ((point - light)[2] / d_pl) / d_pl**2, rel=1e-4)
    for k, frequency in enumerate(frequencies):
        quadrature = (weight * np.exp(2j * np.pi * frequency * length / SPEED_OF_LIGHT)).sum()
        traced = complex(
            both["real"][k, 0, 0] - direct["real"][k, 0, 0], both["imag"][k, 0, 0] - direct["imag"][k, 0, 0]
        )
        assert abs(traced - quadrature) < 0.01 * abs(quadrature)


@pytest.mark.gpu
def test_offset_illuminator_casts_a_shadow():
    mi = pytest.importorskip("mitsuba")
    from sensor_sim.sensors.mitsuba.backend import trace_itof_phasor
    from sensor_sim.sensors.mitsuba.variant import RGB_VARIANT, require_variant

    require_variant(RGB_VARIANT)
    T = mi.ScalarTransform4f
    scene = mi.load_dict(
        {
            "type": "scene",
            "wall": {
                "type": "rectangle",
                "to_world": T().translate([0, 0, 1.0]).scale(5).rotate([0, 1, 0], 180),
                "bsdf": _diffuse(0.5),
            },
            "box": {"type": "cube", "to_world": T().translate([0, 0, 0.5]).scale(0.05), "bsdf": _diffuse(0.5)},
            "sensor": _camera(T, [0, 0, 1], 20, 64),
        }
    )
    dark = []
    for offset in (0.0, 0.05):
        out = trace_itof_phasor(
            scene, scene.sensors()[0], frequencies_hz=(100e6,), max_depth=2, spp=16, seed=4, light_offset_m=offset
        )
        wall = out["distance_m"] > 0.9
        dark.append(int((out["power"][wall] < 0.01 * np.median(out["power"][wall])).sum()))
    assert dark[0] == 0 and dark[1] > 100
