"""Physical iToF mixes the returns inside a pixel; approximate iToF carries the same phase and amplitude.

Sensor method audit, 2026-12-18 (docs/experiments/2026-12-17-visionsim-rl/sensor-method-audit.md, A5 and item 6).
"""

from __future__ import annotations

import numpy as np
import pytest

from sensor_sim.sensors.emulated import itof_subpixel_taps, phase_from_taps, visionsim_itof
from sensor_sim.sensors.measurements import ITOF_RANGE_M
from sensor_sim.sensors.methods import ITOF_HZ, SPEED_OF_LIGHT, homodyne_phase, ideal_itof_amplitude
from sensor_sim.sensors.policy_inputs import itof_iq

# A narrow camera looking down -z, so every ray is within 0.03 degrees of the axis and cos theta is 1.
WRIST = {"origin_m": [0.0, 0.0, 0.0], "target_m": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0], "fov_deg": 0.1}


def _samples(distances: np.ndarray, factor: int, albedo: float = 1.0) -> dict:
    normals = np.zeros((*distances.shape, 3))
    normals[..., 2] = 1.0  # facing the camera
    return {"distance_m": distances, "albedo": np.full(distances.shape, albedo), "normals": normals, "factor": factor}


def _phasor(distance: float, weight: float) -> complex:
    return weight * np.exp(2j * np.pi * (2.0 * ITOF_HZ * distance / SPEED_OF_LIGHT))


def test_one_return_per_pixel_equals_visionsim_on_that_depth():
    depth = np.array([[0.4, 0.9], [1.3, 2.2]])
    factor = 3
    fine = np.kron(depth, np.ones((factor, factor)))
    taps = itof_subpixel_taps(_samples(fine, factor, albedo=0.6), WRIST, visionsim_itof)
    reference = visionsim_itof(depth, np.full(depth.shape, 0.6))
    np.testing.assert_allclose(taps, reference, rtol=1e-6)


def test_an_edge_pixel_sums_both_phasors_like_a_real_sensor():
    near, far = 0.5, 1.5
    factor = 4
    fine = np.full((factor, factor), far)
    fine[:, : factor // 2] = near  # half the pixel sees the near surface
    taps = itof_subpixel_taps(_samples(fine, factor), WRIST, visionsim_itof)
    decoded = float(phase_from_taps(taps)[0, 0]) * ITOF_RANGE_M
    # Analytic pixel: the mean of the two returns' phasors, each weighted by 1/d^2.
    mixed = 0.5 * (_phasor(near, 1 / near**2) + _phasor(far, 1 / far**2))
    expected = (np.angle(mixed) / (2.0 * np.pi)) % 1.0 * ITOF_RANGE_M
    assert decoded == pytest.approx(expected, abs=1e-3)
    # The near return is 9x brighter, so the pixel decodes far nearer than the mean depth (1.0 m) the old
    # pixel-averaged AOV gave, but beyond the near surface: a flying pixel.
    assert near < decoded < 0.7
    legacy = float(phase_from_taps(visionsim_itof(np.array([[fine.mean()]]), np.ones((1, 1))))[0, 0]) * ITOF_RANGE_M
    assert legacy == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("distance", [0.05, 0.3, 1.0, 2.5])
@pytest.mark.parametrize("albedo", [0.2, 0.9])
def test_approximate_amplitude_and_phase_match_the_noise_free_physical_taps(distance, albedo):
    depth = np.full((2, 2), distance)
    taps = visionsim_itof(depth, np.full(depth.shape, albedo))
    i, q = itof_iq(taps)
    physical_amplitude = np.hypot(i, q)
    physical_phase = phase_from_taps(taps)
    approximate = ideal_itof_amplitude(depth, np.full(depth.shape, albedo), np.ones(depth.shape))
    np.testing.assert_allclose(approximate, physical_amplitude, rtol=2e-3)
    np.testing.assert_allclose(homodyne_phase(depth), physical_phase, atol=1e-4)


def test_approximate_amplitude_is_zero_where_nothing_was_hit():
    amplitude = ideal_itof_amplitude(np.array([0.0, -1.0, 2.0]), np.ones(3), np.ones(3))
    assert amplitude[0] == 0.0 and amplitude[1] == 0.0 and amplitude[2] > 0.0


@pytest.mark.gpu
def test_render_itof_samples_resolves_an_edge_inside_one_pixel():
    """A near plane covers half of one film column; its sub-pixels see two depths, and its taps mix them."""
    mi = pytest.importorskip("mitsuba")
    from sensor_sim.sensors.mitsuba import backend
    from sensor_sim.sensors.mitsuba.variant import RGB_VARIANT, require_variant

    require_variant(RGB_VARIANT)
    width, fov, factor = 8, 40.0, 4
    pixel_tan = 2.0 * np.tan(np.radians(fov / 2.0)) / width
    edge_x = 0.5 * (0.5 * pixel_tan)  # the centre line of film column 4, on the plane at 0.5 m
    gray = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.5, 0.5, 0.5]}}
    scene = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 2},
        "sensor": {
            "type": "perspective",
            "fov": fov,
            "fov_axis": "x",
            "to_world": mi.ScalarTransform4f.look_at(origin=[0, 0, 0], target=[0, 0, -1], up=[0, 1, 0]),
            "sampler": {"type": "independent"},
            "film": {
                "type": "hdrfilm",
                "width": width,
                "height": width,
                "pixel_format": "rgb",
                "rfilter": {"type": "box"},
            },
        },
        "near": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([edge_x - 1.0, 0.0, -0.5]).scale([1.0, 2.0, 1.0]),
            "bsdf": gray,
        },
        "far": {
            "type": "rectangle",
            "to_world": mi.ScalarTransform4f().translate([0, 0, -1.5]).scale(5.0),
            "bsdf": gray,
        },
        "light": {"type": "constant"},
    }
    try:
        samples = backend.render_itof_samples(scene, factor, seed=0)
        # The second call reuses the cached camera and recorded graph; it must follow the bound camera's pose.
        params = backend._BOUND[id(scene)][1]
        params["sensor.to_world"] = mi.Transform4f.look_at(origin=[0, 0, 0.5], target=[0, 0, -1], up=[0, 1, 0])
        params.update()
        moved = backend.render_itof_samples(scene, factor, seed=1)
    finally:
        backend.release_scene(scene)
    assert id(scene) not in backend._ITOF
    centre = width * factor // 2
    # 0.5 m further back, the near plane is at 1.0 m depth instead of 0.5 m: every ray to it is twice as long.
    assert moved["distance_m"][centre, 0] == pytest.approx(2.0 * samples["distance_m"][centre, 0], rel=0.01)
    distance = samples["distance_m"]
    assert distance.shape == (width * factor, width * factor) and samples["factor"] == factor
    row = width * factor // 2
    edge = distance[row, 4 * factor : 5 * factor]  # the sub-pixels of film column 4
    assert edge[:2].max() < 0.6 and edge[2:].min() > 1.4  # two surfaces inside one pixel
    wrist = {"origin_m": [0, 0, 0], "target_m": [0, 0, -1], "up": [0, 1, 0], "fov_deg": fov}
    decoded = phase_from_taps(itof_subpixel_taps(samples, wrist, visionsim_itof)) * ITOF_RANGE_M
    mean_depth = distance.reshape(width, factor, width, factor).mean(axis=(1, 3))
    assert decoded[width // 2, 3] == pytest.approx(mean_depth[width // 2, 3], abs=0.01)  # interior: one surface
    assert decoded[width // 2, 4] < mean_depth[width // 2, 4] - 0.2  # edge: the brighter near return dominates
