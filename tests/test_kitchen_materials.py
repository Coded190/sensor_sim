"""Material-id pixels become the coarse filter's metalness, IOR, and r0."""

import numpy as np

from sensor_sim.polarization.kitchen_materials import (
    ALUMINUM_R0,
    filter_parameters,
    parameter_images,
    records_by_blender_name,
)
from sensor_sim.scene_gen.usd_to_mitsuba import POLARIZATION_CONDUCTOR, POLARIZATION_DIELECTRIC


def test_aluminum_fallback_and_authored_conductor():
    fallback = filter_parameters({"polarization_class": POLARIZATION_CONDUCTOR})
    assert fallback["metalness"] == 1.0
    assert fallback["r0"] == ALUMINUM_R0
    assert fallback["r0_source"] == "aluminum_fallback"
    authored = filter_parameters({"polarization_class": POLARIZATION_CONDUCTOR, "r0": 0.68})
    assert authored["r0"] == 0.68
    assert authored["r0_source"] == "authored"


def test_dielectric_uses_authored_ior_and_diffuse_stays_unpolarized():
    glass = filter_parameters({"polarization_class": POLARIZATION_DIELECTRIC, "ior": 1.45})
    assert glass["metalness"] == 0.0
    assert glass["ior"] == 1.45
    assert glass["r0"] == 0.0
    plastic = filter_parameters({"polarization_class": "polarization_aware_plastic"})
    assert plastic["metalness"] == 0.0
    assert plastic["r0_source"] == "unpolarized_lobe"


def test_parameter_images_paint_ids_and_count_unmatched():
    index = np.array([[0, 1], [2, 1]], dtype=np.int32)
    images = parameter_images(
        index,
        {1: "copper", 2: "missing"},
        {"copper": {"polarization_class": POLARIZATION_CONDUCTOR, "r0": 0.5}},
    )
    assert images["metalness"][0, 1] == 1.0
    assert images["r0"][1, 1] == 0.5
    assert images["metalness"][1, 0] == 0.0
    assert images["ior"][1, 0] == 1.5
    assert images["unmatched_pixels"] == 1
    assert images["unmatched_fraction"] == 1.0 / 3.0


def test_blender_suffix_matches_a_unanimous_bundle_stem():
    glass = {"id": "World__materials_shader_window_glass_001", "polarization_class": POLARIZATION_DIELECTRIC, "ior": 1.45}
    other = {"id": "World__materials_shader_window_glass_002", "polarization_class": POLARIZATION_DIELECTRIC, "ior": 1.45}
    metal_a = {"id": "World__materials_shader_brushed_metal_001", "polarization_class": POLARIZATION_CONDUCTOR}
    metal_b = {"id": "World__materials_shader_brushed_metal_002", "polarization_class": "polarization_aware_plastic"}
    found = records_by_blender_name(
        ["shader_window_glass.016", "shader_brushed_metal.003", "dyn_wrist_link_1", "policy_t"],
        [glass, other, metal_a, metal_b],
        {"policy_t": {"polarization_class": POLARIZATION_CONDUCTOR, "r0": 0.68}},
    )
    assert found["shader_window_glass.016"]["ior"] == 1.45
    assert "shader_brushed_metal.003" not in found
    assert found["dyn_wrist_link_1"]["polarization_class"] == "depolarizing_approximation"
    assert found["policy_t"]["r0"] == 0.68
