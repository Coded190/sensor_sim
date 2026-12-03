"""Arm visuals match the URDF count, one pose, and the two material colors."""

import numpy as np

from sensor_sim.policy.mitsuba_step import arm_visuals, ensure_dynamic
from sensor_sim.policy.robot_meshes import material_rgb, visual_matrix
from sensor_sim.scene_gen.robot_kinematics import load_urdf, visual_world
from sensor_sim.scene_gen.start_state import URDF_PATH


def test_material_colors_match_the_urdf():
    assert material_rgb("3d_printed") == (1.0, 0.82, 0.12)
    assert material_rgb("sts3215") == (0.1, 0.1, 0.1)


def test_instance_count_and_one_visual_matrix():
    model = load_urdf(URDF_PATH)
    scene = {"type": "scene"}
    ensure_dynamic(scene, list(model.links), model=model)
    records = arm_visuals(scene)
    assert len(records) == len(model.visuals) == 17
    printed = [record for record in records if record.element.material == "3d_printed"]
    servo = [record for record in records if record.element.material == "sts3215"]
    assert scene[printed[0].group]["mesh"]["bsdf"]["reflectance"]["value"] == [1.0, 0.82, 0.12]
    assert scene[servo[0].group]["mesh"]["bsdf"]["reflectance"]["value"] == [0.1, 0.1, 0.1]
    link = np.eye(4)
    link[:3, 3] = (1.0, 2.0, 3.0)
    element = records[0].element
    got = visual_matrix(link, element, hide=False)
    np.testing.assert_allclose(got, visual_world(link, element))
    hidden = visual_matrix(link, element, hide=True)
    assert hidden[2, 3] == -10.0
    assert "dyn_t_stem" in scene
    assert scene["grp_dyn_t_stem"]["mesh"]["bsdf"]["material"] == "Al"
