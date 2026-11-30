"""Canonical visual transforms before a Mitsuba replay."""

import numpy as np

from sensor_sim.scene_gen.robot_kinematics import origin_matrix
from sensor_sim.scene_gen.robot_visual_replay import mitsuba_visual_transform, transform_point, world_visual_transform


def test_identity_translation_rotation_and_scale_move_known_points():
    identity = np.eye(4)
    assert np.allclose(transform_point(world_visual_transform(identity, identity, [1.0, 1.0, 1.0]), [0.2, -0.1, 0.3]), [0.2, -0.1, 0.3])
    translated = origin_matrix([0.4, -0.2, 0.1], [0.0, 0.0, 0.0])
    assert np.allclose(transform_point(world_visual_transform(translated, identity, [1.0, 1.0, 1.0]), [0.0, 0.0, 0.0]), [0.4, -0.2, 0.1])
    turned = origin_matrix([0.0, 0.0, 0.0], [0.0, 0.0, np.pi / 2.0])
    assert np.allclose(transform_point(world_visual_transform(identity, turned, [1.0, 1.0, 1.0]), [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-9)
    scaled = world_visual_transform(identity, identity, [2.0, 3.0, 4.0])
    assert np.allclose(transform_point(scaled, [1.0, 1.0, 1.0]), [2.0, 3.0, 4.0])
    mitsuba = mitsuba_visual_transform(translated, turned, [2.0, 1.0, 1.0])
    assert np.allclose(transform_point(mitsuba, [1.0, 0.0, 0.0]), transform_point(world_visual_transform(translated, turned, [2.0, 1.0, 1.0]), [1.0, 0.0, 0.0]))
