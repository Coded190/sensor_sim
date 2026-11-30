"""The visibility camera has to contain the recorded bounds."""

import numpy as np

from sensor_sim.scene_gen.camera_frame import framing_camera, projected_box


def test_frustum_contains_the_recorded_robot_table_and_can_bounds():
    minimum = np.array([-0.55, -0.50, 0.0])
    maximum = np.array([0.55, 0.20, 1.05])
    camera = framing_camera(minimum, maximum, fov_deg=40.0, width=640, height=480)
    corners = [[x, y, z] for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])]
    projected = projected_box(corners, camera["origin_m"], camera["target_m"], camera["fov_deg"], camera["width"], camera["height"])
    assert camera["corners_inside"]
    assert projected["inside"]
    assert projected["min_xy"][0] > -1.0
    assert projected["max_xy"][0] < 1.0
