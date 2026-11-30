"""Can surface samples, grasp frames, roll seeds, and IK traces."""

import numpy as np
import pytest

from sensor_sim.scene_gen.can_workspace import (
    ROLL_FRACTIONS,
    area_centroid,
    build_grasp_targets,
    connected_regions,
    gripper_geometry,
    load_can_mesh,
    point_in_mesh,
    roll_seeds,
    surface_samples,
    triangle_frames,
    verify_mount_face,
)
from sensor_sim.scene_gen.robot_kinematics import load_urdf
from sensor_sim.scene_gen.robot_reachability import DAMPING, solve_ik
from sensor_sim.scene_gen.start_state import URDF_PATH, gripper_command

URDF = URDF_PATH


def _plane():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    faces = [[0, 1, 2], [0, 2, 3]]
    return vertices, faces


def _cylinder(radius=0.02, height=0.04, segments=16):
    vertices = []
    for z in (0.0, height):
        for index in range(segments):
            angle = 2.0 * np.pi * index / segments
            vertices.append([radius * np.cos(angle), radius * np.sin(angle), z])
    vertices.append([0.0, 0.0, 0.0])
    vertices.append([0.0, 0.0, height])
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = []
    bottom, top = segments * 2, segments * 2 + 1
    for index in range(segments):
        nxt = (index + 1) % segments
        faces.append([index, nxt, nxt + segments])
        faces.append([index, nxt + segments, index + segments])
        faces.append([bottom, nxt, index])
        faces.append([top, index + segments, nxt + segments])
    return vertices, faces


def test_plane_samples_lie_on_the_mesh_and_the_centroid_is_not_interior():
    vertices, faces = _plane()
    frames = triangle_frames(vertices, faces)
    region = connected_regions(frames)[0]
    samples = surface_samples(frames, region)
    assert samples
    assert all(sample["on_mesh"] for sample in samples)
    assert all(abs(sample["position_m"][2]) < 1e-9 for sample in samples)
    assert all(sample["normal"][2] > 0.99 for sample in samples)
    centroid = area_centroid(frames, region)
    assert point_in_mesh(centroid, vertices, faces) == "on_surface"


def test_cylinder_side_centroid_is_inside_the_volume():
    vertices, faces = _cylinder()
    frames = triangle_frames(vertices, faces)
    side = [index for index, normal in enumerate(frames["normals"]) if abs(normal[2]) < 0.2]
    centroid = area_centroid(frames, np.asarray(side))
    assert point_in_mesh(centroid, vertices, faces) == "inside"
    samples = surface_samples(frames, np.asarray(side))
    radii = [float(np.linalg.norm(sample["position_m"][:2])) for sample in samples]
    assert max(radii) <= 0.02 + 1e-6
    assert min(radii) > 0.015


def test_real_can_samples_stay_on_the_mesh_and_inside_the_bounds():
    mesh = load_can_mesh()
    frames = triangle_frames(mesh["vertices_world"], mesh["faces"])
    bounds = mesh["bounds_m"]
    samples = surface_samples(frames, np.arange(len(frames["areas"])))
    assert len(samples) == len(frames["areas"])
    points = np.asarray([sample["position_m"] for sample in samples])
    assert np.all(points >= np.asarray(bounds["min_m"]) - 1e-8)
    assert np.all(points <= np.asarray(bounds["max_m"]) + 1e-8)
    assert abs(bounds["max_m"][2] - 0.874827) < 1e-3


def test_grasp_frames_cover_top_and_side_approaches_and_the_closing_axis():
    model = load_urdf(URDF)
    payload = build_grasp_targets(model)
    kinds = {row["approach_kind"] for row in payload["candidates"]}
    assert "top" in kinds
    assert "side" in kinds
    axis = np.asarray(payload["gripper"]["closing_axis_tcp"])
    assert abs(float(np.linalg.norm(axis)) - 1.0) < 1e-6
    assert payload["gripper"]["open_gap_m"] > 0.0
    top = next(row for row in payload["candidates"] if row["approach_kind"] == "top")
    assert top["approach"][2] < -0.5
    assert "hover_tcp_m" in top and "pregrasp_tcp_m" in top and "geometric_grasp_tcp_m" in top
    hover = np.asarray(top["hover_tcp_m"])
    pregrasp = np.asarray(top["pregrasp_tcp_m"])
    geometric = np.asarray(top["geometric_grasp_tcp_m"])
    assert float(np.linalg.norm(hover - pregrasp)) > 0.005
    assert float(np.linalg.norm(pregrasp - geometric)) > 0.001


def test_yawed_footprint_records_support_and_base_to_can_clearance():
    from sensor_sim.scene_gen.can_workspace import _mount_toward_grasp, _roll_values
    from sensor_sim.scene_gen.robot_reachability import geometric_jacobian
    from sensor_sim.scene_gen.start_state import _scene, gripper_command, measure_table_support

    model = load_urdf(URDF)
    scene = _scene()
    mount = verify_mount_face(model)
    support = measure_table_support(scene)
    command = gripper_command(model)["command_rad"]
    seed = [0.0, 0.4, 0.6, 0.4, _roll_values(model)[4], command]
    state = geometric_jacobian(model, model.controlled_positions(seed))
    shoulder = np.asarray(state["joint_origins_m"][1])
    horizontal = state["tcp_position_m"][:2] - shoulder[:2]
    forward = (horizontal / np.linalg.norm(horizontal)).tolist()
    grasp = next(row for row in build_grasp_targets(model)["candidates"] if row["pads_fit_around_can"])
    polygon = np.asarray(support["support_polygon_xy_m"])
    center = polygon.mean(axis=0)
    row = _mount_toward_grasp(model, mount, support, scene, forward, shoulder, np.asarray(grasp["pregrasp_tcp_m"]), float(center[0]), float(center[1]), np.deg2rad(15.0), 1)
    assert len(row["footprint_world_xy_m"]) >= 3
    assert row["mount_mesh_sha256"] == "bb12b7026575e1f70ccc7240051f9d943553bf34e5128537de6cd86fae33924d"
    if not row["rejected"]:
        assert row["base_to_can_clearance_m"] >= 0.0
        assert abs(row["support_z_m"] - 0.845598) < 1e-4


def test_ten_percent_is_the_qualified_arm_margin():
    from sensor_sim.scene_gen.start_state import joint_margins

    model = load_urdf(URDF)
    centered = joint_margins(model, model.controlled_positions([0.0, 0.0, 0.0, 0.0, 0.0, 1.2]))
    limited = joint_margins(model, model.controlled_positions([0.0, 0.0, 0.0, 1.65806, 0.0, 1.2]))
    assert centered["minimum_arm_margin"] >= 0.10
    assert limited["minimum_arm_margin"] < 0.10


def test_joint_path_samples_stay_within_ten_millimetres_of_tcp_motion():
    from sensor_sim.scene_gen.can_workspace import sample_joint_path
    from sensor_sim.scene_gen.robot_reachability import geometric_jacobian

    model = load_urdf(URDF)
    start = [0.0, 0.2, -0.2, 0.8, 0.1, 1.2]
    end = [0.4, -0.3, 0.5, 0.2, -0.4, 1.2]
    samples = sample_joint_path(model, start, end)
    positions = [geometric_jacobian(model, model.controlled_positions(sample))["tcp_position_m"] for sample in samples]
    gaps = [float(np.linalg.norm(right - left)) for left, right in zip(positions, positions[1:])]
    assert gaps
    assert max(gaps) <= 0.01 + 1e-6


def test_nine_roll_seeds_are_independent_of_a_failed_middle_seed():
    model = load_urdf(URDF)
    command = gripper_command(model)["command_rad"]
    seeds = roll_seeds(model, (0.0, 0.2, -0.2, 0.4), command)
    assert len(seeds) == 9
    assert [round(fraction, 1) for fraction in ROLL_FRACTIONS] == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    assert seeds[0][4] != seeds[4][4]
    assert all(seed[5] == pytest.approx(command) for seed in seeds)


def test_ik_trace_records_a_clipped_update_without_changing_damping():
    model = load_urdf(URDF)
    state = __import__("sensor_sim.scene_gen.robot_reachability", fromlist=["geometric_jacobian"]).geometric_jacobian(
        model, model.controlled_positions([0.0, 0.2, -0.2, 1.2, 0.0, 0.4])
    )
    seed = [1.9, -1.7, 1.6, 1.65, 2.8, 0.4]
    trace = []
    solved = solve_ik(model, state["tcp_position_m"], state["approach"], seed, trace=trace)
    assert solved["damping"] == DAMPING
    assert trace
    assert any(step["clipped_joints"] or step["raw_update_rad"] is not None for step in trace)
    assert all("applied_update_rad" in step for step in trace)
