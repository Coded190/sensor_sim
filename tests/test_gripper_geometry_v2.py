"""Pad regions defined from opposing collision surfaces."""

import numpy as np

from sensor_sim.scene_gen.gripper_geometry_v2 import (
    aperture_measurement,
    define_pad,
    facing_face_ids,
    hull_fill,
    normals_face_each_other,
    pads_overlap,
    point_in_pad,
    projected_width,
    transform_pad,
    transform_points,
)


def _grid(origin, normal, tangent_u, tangent_v):
    points = []
    normals = []
    for u in (0.0, 0.01, 0.02):
        for v in (0.0, 0.015, 0.03):
            points.append(origin + tangent_u * u + tangent_v * v)
            normals.append(normal)
    return np.array(points), np.array(normals)


def _hand():
    fixed_points, fixed_normals = _grid(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    moving_points, moving_normals = _grid(np.array([0.04, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    fixed = define_pad(fixed_points, fixed_normals, moving_points.mean(axis=0))
    moving = define_pad(moving_points, moving_normals, fixed_points.mean(axis=0))
    return fixed_points, moving_points, fixed, moving


def test_inner_points_are_inside_and_the_back_face_is_outside():
    fixed_points, _, fixed, _ = _hand()
    assert point_in_pad(fixed_points[0], fixed)
    assert point_in_pad(fixed_points.mean(axis=0), fixed)
    back = fixed_points[0] - fixed.normal * 0.01
    assert not point_in_pad(back, fixed)


def test_wrist_and_palm_points_are_outside_both_pads():
    _, _, fixed, moving = _hand()
    wrist = np.array([-0.03, 0.01, 0.01])
    palm = np.array([0.02, -0.04, 0.01])
    assert not point_in_pad(wrist, fixed)
    assert not point_in_pad(wrist, moving)
    assert not point_in_pad(palm, fixed)
    assert not point_in_pad(palm, moving)


def test_opposing_pads_do_not_overlap_and_their_normals_face():
    _, _, fixed, moving = _hand()
    assert not pads_overlap(fixed, moving)
    assert normals_face_each_other(fixed, moving)
    assert fixed.normal[0] > 0.9
    assert moving.normal[0] < -0.9


def test_classification_survives_a_rigid_transform_of_the_hand():
    fixed_points, _, fixed, _ = _hand()
    angle = np.deg2rad(35.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    translation = np.array([0.1, -0.2, 0.3])
    moved_region = transform_pad(fixed, rotation, translation)
    moved_points = transform_points(fixed_points, rotation, translation)
    back = transform_points(fixed_points[0] - fixed.normal * 0.01, rotation, translation)[0]
    assert point_in_pad(moved_points[0], moved_region)
    assert not point_in_pad(back, moved_region)


def test_ambiguous_surface_is_rejected():
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]])
    normals = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    try:
        define_pad(points, normals, np.array([0.0, 1.0, 0.0]))
    except ValueError as exc:
        assert "pad_surface_ambiguous" in str(exc)
    else:
        raise AssertionError("reason=ambiguous_pad_was_accepted")


def test_aperture_reports_gap_and_requires_orthogonal_overlap():
    fixed_points, moving_points, _, _ = _hand()
    measured = aperture_measurement(fixed_points, moving_points, np.array([1.0, 0.0, 0.0]))
    assert abs(measured["signed_gap_m"] - 0.04) < 1e-9
    assert measured["orthogonal"]["pads_oppose"]
    shifted = moving_points + np.array([0.0, 0.2, 0.0])
    separated = aperture_measurement(fixed_points, shifted, np.array([1.0, 0.0, 0.0]))
    assert separated["signed_gap_m"] > 0.0
    assert not separated["orthogonal"]["pads_oppose"]


def test_projected_width_uses_the_requested_direction():
    vertices = np.array([[0.0, 0.0, 0.0], [0.113, 0.0, 0.0], [0.0, 0.047, 0.0], [0.0, 0.0, 0.029]])
    assert abs(projected_width(vertices, np.array([0.0, 0.0, 1.0])) - 0.029) < 1e-12
    assert abs(projected_width(vertices, np.array([1.0, 0.0, 0.0])) - 0.113) < 1e-12


def test_facing_faces_keep_the_opposing_side_and_reject_the_back():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.02, 0.0],
            [0.0, 0.0, 0.03],
            [0.0, 0.02, 0.03],
            [-0.01, 0.0, 0.0],
            [-0.01, 0.02, 0.0],
            [-0.01, 0.0, 0.03],
            [-0.01, 0.02, 0.03],
        ]
    )
    faces = np.array([[0, 1, 2], [4, 6, 5]])
    toward = facing_face_ids(vertices, faces, np.array([1.0, 0.0, 0.0]))
    away = facing_face_ids(vertices, faces, np.array([-1.0, 0.0, 0.0]))
    assert list(toward) == [0]
    assert list(away) == [1]
    assert facing_face_ids(vertices, faces, np.array([0.0, 1.0, 0.0])).size == 0


def test_real_jaw_faces_are_valid_and_face_each_other_on_the_source_mesh():
    from sensor_sim.scene_gen.pad_surface import PAD_MESHES, audit_pads, load_stl
    from sensor_sim.scene_gen.robot_kinematics import load_urdf

    import os
    from sensor_sim.paths import repo_path
    urdf = os.environ.get("SENSOR_SIM_SO101_URDF", "so_arm101.urdf")
    audit_path = str(repo_path("dataset/task_scene/reports/so_arm101_collision_approximation_audit.json"))
    report = audit_pads(urdf, audit_path)
    assert report["pair"]["source_surfaces_face_each_other"]
    assert report["status"] == "blocked"
    assert report["defensible_pad_surface"] is False
    model = load_urdf(urdf)
    for name, (link, filename) in PAD_MESHES.items():
        mesh = report["meshes"][name]
        candidate = mesh["candidate"]
        assert candidate["face_count"] > 0
        assert max(candidate["face_ids_head"]) < mesh["face_count"]
        assert candidate["normal_alignment"] > 0.9
        assert mesh["filename"].endswith(filename)
        assert not candidate["preserved_by_convex_hull"]
        assert mesh["imported"]["convex_hull_confirmed"]
        element = next(item for item in model.collisions if item.link == link and item.filename.endswith(filename))
        from pathlib import Path

        stl = load_stl(Path(urdf).parent / element.filename)
        local = _unit(stl["normals"][0])
        rotated = element.origin[:3, :3] @ local
        corners = stl["vertices"][stl["faces"][0]]
        transformed = corners @ element.origin[:3, :3].T + element.origin[:3, 3]
        geometric = _unit(np.cross(transformed[1] - transformed[0], transformed[2] - transformed[0]))
        assert abs(float(geometric @ _unit(rotated))) > 0.99
    assert report["meshes"]["fixed"]["filename"] != report["meshes"]["servo"]["filename"]
    assert report["meshes"]["moving"]["filename"] != report["meshes"]["wrist"]["filename"]


def _unit(vector):
    value = np.asarray(vector, dtype=float)
    return value / np.linalg.norm(value)


def test_convex_hull_fill_detects_a_pocket():
    box = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.2],
        ]
    )
    report = hull_fill(box)
    assert report["fills_concavity"]
    assert report["max_depth_m"] > 0.001
