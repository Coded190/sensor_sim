"""5D Jacobian finite differences, damping, and convex distance."""

import numpy as np
import pytest

from sensor_sim.scene_gen.robot_kinematics import load_urdf
from sensor_sim.scene_gen.robot_reachability import (
    DAMPING,
    POSITION_TOLERANCE_M,
    APPROACH_TOLERANCE_DEG,
    convex_distance,
    damping_sensitivity,
    deterministic_task_seeds,
    finite_difference_jacobian,
    fk_ik_positive_controls,
    geometric_jacobian,
    jacobian_errors,
    solve_ik,
    tangent_basis,
    task_jacobian,
    transport_to_tcp,
    world_aabb_targets,
)

URDF = "/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf"


def test_tangent_basis_is_orthonormal_and_perpendicular_to_the_approach():
    approach = np.array([0.2, -0.3, 0.9])
    basis = tangent_basis(approach)
    assert basis.shape == (3, 2)
    assert abs(float(basis[:, 0] @ basis[:, 1])) < 1e-9
    assert abs(float(np.linalg.norm(basis[:, 0]) - 1.0)) < 1e-9
    unit = approach / np.linalg.norm(approach)
    assert np.allclose(basis.T @ unit, 0.0, atol=1e-9)


def test_tcp_jacobian_matches_central_differences_at_two_step_sizes():
    model = load_urdf(URDF)
    values = [0.2, -0.4, 0.3, 1.0, -0.5, 0.2]
    state = geometric_jacobian(model, model.controlled_positions(values))
    length = sum(np.linalg.norm(model.joint(name).origin[:3, 3]) for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"))
    analytic, _ = task_jacobian(state["linear"], state["angular"], state["approach"], length)
    for step in (1.0e-4, 5.0e-5):
        numeric = finite_difference_jacobian(model, values, step)
        errors = jacobian_errors(analytic, numeric)
        assert errors["passed"], errors["absolute_max"]


def test_link_origin_transport_matches_the_tcp_columns():
    model = load_urdf(URDF)
    values = [0.0, 0.0, 0.0, 1.57, 0.0, 0.0]
    state = geometric_jacobian(model, model.controlled_positions(values))
    transforms = model.link_transforms(model.controlled_positions(values))
    link = transforms["gripper_link"]
    tcp = link @ model.tcp_in_gripper()
    offset = tcp[:3, 3] - link[:3, 3]
    linear_link = []
    for index, name in enumerate(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")):
        joint = model.joint(name)
        frame = transforms[joint.parent] @ joint.origin
        axis = frame[:3, :3] @ joint.axis
        linear_link.append(np.cross(axis, link[:3, 3] - frame[:3, 3]))
    transported = transport_to_tcp(np.column_stack(linear_link), state["angular"], offset)
    assert np.allclose(transported, state["linear"], atol=1e-9)


def test_one_damping_value_is_used_and_a_nearby_target_can_converge():
    model = load_urdf(URDF)
    values = [0.0, -0.5, 0.6, 1.0, 0.2, 0.0]
    sweep = damping_sensitivity(model, values)
    assert [row["damping"] for row in sweep] == [0.01, 0.05, 0.1]
    assert DAMPING == 0.05
    state = geometric_jacobian(model, model.controlled_positions(values))
    solved = solve_ik(model, state["tcp_position_m"] + np.array([0.01, -0.01, 0.005]), state["approach"], values)
    assert solved["solved"]
    assert solved["damping"] == DAMPING


def test_convex_distance_separates_boxes_and_detects_overlap():
    left = _box(np.zeros(3), 0.05)
    right = _box(np.array([0.2, 0.0, 0.0]), 0.05)
    distance = convex_distance(left, right)
    assert abs(distance - 0.1) < 1e-3
    overlap = convex_distance(left, _box(np.array([0.04, 0.0, 0.0]), 0.05))
    assert overlap == 0.0


def test_pregrasp_targets_stay_above_the_support_plane():
    vertices = np.array([[-0.05, -0.02, 0.8], [0.05, 0.02, 0.86]])
    targets = world_aabb_targets(vertices, 0.8)
    assert targets
    assert all(item["position_m"][2] > 0.8 for item in targets)
    assert any(item["name"] == "can_plus_z" for item in targets)
    top = next(item for item in targets if item["name"] == "can_plus_z")
    assert np.allclose(top["approach"], [0.0, 0.0, -1.0])


def test_task_seeds_are_deterministic_and_inside_the_central_band():
    model = load_urdf(URDF)
    ready = [0.0, 0.2, -0.2, 0.4, 0.1, 1.2]
    first = deterministic_task_seeds(model, ready)
    second = deterministic_task_seeds(model, ready)
    assert first == second
    assert len(first) == 9
    assert first[0] == ready
    for pose in first[1:]:
        assert pose[5] == pytest.approx(1.2)
        for name, value in zip(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"), pose[:5]):
            joint = model.joint(name)
            span = joint.upper - joint.lower
            assert joint.lower + 0.1 * span - 1e-9 <= value <= joint.upper - 0.1 * span + 1e-9


def test_three_fk_targets_are_recovered_from_the_fixed_perturbation():
    controls = fk_ik_positive_controls(load_urdf(URDF))
    assert len(controls) == 3
    assert all(row["passed"] for row in controls)
    assert all(row["position_error_m"] <= POSITION_TOLERANCE_M for row in controls)
    assert all(row["approach_error_deg"] <= APPROACH_TOLERANCE_DEG for row in controls)
    assert controls[0]["perturbation_rad"] == [0.05, -0.04, 0.03, -0.02, 0.04, 0.0]


def _box(center, half):
    corners = np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)], dtype=float)
    return corners + center
