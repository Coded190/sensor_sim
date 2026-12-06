"""Support, surface-gap, closure, and lift rules for the grasp alignment."""

import importlib.util
import inspect
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.jaw_collision import complete_jaw_pieces, surface_fidelity
from sensor_sim.scene_gen.grasp_alignment import (
    ARM_SETTLE_LIMIT_STEPS,
    aperture_terms,
    can_longitudinal_axis,
    can_between_pads,
    compressive_normal_impulse,
    classify_pair_event,
    five_dof_acceptance,
    fixed_gap_blocks_pinch,
    halton_arm_samples,
    pinch_at_one_angle,
    pinch_rank_key,
    centering_shift,
    classify_contact_event,
    collider_inventory,
    direction_variation_deg,
    fixed_patch_reaches,
    gap_change_cause,
    grasp_frame_axes,
    gravity_settled,
    hull_overfill,
    ik_seed_set,
    lift_without_bilateral,
    live_tcp_pose,
    load_threshold_from_controls,
    loaded_bilateral,
    measured_next_target,
    nearest_accepted_mounts,
    nonpad_reaches_before_both_pads,
    pairwise_onset_interval,
    patch_closing_axis,
    patch_normals_face,
    patch_on_active_surface,
    saturated_while_missing,
    select_inward_surface,
    settle_result,
    shape_role,
    station_scalars,
    tcp_pose_error,
    can_bottom_z,
    closing_direction,
    closure_step_rad,
    consecutive_bilateral,
    increment_settled,
    interpret_support,
    lift_cleared,
    one_sided_abort,
    relative_slip,
    sample_alignment,
    signed_convex_separation,
    support_is_stable,
)
from sensor_sim.scene_gen.ready_trajectory import effective_velocity_limits, segment_duration_s
from sensor_sim.scene_gen.robot_reachability import APPROACH_TOLERANCE_DEG, POSITION_TOLERANCE_M, solve_ik


def test_inward_surface_follows_the_closing_axis_and_keeps_its_identity():
    toward = [0.0, 1.0, 0.0]
    rows = [
        {"path": "vertical", "normal": [0.0, 0.0, 1.0], "signed_separation_m": 0.001},
        {"path": "far", "normal": [0.0, 1.0, 0.0], "signed_separation_m": 0.02},
        {"path": "near", "normal": [0.0, 0.9, 0.1], "signed_separation_m": 0.004},
    ]
    selected = select_inward_surface(rows, toward)
    assert selected["path"] == "near"
    assert gap_change_cause({"path": "near", "transform": [1.0]}, {"path": "other", "transform": [1.0]}) == "piece_changed"
    assert gap_change_cause({"path": "near", "transform": [1.0]}, {"path": "near", "transform": [1.2]}) == "transform_changed"


def test_contact_classes_keep_offset_overlap_and_load_apart():
    assert classify_contact_event(0.002, 0.0, 0.005, 0.01) == "contact_offset"
    assert classify_contact_event(-0.001, 0.0, 0.005, 0.01) == "geometric_overlap"
    assert classify_contact_event(-0.001, 0.2, 0.005, 0.01) == "load_bearing"
    assert classify_contact_event(0.02, None, 0.005, 0.01) == "clear"


def test_a_nonpad_body_that_arrives_first_rejects_the_candidate():
    assert nonpad_reaches_before_both_pads(0.2, 0.3, 0.1)["reject"]
    assert not nonpad_reaches_before_both_pads(0.1, 0.15, 0.4)["reject"]
    assert nonpad_reaches_before_both_pads(None, 0.2, None)["reason"] == "pad_never_reaches"


def test_settling_blocks_after_240_steps_and_the_command_uses_the_measurement():
    result = settle_result(ARM_SETTLE_LIMIT_STEPS, [0.027] * ARM_SETTLE_LIMIT_STEPS)
    assert result["blocked"]
    assert result["reason"] == "settling_timeout"
    assert settle_result(10, [0.01, 0.01, 0.01])["settled"]
    assert abs(measured_next_target(1.25, -1.0, 0.002) - 1.248) < 1e-12


def test_loaded_bilateral_contact_is_required_before_a_lift():
    flags = [{"fixed_loaded": True, "moving_loaded": True, "nonpad": False}] * 6
    assert loaded_bilateral(flags)["passed"]
    offset_only = [{"fixed_loaded": False, "moving_loaded": False, "nonpad": False}] * 6
    assert not loaded_bilateral(offset_only)["passed"]
    assert lift_without_bilateral()["status"] == "blocked"


def test_convex_hull_overfill_detects_a_vertex_inside_the_hull():
    corners = _cube(0.0)
    assert not hull_overfill(corners)["overfills_concavity"]
    filled = np.vstack([corners, np.array([[0.5, 0.5, 0.5]])])
    assert hull_overfill(filled)["overfills_concavity"]


def test_centering_shift_opens_the_near_pad_and_closes_the_far_pad():
    shift = centering_shift(0.0005, 0.022, [0.0, 1.0, 0.0], [0.0, -1.0, 0.0])
    assert shift["status"] == "solved"
    assert shift["shift_m"][1] < 0.0
    assert abs(shift["predicted_gap_m"] - 0.01125) < 1e-9


def test_lift_scene_spawns_the_table():
    from sensor_sim.paths import repo_path

    diagnose = repo_path("scripts/archive/isaac/diagnose_so_arm101_pad_runtime_contact.py")
    spec = importlib.util.spec_from_file_location(
        "diagnose_so_arm101_pad_runtime_contact",
        diagnose,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "_spawn_table(" in inspect.getsource(module._lift)


def test_support_interpretation_names_the_failing_layer():
    assert interpret_support(False, False, False)["layer"] == "scene"
    assert interpret_support(True, False, False)["layer"] == "robot"
    assert interpret_support(True, True, False)["layer"] == "gripper"
    assert interpret_support(True, True, True)["reason"] == "original_lift_omitted_the_table"


def test_support_requires_contact_bottom_and_a_quiet_window():
    errors = [0.0002] * 20
    speeds = [0.001] * 20
    assert support_is_stable(errors, speeds, True)["passed"]
    assert not support_is_stable(errors, speeds, False)["passed"]
    assert not support_is_stable([-0.006] * 20, speeds, True)["passed"]
    assert not support_is_stable(errors, [0.02] * 20, True)["passed"]


def test_can_bottom_uses_the_live_rotation():
    corners = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.03]])
    bottom = can_bottom_z(corners, [0.0, 0.0, 0.845598], np.eye(3))
    assert abs(bottom - 0.845598) < 1e-9


def test_signed_separation_of_a_gap_and_a_penetration():
    left = _cube(0.0)
    gap = signed_convex_separation(left, _cube(1.1))
    overlap = signed_convex_separation(left, _cube(0.8))
    assert abs(gap["signed_separation_m"] - 0.1) < 1e-6
    assert gap["gap"]
    assert overlap["signed_separation_m"] < 0.0
    assert overlap["penetration"]


def test_negative_gripper_step_can_be_the_closing_direction():
    result = closing_direction([0.0, 0.001, 0.0], [0.0, -0.004, 0.0])
    assert result["closing_sign"] == -1.0
    assert result["direction"][1] < 0.0


def test_can_between_the_pads_requires_both_gaps_and_no_side_offset():
    assert can_between_pads(0.004, 0.006, 0.001, 0.02)["between_pads"]
    assert can_between_pads(0.004, 0.006, 0.05, 0.02)["offset_to_one_side"]


def test_default_ik_tolerances_stay_at_five_millimetres_and_five_degrees():
    assert POSITION_TOLERANCE_M == 0.005
    assert APPROACH_TOLERANCE_DEG == 5.0
    signature = inspect.signature(solve_ik)
    assert signature.parameters["position_tolerance_m"].default == POSITION_TOLERANCE_M
    assert signature.parameters["approach_tolerance_deg"].default == APPROACH_TOLERANCE_DEG


def test_closure_uses_a_fine_step_after_the_first_pad_contact():
    assert closure_step_rad(False) == 0.02
    assert closure_step_rad(True) == 0.005
    assert increment_settled([0.01, 0.004, 0.004, 0.004])
    assert not increment_settled([0.004, 0.006, 0.004])


def test_fixed_pad_contact_continues_until_an_abort_condition():
    safe = one_sided_abort(0.001, 1.0, True, True, True, False, False, True, False)
    stalled = one_sided_abort(0.001, 1.0, False, True, True, False, False, True, False)
    assert not safe["stop"]
    assert stalled["reasons"] == ["moving_gap_stalled"]


def test_bilateral_contact_needs_six_consecutive_steps():
    flags = [{"fixed": True, "moving": True}] * 5 + [{"fixed": True, "moving": False}]
    assert not consecutive_bilateral(flags)["passed"]
    assert consecutive_bilateral([{"fixed": True, "moving": True}] * 6)["passed"]


def test_alignment_samples_include_an_intermediate_pose():
    def position(values):
        return np.array([float(values[0]), 0.0, 0.0])

    def rotation(_values):
        return np.eye(3)

    samples = sample_alignment(np.array([0.0]), np.array([0.01]), position, rotation)
    assert len(samples) > 2
    assert abs(samples[0][0]) < 1e-12
    assert abs(samples[-1][0] - 0.01) < 1e-12


def test_lift_hold_requires_ten_millimetres_and_both_pads():
    assert lift_cleared(0.856, 0.845598, 0.010, True, False)["passed"]
    assert not lift_cleared(0.850, 0.845598, 0.010, True, False)["passed"]
    assert not lift_cleared(0.860, 0.845598, 0.010, False, False)["passed"]
    limits = effective_velocity_limits({"urdf": [10.0], "actuator": [1.5], "live": [1.5]})
    timing = segment_duration_s([0.1], limits, 2.0)
    assert limits == [1.5]
    assert timing["acceleration_rad_s2"] == 2.0
    assert timing["duration_s"] + 1e-9 >= 1.875 * 0.1 / 1.5


def test_one_sided_contact_aborts_on_the_servo_or_the_effort_limit():
    servo = one_sided_abort(0.001, 1.0, True, False, True, False, False, True, True)
    effort = one_sided_abort(0.001, 1.0, True, True, True, True, False, True, False)
    assert "unintended_collision" in servo["reasons"]
    assert "contact_not_on_pad" in servo["reasons"]
    assert effort["reasons"] == ["effort_limit"]


def test_slip_uses_five_millimetres_and_five_degrees():
    still = relative_slip([0.0, 0.0, 0.0], [0.001, 0.0, 0.0], np.eye(3), np.eye(3))
    moved = relative_slip([0.0, 0.0, 0.0], [0.008, 0.0, 0.0], np.eye(3), np.eye(3))
    assert not still["slipped"]
    assert moved["slipped"]


def test_source_and_generated_pad_colliders_are_one_role_and_the_patch_must_be_active():
    rows = [
        {"path": "/World/Robot/gripper_link/collisions/wrist_roll_follower_so101_v1/node_STL_BINARY_", "enabled": True},
        {"path": "/World/Robot/gripper_link/pad_piece_fixed_0", "enabled": True},
        {"path": "/World/Robot/moving_jaw_so101_v1_link/pad_piece_moving_0", "enabled": True},
        {"path": "/World/Robot/gripper_link/collisions/sts3215_03a_v1/node_STL_BINARY_", "enabled": True},
        {"path": "/World/Robot/wrist_link/collisions/wrist_roll_pitch_so101_v2/node_STL_BINARY_", "enabled": True},
        {"path": "/World/Robot/base_link/collisions/base_so101_v2/node_STL_BINARY_", "enabled": False},
    ]
    inventory = collider_inventory(rows)
    assert inventory["one_role_each"]
    assert inventory["duplicate_source_and_pieces"][0]["jaw"] == "fixed"
    assert shape_role(rows[3]["path"]) == "servo_housing"
    assert shape_role(rows[4]["path"]) == "wrist_or_wrist_roll"
    patch = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]])
    assert patch_on_active_surface(patch, patch)["represented"]
    assert not patch_on_active_surface(patch + np.array([0.01, 0.0, 0.0]), patch)["represented"]


def test_aperture_identity_uses_signed_projections_on_one_axis():
    terms = aperture_terms(0.19, 0.10, 0.17, 0.12)
    assert terms["consistent"]
    assert abs(terms["aperture_m"] - 0.09) < 1e-12
    assert abs(terms["can_projected_width_m"] - 0.05) < 1e-12
    assert terms["fixed_side_clearance_m"] > 0.0
    assert terms["moving_side_clearance_m"] > 0.0
    mixed = aperture_terms(0.19, 0.10, 0.17, 0.12)
    mixed["can_projected_width_m"] = 0.0213
    residual = mixed["aperture_m"] - (mixed["can_projected_width_m"] + mixed["fixed_side_clearance_m"] + mixed["moving_side_clearance_m"])
    assert abs(residual) > 0.001
    station = station_scalars([[0.19, 0.0, 0.0], [0.21, 0.0, 0.0]], [[0.08, 0.0, 0.0], [0.10, 0.0, 0.0]], [[0.12, 0.0, 0.0], [0.17, 0.0, 0.0]], [1.0, 0.0, 0.0])
    assert station["consistent"]
    assert abs(station["aperture_m"] - 0.09) < 1e-9


def test_closing_axis_is_the_patch_finite_difference_and_the_frame_is_right_handed():
    axis = patch_closing_axis([0.0, 0.02, 0.0], [0.0, -0.02, 0.0], 0.02)
    assert np.allclose(axis["direction"], [0.0, 1.0, 0.0])
    assert direction_variation_deg([[0.0, 1.0, 0.0], [0.0, 1.0, 0.01]]) < 2.0
    frame = grasp_frame_axes([0.0, 1.0, 0.0], [0.0, 0.2, -1.0])
    close = np.array(frame["u_close"])
    approach = np.array(frame["u_approach"])
    lateral = np.array(frame["u_lateral"])
    assert abs(float(np.dot(close, approach))) < 1e-9
    assert np.allclose(np.cross(close, approach), lateral)
    normals = patch_normals_face([0.0, 1.0, 0.0], [0.0, -1.0, 0.0], close)
    assert normals["face_each_other"]


def test_tcp_error_uses_the_gripper_times_tcp_transform_and_the_full_orientation():
    tcp = np.eye(4)
    tcp[:3, 3] = [0.0, 0.0, 0.1]
    gripper = np.eye(4)
    gripper[:3, 3] = [1.0, 2.0, 3.0]
    live = live_tcp_pose(gripper, tcp)
    assert np.allclose(live[:3, 3], [1.0, 2.0, 3.1])
    turned = np.array(live)
    turned[:3, :3] = _yaw(np.deg2rad(2.0))
    error = tcp_pose_error(turned, live)
    assert error["orientation_error_deg"] == np.degrees(2.0) or abs(error["orientation_error_deg"] - 2.0) < 1e-6
    assert not error["orientation_ok"]
    assert tcp_pose_error(live, live)["orientation_ok"]


def test_four_ik_seeds_stay_inside_the_limits_and_a_saturated_joint_is_rejected():
    limits = [(-1.0, 1.0)] * 6
    seeds = ik_seed_set([0.2, 0.2, 0.8, 0.0, 0.0, 1.2], [0.1, -0.4, 0.3, 0.2, 0.2, 1.2], [-1.0] * 6, [1.0] * 6)
    assert [row["name"] for row in seeds] == ["start_state_v2", "settled_top_1", "opposite_elbow", "wrist_roll_plus_1rad"]
    assert seeds[3]["joints_rad"][4] == 1.0
    assert seeds[2]["joints_rad"][2] < 0.0
    for row in seeds:
        assert all(lower <= value <= upper for value, (lower, upper) in zip(row["joints_rad"][:5], limits, strict=False))
    assert saturated_while_missing(0.025, 1.9, 1.9)
    assert not saturated_while_missing(0.01, 1.9, 1.9)
    assert gravity_settled([0.01] * 12, [0.01] * 12)["settled"]
    assert not gravity_settled([0.01] * 11, [0.01] * 11)["settled"]
    assert not gravity_settled([0.01] * 12, [0.2] * 12)["settled"]


def test_load_threshold_comes_from_the_fresh_controls_and_onset_is_pairwise():
    separated = load_threshold_from_controls([0.0, 1e-6], [0.01, 0.02])
    assert separated["qualified"] and separated["threshold_n_s"] > 1e-6
    overlap = load_threshold_from_controls([0.283], [0.0057])
    assert not overlap["qualified"]
    onset = pairwise_onset_interval(0.004, 0.006)
    assert onset["per_shape_offset_m"] is None
    assert onset["kind"] == "pairwise_contact_onset_interval"


def test_a_fixed_patch_that_cannot_reach_rejects_and_mounts_are_the_nearest_twelve():
    assert fixed_patch_reaches(0.021, 0.0)["reject"]
    assert not fixed_patch_reaches(0.0, 0.0)["reject"]
    mounts = []
    for index in range(20):
        mounts.append({"rejected": False, "mount_id": f"m{index}", "root_position_m": [index * 0.01, 0.0, 0.0], "root_quaternion_wxyz": [1, 0, 0, 0], "yaw_rad": index * 0.01})
    mounts.append({"rejected": True, "mount_id": "near", "root_position_m": [0.0, 0.0, 0.0], "root_quaternion_wxyz": [1, 0, 0, 0], "yaw_rad": 0.0})
    chosen = nearest_accepted_mounts(mounts, [0.0, 0.0, 0.0], 0.0, 12)
    assert len(chosen) == 12
    assert chosen[0]["mount_id"] == "m0"
    assert "near" not in {row["mount_id"] for row in chosen}
    assert lift_without_bilateral()["status"] == "blocked"


def test_complete_jaw_pieces_keep_every_cluster_and_the_surface_distance_is_bidirectional():
    vertices = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.005, 0.005, 0.0002]], dtype=np.float64)
    faces = np.array([[0, 1, 2]])
    pieces = [{"jaw": "fixed", "link": "gripper_link", "role": "inward", "points_m": vertices.tolist(), "faces": [[0, 1, 2]]}]
    # A copied triangle is its own surface. A vertex-only check would still pass; the off-surface sample is the point.
    report = surface_fidelity(vertices, faces, pieces, spacing_m=0.01)
    assert report["source_to_collider_max_m"] < 0.001
    assert report["collider_to_source_max_m"] < 0.001
    offset = vertices + np.array([0.0, 0.0, 0.002])
    shifted = surface_fidelity(offset, faces, pieces, spacing_m=0.01)
    assert shifted["source_to_collider_max_m"] > 0.001
    hidden = surface_fidelity(vertices[:3], faces, [
        {"points_m": [[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0], [0.01, 0.005, 0.01]], "faces": []},
        {"points_m": [[0, 0, 0.004], [0.02, 0, 0.004], [0, 0.02, 0.004], [0.01, 0.005, 0.014]], "faces": []},
    ], spacing_m=0.01)
    assert hidden["exposed_triangle_count"] > 0


def test_a_fixed_gap_above_1mm_cannot_be_closed_and_contact_headers_are_classified():
    assert fixed_gap_blocks_pinch(0.002)
    assert not fixed_gap_blocks_pinch(0.0005)
    same = pinch_at_one_angle(0.0004, 0.0004)
    assert same["passed"] and same["same_gripper_angle"]
    assert not pinch_at_one_angle(0.0004, 0.003)["passed"]
    assert classify_pair_event(0.002, 0.0) == "proximity"
    assert classify_pair_event(-0.0002, 0.0) == "geometric_contact"
    assert classify_pair_event(0.0, 0.01) == "loaded_contact"
    samples = halton_arm_samples(8, [-1, -1, -1, -1, -1], [1, 1, 1, 1, 1], seed=5)
    assert samples["generator"] == "halton" and len(samples["samples"]) == 8
    assert pinch_rank_key(True, True, True, True, True, 0.2) > pinch_rank_key(True, False, True, True, True, 0.9)


def test_roll_does_not_gate_and_only_the_normal_impulse_counts():
    accepted = five_dof_acceptance(0.0003, 0.01, 0.13, True, True, True, 24.95)
    assert accepted["passed"]
    assert accepted["full_orientation_gates"] is False
    rejected = five_dof_acceptance(0.0003, 0.01, 0.13, False, True, True, 0.0)
    assert not rejected["passed"]
    assert compressive_normal_impulse([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]) == 0.0
    assert compressive_normal_impulse([0.0, 0.0, -0.01], [0.0, 0.0, 1.0]) == 0.01
    axis = can_longitudinal_axis([[0, 0, 0], [0, 0, 0.05], [0.001, 0, 0], [0, 0.001, 0.05]])
    assert abs(axis[2]) > 0.9


def test_v8_reconstruction_and_insertion_use_the_measured_tolerances():
    from sensor_sim.scene_gen.grasp_v8 import insertion_fits, reconstruction_label

    assert reconstruction_label(0.0002, 0.02) == "exact_replay"
    assert reconstruction_label(0.002, 0.02) == "reconstructed_diagnostic"
    long_axis = insertion_fits(0.1134, 0.0614, 0.002)
    short_axis = insertion_fits(0.0292, 0.0614, 0.002)
    assert long_axis["fits"] is False
    assert short_axis["fits"] is True
    assert abs(long_axis["required_clearance_m"] - 0.006) < 1e-9


def test_a_point_below_the_table_height_outside_the_polygon_is_not_penetration():
    from sensor_sim.scene_gen.contact_geometry import point_over_polygon, table_pair_state

    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert point_over_polygon([0.5, 0.5], square)
    assert not point_over_polygon([-0.2, 0.5], square)
    assert table_pair_state(0.02, over_support=False, below_support_m=0.05, onset_m=0.002, loaded=False, intersects=False) == "clear"
    assert table_pair_state(0.001, over_support=True, below_support_m=0.0, onset_m=0.002, loaded=False, intersects=False) == "proximity"
    assert table_pair_state(0.01, over_support=True, below_support_m=0.004, onset_m=0.002, loaded=False, intersects=False) == "penetration"
    assert table_pair_state(0.0, over_support=True, below_support_m=0.0, onset_m=0.002, loaded=False, intersects=False) == "geometric_contact"
    assert table_pair_state(0.01, over_support=True, below_support_m=0.0, onset_m=0.002, loaded=True, intersects=False) == "loaded_contact"


def test_exact_surface_distance_keeps_gap_and_tangential_miss_separate():
    from sensor_sim.scene_gen.contact_geometry import (
        aperture_identity,
        axis_agreement,
        closest_point_on_triangle,
        deterministic_arm_samples,
        exposed_normal,
        inner_margin_limits,
        minimum_arm_margin,
        surface_separation,
    )

    square = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]])
    interior, weights = closest_point_on_triangle(np.array([0.25, 0.25, 0.02]), square[0])
    assert np.allclose(interior, [0.25, 0.25, 0.0], atol=1e-4)
    assert abs(weights.sum() - 1.0) < 1e-6
    positive = surface_separation([[0.25, 0.25, 0.02]], [0, 0, -1], square)
    assert abs(positive["euclidean_m"] - 0.02) <= 1e-4
    assert abs(positive["signed_normal_gap_m"] - 0.02) <= 1e-4
    assert positive["tangential_miss_m"] <= 1e-4
    overlap = surface_separation([[0.25, 0.25, -0.01]], [0, 0, -1], square)
    assert overlap["signed_normal_gap_m"] < 0.0
    assert abs(overlap["euclidean_m"] - 0.01) <= 1e-4
    offset = surface_separation([[0.25, 0.25, 0.02], [0.4, 0.4, 0.02]], [0, 0, -1], square)
    assert offset["euclidean_m"] <= 0.02 + 1e-4
    curved = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.001], [0.0, 0.02, 0.001]])
    query = np.array([0.004, 0.004, 0.01])
    point, weights = closest_point_on_triangle(query, curved)
    edge = np.cross(curved[1] - curved[0], curved[2] - curved[0])
    edge = edge / np.linalg.norm(edge)
    plane = abs(float(np.dot(query - curved[0], edge)))
    assert abs(float(np.linalg.norm(point - query)) - plane) <= 1e-4
    assert np.all(weights >= -1e-6)
    crossing = closest_point_on_triangle(np.array([0.2, 0.2, 0.0]), np.array([[0.0, 0.0, -0.1], [0.4, 0.0, 0.1], [0.2, 0.3, 0.0]]))[0]
    assert abs(crossing[2]) <= 0.1
    normal = exposed_normal(square, toward=[0, 0, 1])
    assert normal["consistent"] and abs(normal["normal"][2] - 1.0) < 1e-6
    low, high = inner_margin_limits([-1, -1, -1, -1, -1], [1, 1, 1, 1, 1])
    assert np.allclose(low, -0.8) and np.allclose(high, 0.8)
    draw = deterministic_arm_samples(4096, low, high, seed=5)
    assert draw["count"] == 4096 and draw["generator"] == "sobol"
    again = deterministic_arm_samples(4096, low, high, seed=5)
    assert np.allclose(draw["samples"], again["samples"])
    assert minimum_arm_margin([0.0, 0.0, 0.0, 0.0, 0.0], [-1] * 5, [1] * 5) == 0.5
    assert axis_agreement([0, 0, 1], [0, 0.01, 1])["angle_deg"] < 1.0
    identity = aperture_identity(0.06, 0.05, 0.004, 0.006)
    assert identity["consistent"] and abs(identity["residual_m"]) <= 1e-9


def _yaw(angle: float) -> np.ndarray:
    cosine, sine = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _cube(origin: float) -> np.ndarray:
    corners = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    corners[:, 0] += origin
    return corners
