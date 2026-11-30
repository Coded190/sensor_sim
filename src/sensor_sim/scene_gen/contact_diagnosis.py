"""Rules for the Stage 2 contact diagnosis and the simulated lift.

These functions do not start Isaac. They classify measurements that a
runtime fixture has already recorded.
"""

from __future__ import annotations

import numpy as np

PAD_SURFACE_TOLERANCE_M = 0.001
BILATERAL_DURATION_S = 0.05
LIFT_CLEARANCE_M = 0.010
LIFT_HOLD_S = 1.0
SECOND_LIFT_M = 0.015
SECOND_HOLD_S = 2.0


def event_accounting(invocations: int, raw_count: int, decoded_count: int) -> dict:
    """Keep the three counters distinct.

    An empty decoded list does not mean the callback was silent.
    """
    return {
        "callback_invocations": int(invocations),
        "raw_event_count": int(raw_count),
        "decoded_event_count": int(decoded_count),
        "callback_was_invoked": bool(invocations > 0),
        "raw_events_present": bool(raw_count > 0),
        "decoded_events_present": bool(decoded_count > 0),
    }


def interpret_differential(primitive_passed: bool | None, imported_passed: bool | None, overlap_verified: bool, raw_count: int, decoded_count: int) -> dict:
    """Name the layer the primitive-versus-imported pair supports."""
    if not overlap_verified:
        return {"status": "blocked", "reason": "overlap_not_verified", "layer": "probe_placement"}
    if raw_count > 0 and decoded_count == 0:
        return {"status": "failed", "reason": "raw_events_not_decoded", "layer": "decoder_or_filter"}
    if primitive_passed is True and imported_passed is False:
        return {"status": "failed", "reason": "imported_shape_failed", "layer": "imported_mesh_cooking_or_transform"}
    if primitive_passed is False and imported_passed is False:
        return {"status": "failed", "reason": "link_contact_failed", "layer": "link_rigid_body_or_report"}
    if primitive_passed is True and imported_passed is True:
        return {"status": "passed", "reason": "both_colliders_reported", "layer": "none"}
    return {"status": "partial", "reason": "pair_incomplete", "layer": "not_measured"}


def contact_on_pad(point_m, surface_points_m, tolerance_m: float = PAD_SURFACE_TOLERANCE_M) -> dict:
    """Distance from a reported contact to the nearest intended pad sample."""
    point = np.asarray(point_m, dtype=np.float64)
    cloud = np.asarray(surface_points_m, dtype=np.float64).reshape(-1, 3)
    if cloud.size == 0:
        return {"distance_m": None, "within_tolerance": False, "tolerance_m": tolerance_m}
    distance = float(np.linalg.norm(cloud - point, axis=1).min())
    return {"distance_m": distance, "within_tolerance": bool(distance <= tolerance_m), "tolerance_m": tolerance_m}


def bilateral_duration(fixed_steps: list[int], moving_steps: list[int], timestep_s: float) -> dict:
    """Time during which both pad links have a contact sample on the same step."""
    shared = sorted(set(fixed_steps) & set(moving_steps))
    duration = len(shared) * float(timestep_s)
    return {
        "shared_steps": shared,
        "duration_s": duration,
        "required_s": BILATERAL_DURATION_S,
        "passed": bool(duration + 1e-12 >= BILATERAL_DURATION_S),
    }


def lift_result(cleared_table: bool, held: bool, slipped: bool, unintended_contact: bool, limit_exceeded: bool) -> dict:
    """A simulated hold is a success only when the can stays grasped above the table."""
    if not cleared_table or not held or slipped or unintended_contact or limit_exceeded:
        reason = "not_attempted"
        if slipped:
            reason = "can_slipped"
        elif unintended_contact:
            reason = "unintended_contact"
        elif limit_exceeded:
            reason = "motion_limit"
        elif not cleared_table:
            reason = "can_did_not_clear_table"
        elif not held:
            reason = "grasp_not_held"
        return {"status": "failed", "reason": reason, "simulation_result": True}
    return {"status": "passed", "reason": "can_held_above_table", "simulation_result": True}


def can_drop_landed(start_z_m: float, final_z_m: float, support_z_m: float, half_height_m: float, velocity_m_s: float) -> dict:
    """The can rests on the support instead of falling through it."""
    expected = support_z_m + half_height_m
    error = abs(final_z_m - expected)
    fell = final_z_m < support_z_m - 0.002
    return {
        "start_z_m": start_z_m,
        "final_z_m": final_z_m,
        "expected_rest_z_m": expected,
        "height_error_m": error,
        "fell_through": bool(fell),
        "settled": bool(velocity_m_s < 0.05 and error < 0.01 and not fell),
    }
