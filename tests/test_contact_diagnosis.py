"""Stage 2 accounting, differential interpretation, and lift rules."""

from sensor_sim.scene_gen.contact_diagnosis import (
    bilateral_duration,
    can_drop_landed,
    contact_on_pad,
    event_accounting,
    interpret_differential,
    lift_result,
)


def test_empty_decoded_list_is_not_a_silent_callback():
    counts = event_accounting(invocations=4, raw_count=4, decoded_count=0)
    assert counts["callback_was_invoked"]
    assert counts["raw_events_present"]
    assert not counts["decoded_events_present"]


def test_imported_failure_with_a_passing_primitive_names_the_mesh():
    result = interpret_differential(True, False, True, 1, 1)
    assert result["layer"] == "imported_mesh_cooking_or_transform"


def test_both_links_failing_names_the_rigid_body():
    result = interpret_differential(False, False, True, 0, 0)
    assert result["layer"] == "link_rigid_body_or_report"


def test_raw_events_without_decoded_events_name_the_decoder():
    result = interpret_differential(True, True, True, 3, 0)
    assert result["layer"] == "decoder_or_filter"


def test_unverified_overlap_does_not_judge_the_report():
    result = interpret_differential(None, None, False, 0, 0)
    assert result["reason"] == "overlap_not_verified"


def test_contact_point_uses_the_one_millimetre_pad_tolerance():
    near = contact_on_pad([0.0, 0.0, 0.0], [[0.0, 0.0, 0.0004]])
    far = contact_on_pad([0.0, 0.0, 0.0], [[0.0, 0.0, 0.002]])
    assert near["within_tolerance"]
    assert not far["within_tolerance"]


def test_bilateral_duration_requires_shared_steps():
    result = bilateral_duration([1, 2, 3, 4, 5, 6, 7], [3, 4, 5, 6, 7, 8], 1.0 / 120.0)
    assert result["duration_s"] == 5 / 120.0
    assert not result["passed"]
    held = bilateral_duration(list(range(10)), list(range(10)), 1.0 / 120.0)
    assert held["passed"]


def test_lift_success_requires_a_held_clearance():
    assert lift_result(True, True, False, False, False)["status"] == "passed"
    assert lift_result(True, True, True, False, False)["reason"] == "can_slipped"
    assert lift_result(False, True, False, False, False)["reason"] == "can_did_not_clear_table"


def test_can_drop_detects_falling_through_the_table():
    landed = can_drop_landed(0.88, 0.860, 0.845598, 0.0146, 0.01)
    through = can_drop_landed(0.88, 0.80, 0.845598, 0.0146, 0.2)
    assert landed["settled"]
    assert through["fell_through"]
