"""Jaw cluster fidelity and the contact-event decoder."""

from sensor_sim.scene_gen.contact_events import decode_contact_header
from sensor_sim.scene_gen.jaw_collision import PAD_DEVIATION_M, concave_channel_variant, jaw_variants
from sensor_sim.scene_gen.robot_kinematics import load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH, gripper_command


def test_local_clusters_keep_a_channel_that_one_hull_fills():
    result = concave_channel_variant()
    assert result["channel_preserved"]
    assert result["cluster_max_deviation_m"] <= PAD_DEVIATION_M
    assert result["single_hull_max_deviation_m"] > PAD_DEVIATION_M


def test_real_jaw_clusters_keep_the_gap_open():
    model = load_urdf(URDF_PATH)
    result = jaw_variants(model, gripper_command(model)["command_rad"])
    assert result["gap"]["gap_open"]
    assert result["accepted"]
    assert result["jaws"]["fixed"]["pad_deviation_max_m"] <= PAD_DEVIATION_M
    assert result["jaws"]["moving"]["pad_deviation_max_m"] <= PAD_DEVIATION_M
    assert result["jaws"]["fixed"]["pad_face_count"] > 0
    assert result["jaws"]["moving"]["pad_face_count"] > 0


class _Header:
    def __init__(self):
        self.type = 0
        self.actor0 = 1
        self.actor1 = 2
        self.collider0 = 3
        self.collider1 = 4


def test_decoder_names_the_validator_collider_fields():
    event = decode_contact_header(_Header(), {"CONTACT_FOUND": 0})
    assert event["type_name"] == "CONTACT_FOUND"
    assert event["collider0"] == "3"
    assert event["actor1"] == "2"
