"""Polarization reaches the observation and stays out of the SmolVLA batch."""

import numpy as np

from sensor_sim.policy.scene_artifacts import TASK
from sensor_sim.policy.smolvla_batch import build_batch


def test_polarization_is_not_in_the_batch():
    panels = {
        "wrist_dolp": np.zeros((4, 5), dtype=np.float32),
        "wrist_aolp": np.zeros((4, 5), dtype=np.float32),
        "wrist_s1": np.ones((4, 5), dtype=np.float32),
        "wrist_s2": np.ones((4, 5), dtype=np.float32),
        "wrist_s3": np.ones((4, 5), dtype=np.float32),
    }
    built = build_batch(
        room_rgb=np.zeros((6, 8, 3), dtype=np.uint8),
        wrist_rgb=np.full((6, 8, 3), 255, dtype=np.uint8),
        joints=np.arange(6, dtype=np.float32),
        panels=panels,
    )
    assert built["polarization_in_batch"] is False
    assert set(built["batch"]) == {
        "observation.images.room",
        "observation.images.wrist",
        "observation.state",
        "task",
    }
    assert built["task"] == TASK
    assert built["polarization_shapes"]["observation.images.wrist_s1"] == [4, 5]
    assert built["batch"]["observation.images.wrist"][0, 0, 0] == 1.0
