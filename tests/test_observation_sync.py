"""The room RGB and the wrist products leave in one return."""

import numpy as np

from sensor_sim.policy.observation_sync import WRIST_KEYS, release


def _panels() -> dict:
    return {
        "wrist": np.zeros((4, 4, 3), dtype=np.float32),
        "wrist_dolp": np.zeros((4, 4), dtype=np.float32),
        "wrist_aolp": np.zeros((4, 4), dtype=np.float32),
        "wrist_s1": np.zeros((4, 4), dtype=np.float32),
        "wrist_s2": np.ones((4, 4), dtype=np.float32),
        "wrist_s3": np.full((4, 4), 0.2, dtype=np.float32),
    }


def test_release_has_one_snapshot_and_seven_images():
    result = release(
        snapshot_id="frame-02-step-2",
        physics_step=2,
        time_s=2 / 120,
        room_rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        panels=_panels(),
        room_ready_s=1.0,
        wrist_ready_s=1.4,
    )
    observation = result["observation"]
    assert observation["snapshot_id"] == "frame-02-step-2"
    assert set(observation["images"]) == {"observation.images.room", *WRIST_KEYS}
    assert result["release_skew_s"] == 0.0
    assert abs(result["capture_gap_s"] - 0.4) < 1e-9
    assert result["reason"] == "ok"


def test_missing_wrist_returns_no_observation():
    result = release(
        snapshot_id="frame-02-step-2",
        physics_step=2,
        time_s=0.0,
        room_rgb=np.zeros((4, 4, 3), dtype=np.uint8),
        panels=None,
        room_ready_s=1.0,
        wrist_ready_s=None,
    )
    assert result["observation"] is None
    assert result["reason"] == "sync_incomplete"
    assert result["missing"] == "wrist_stokes"
