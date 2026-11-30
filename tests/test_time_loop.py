"""The eight-frame loop writes the composite and stops before a later spp."""

import numpy as np

from sensor_sim.policy.step_log import StepLog, unfinished
from sensor_sim.policy.time_loop import SPP_LADDER, median_observation_seconds, run_frames
from sensor_sim.scene_gen.metric_audit import CHANNEL_NAMES
from sensor_sim.scene_gen.robot_kinematics import parse_urdf
from tests.test_pose_snapshot import URDF


def _stokes() -> np.ndarray:
    image = np.zeros((8, 8, 15), dtype=np.float32)
    index = {name: position for position, name in enumerate(CHANNEL_NAMES)}
    for band, value in zip("RGB", (0.2, 0.3, 0.4), strict=True):
        image[:, :, index[f"S0.{band}"]] = value
        image[:, :, index[f"S1.{band}"]] = 0.05
        image[:, :, index[f"S3.{band}"]] = -0.01
    return image


def test_loop_writes_seven_panel_frames_and_median(tmp_path, monkeypatch):
    monkeypatch.setattr("sensor_sim.policy.time_loop.apply_snapshot", lambda scene, snapshot: {"usd_reread": False, "ply_rewritten": False})
    monkeypatch.setattr("sensor_sim.policy.time_loop.render_wrist", lambda *args, **kwargs: _stokes())
    monkeypatch.setattr("sensor_sim.policy.time_loop.gpu_used_mib", lambda: 128)
    monkeypatch.setattr("sensor_sim.policy.mitsuba_step.ensure_dynamic", lambda scene, names: None)

    def _write(frames, path, fps=2):
        path.write_bytes(b"mp4")

    monkeypatch.setattr("sensor_sim.policy.polarization_video.write_mp4", _write)
    log = StepLog(tmp_path, "loop-1")
    log.start("run_start")
    log.end("run_start", status="succeeded", reason="ok", duration_ms=0.0)
    report = run_frames(
        log=log,
        model=parse_urdf(URDF),
        scene={},
        spp=16,
        seed=7,
        room_rgb=lambda frame_index: np.zeros((6, 6, 3), dtype=np.uint8),
        physics_step=lambda frame_index: frame_index,
        link_names=["gripper_link"],
    )
    assert report["median_observation_seconds"] is not None
    assert len(list((tmp_path / "frames").iterdir())) == 8
    composite = tmp_path / "frames" / "8" / "composite.png"
    assert composite.is_file()
    assert (tmp_path / "wrist_room_polarization.mp4").is_file()
    assert unfinished(log.rows) == []
    assert SPP_LADDER[0] == 16
    saved = median_observation_seconds(report["frames"])
    assert saved == report["median_observation_seconds"]
