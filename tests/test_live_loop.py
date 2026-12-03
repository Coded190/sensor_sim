"""Two control steps write the step log. The warmup is not one of those frames."""

import numpy as np

from sensor_sim.policy.live_loop import CONTROL_DT, clip_joints, run_live
from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, base_matrix
from sensor_sim.policy.step_log import StepLog
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS, load_urdf
from sensor_sim.scene_gen.start_state import URDF_PATH


def test_clip_joints_stays_inside_the_urdf():
    model = load_urdf(URDF_PATH)
    raw = np.array([100.0, -100.0, 0.0, 1.0, 0.2, -0.2])
    clipped = clip_joints(model, raw)
    for name, value in zip(CONTROLLED_JOINTS, clipped, strict=True):
        joint = model.joint(name)
        assert joint.lower <= value <= joint.upper


def test_two_frames_log_replay_and_leave_polarization_out(tmp_path):
    model = load_urdf(URDF_PATH)
    links = model.link_transforms(dict(INITIAL_JOINTS), base_matrix())
    log = StepLog(tmp_path, "live-test")
    calls = {"n": 0}

    def advance(frame_index, pending):
        del frame_index, pending
        calls["n"] += 1
        return {
            "physics_step": calls["n"],
            "joints": dict(INITIAL_JOINTS),
            "link_matrices": links,
            "t_pose": np.eye(4),
            "t_delta_m": 0.01 * calls["n"],
            "n_links_updated": len(links),
        }

    def grab(advanced):
        from sensor_sim.policy.pose_snapshot import build_snapshot_from_links

        observed = dict(advanced)
        observed["frame_index"] = calls["n"]
        observed["snapshot"] = build_snapshot_from_links(
            model,
            advanced["link_matrices"],
            advanced["t_pose"],
            frame_index=calls["n"],
            physics_step=advanced["physics_step"],
            joints=advanced["joints"],
        )
        observed["room_rgb"] = np.zeros((8, 8, 3), dtype=np.uint8)
        observed["wrist_rgb"] = np.zeros((8, 8, 3), dtype=np.uint8)
        return observed

    def render(snapshot, frame_index, frame_dir):
        del snapshot, frame_index
        image = np.zeros((8, 8, 15), dtype=np.float32)
        image[:, :, 3:6] = 0.2
        return image, "replay", 0.01

    def policy(batch, polarization):
        assert "observation.images.wrist_s1" not in batch
        assert polarization
        assert float(batch["observation.images.wrist"].mean()) > 0.5
        chunk = np.zeros((50, 6), dtype=np.float64)
        return {
            "policy_device": "cuda:0",
            "action_chunk": chunk.tolist(),
            "action_normalized0": chunk[0].tolist(),
            "action_unnormalized0": chunk[0].tolist(),
        }

    summary = run_live(
        log=log,
        model=model,
        spp=16,
        advance=advance,
        grab=grab,
        render=render,
        policy=policy,
        command=lambda joints: None,
        gpu_used=lambda: 1000,
        sheet_dir=tmp_path,
        control_window_s=2 * CONTROL_DT,
        control_ceiling_s=45.0,
    )
    assert summary["n_frames"] == 2
    assert summary["reason"] == "control_window"
    text = (tmp_path / "steps.jsonl").read_text(encoding="utf-8")
    assert text.count('"event": "control_step"') == 2
    assert '"graph": "replay"' in text
    assert '"polarization_in_batch": false' in text
    assert '"event": "run_stop"' in text
    assert (tmp_path / "frames" / "1" / "sheet.png").is_file()
