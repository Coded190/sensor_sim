"""CPU checks for the place_t gates. The kitchen1 still is skipped when the blend is absent."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.policy.franka_placement import (
    REACH_M,
    ROOMS,
    fingertip_z,
    forced_unreachable,
    load_panda,
    lock_wrist_pitch,
    mark_in_central_band,
    measure_mesh,
    project_mark,
    resolve_blends,
    synthetic_room,
    wrist_camera_world,
    wrist_offset,
)
from sensor_sim.policy.gpu_wait import choose_gpu, parse_nvidia_smi, plan_slots, wait_for_gpu
from sensor_sim.policy.place_t_log import EVAL_KEYS, event_line, missing_keys
from sensor_sim.policy.rss_frames import drop_fullres, write_fullres

ROOT = Path(__file__).resolve().parents[1]


def test_fingertip_and_wrist_translation():
    model = load_panda()
    tip = fingertip_z(model)
    assert tip > 0.0584
    wrist = wrist_offset(tip)
    assert wrist["translation_m"][2] == pytest.approx(tip - 0.05)
    assert wrist["translation_m"][0] == 0.0
    assert wrist["translation_m"][1] == 0.0
    assert wrist["parent"] == "panda_hand"


def test_mark_on_the_optical_axis_is_the_center_pixel():
    camera = wrist_camera_world(np.eye(4), np.zeros(3), 0.0)
    pixel = project_mark(camera, np.array([0.0, 0.0, 1.0]), 512, 512, 77.3)
    assert pixel[0] == pytest.approx(256.0, abs=0.5)
    assert pixel[1] == pytest.approx(256.0, abs=0.5)


def test_pitch_steps_until_the_mark_is_in_the_central_band():
    locked = lock_wrist_pitch(np.eye(4), np.zeros(3), 0.0, np.array([0.8, 0.0, 1.0]))
    assert locked["status"] == "locked"
    assert mark_in_central_band(tuple(locked["pixel"]), 512, 512)


def test_synthetic_room_is_inside_reach_and_two_meter_mark_is_not():
    model = load_panda()
    vertices, faces = synthetic_room()
    placed = measure_mesh(model, vertices, faces)
    assert placed["reason"] == ""
    assert placed["distance_m"] <= REACH_M
    assert placed["status"] == "measured_pending_review"
    hand_error = _hand_error(model, placed)
    assert hand_error < 0.02
    from sensor_sim.policy.franka_placement import save_topdown, support_surfaces

    surfaces = support_surfaces(vertices, faces)
    figure = save_topdown(
        Path("reports/rss_place_t/synthetic/topdown.png"),
        surfaces["support"]["centroids"],
        placed["base_position_m"][:2],
        placed["goal_position_m"][:2],
    )
    assert figure.is_file() and figure.stat().st_size > 1000
    assert figure.read_bytes().startswith(b"\x89PNG")
    missed = forced_unreachable(model)
    assert missed["reason"] == "unreachable"
    assert missed["status"] == "unset"


def _hand_error(model, placed) -> float:
    from sensor_sim.policy.franka_placement import PANDA_JOINTS, base_matrix, link_transforms_ready

    joints = {name: value for name, value in zip(PANDA_JOINTS, placed["joints_rad"], strict=True)}
    base = base_matrix(placed["base_position_m"], placed["base_yaw_rad"])
    hand = link_transforms_ready(model, joints, base)["panda_hand"]
    target = np.asarray(placed["goal_position_m"]) + np.array([0.0, 0.0, 0.10])
    position = float(np.linalg.norm(hand[:3, 3] - target))
    approach = float(np.dot(hand[:3, 2], np.array([0.0, 0.0, -1.0])))
    assert approach > 0.98
    return position


def test_gpu_parser_uses_the_freest_gpu_that_meets_the_budget():
    text = "0, 4000, 60000, 97887\n1, 80000, 17887, 97887\n"
    rows = parse_nvidia_smi(text)
    chosen = choose_gpu(rows, 24576)
    assert chosen is not None
    assert chosen["index"] == 1
    assert choose_gpu(rows, 90000) is None
    polls = {"count": 0}

    def query():
        polls["count"] += 1
        if polls["count"] == 1:
            return parse_nvidia_smi("0, 1000, 90000, 97887\n")
        return parse_nvidia_smi("0, 1000, 90000, 97887\n1, 30000, 60000, 97887\n")

    chosen = wait_for_gpu(24576, poll_s=0.0, query=query, sleep=lambda _seconds: None, max_polls=3)
    assert chosen["index"] == 1
    assert polls["count"] == 2


def test_one_free_slot_starts_one_run_and_a_second_waits_for_more_memory():
    tight = parse_nvidia_smi("0, 10000, 80000, 97887\n1, 1000, 90000, 97887\n")
    one = plan_slots(tight, 8192, running=0, max_runs=2)
    assert [slot["index"] for slot in one] == [0]
    wider = parse_nvidia_smi("0, 20000, 70000, 97887\n1, 1000, 90000, 97887\n")
    two = plan_slots(wider, 8192, running=0, max_runs=2)
    assert [slot["index"] for slot in two] == [0, 0]
    both = parse_nvidia_smi("0, 10000, 80000, 97887\n1, 9000, 80000, 97887\n")
    split = plan_slots(both, 8192, running=0, max_runs=2)
    assert [slot["index"] for slot in split] == [0, 1]
    assert plan_slots(wider, 8192, running=2, max_runs=2) == []
    short = parse_nvidia_smi("0, 4000, 90000, 97887\n")
    assert plan_slots(short, 8192, running=1, max_runs=2) == []


def test_drop_fullres_keeps_kitchen1_frames_2_through_8(tmp_path: Path):
    kitchen = tmp_path / "kitchen1"
    dining = tmp_path / "diningroom"
    for room in (kitchen, dining):
        for index in range(1, 11):
            write_fullres(room, index, np.zeros((2, 2), dtype=np.float32))
    drop_fullres(kitchen, "kitchen1")
    drop_fullres(dining, "diningroom")
    kept = sorted(path.name for path in (kitchen / "fullres").glob("frame_*.npy"))
    assert kept == [f"frame_{index:04d}.npy" for index in range(2, 9)]
    assert list((dining / "fullres").glob("frame_*.npy")) == []


def test_training_copy_downsamples_when_mitsuba_imports(tmp_path: Path):
    pytest.importorskip("mitsuba")
    from sensor_sim.policy.rss_frames import commit_training_copy

    frame = np.ones((512, 512, 3), dtype=np.float32)
    path = commit_training_copy(tmp_path / "kitchen1", 2, frame)
    saved = np.load(path)
    assert saved.shape == (128, 128, 3)
    assert saved.dtype == np.float16
    assert saved.nbytes == 128 * 128 * 3 * 2


def test_eval_line_has_the_recorded_keys():
    line = event_line(
        "eval",
        task_id="place_t",
        policy="act",
        scene="kitchen1",
        condition="stokes",
        seed=0,
        spp=32,
        resolution="512x512",
        episode_steps=100,
        control_hz=20,
        state_dim=8,
        goal_position_m=[0.1, 0.2, 0.7],
        goal_yaw_rad=0.3,
        wrist_translation_m=[0.0, 0.0, 0.04],
        wrist_pitch_deg=-20.0,
        gpu=1,
        free_mib_at_start=30000,
        success=0,
        position_error_m=0.01,
        yaw_error_rad=0.02,
        gripper_open=1,
    )
    assert missing_keys(line, EVAL_KEYS) == []
    assert line.startswith("event=eval ")


def test_missing_blends_are_scene_missing():
    found = resolve_blends(ROOT)
    kitchen = ROOT / ROOMS["kitchen1"]
    if kitchen.is_file():
        assert len(found) == 3
    else:
        assert found == []


@pytest.mark.skipif(
    not (ROOT / ROOMS["kitchen1"]).is_file(),
    reason="scene_missing",
)
def test_kitchen1_wrist_still_uses_the_waiter():
    import importlib.util

    script = ROOT / "scripts/archive/policy_helpers/measure_place_t.py"
    spec = importlib.util.spec_from_file_location("measure_place_t", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.kitchen1_still(ROOT / ROOMS["kitchen1"])
    assert "CUDA_VISIBLE_DEVICES" in os.environ
