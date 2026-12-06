"""Policy-arrival median, packet, CPU-only stars, and the vertical Pending label."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.policy.policy_arrival import (
    ASIDE,
    CPU_ONLY,
    METHODS,
    WrongDevice,
    assemble_packet,
    draw_arrival_chart,
    median_arrival,
    method_by_name,
    method_record,
    optimized_value,
    stokes_xml_with_reuse,
    placeholder_panels,
    run_frames,
    scene_report,
)
from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS
from sensor_sim.scene_gen.robot_kinematics import CONTROLLED_JOINTS


def _frames(device: str) -> list[dict]:
    rows = []
    for index in range(1, 9):
        rows.append(
            {
                "frame_index": index,
                "status": "ok",
                "device": device,
                "arrival_seconds": 100.0 if index == 1 else 2.0,
            }
        )
    return rows


def _report(scene: str, mitsuba_optimized: float | None) -> dict:
    methods = []
    for spec in METHODS:
        measured = mitsuba_optimized if spec.name == "mitsuba_stokes" else None
        methods.append(
            method_record(
                spec,
                _frames(spec.expected_device),
                scene=scene,
                optimized=optimized_value(scene, spec.name, measured),
                device=spec.expected_device,
            )
        )
    return scene_report(scene, methods)


def test_every_method_records_needs_and_process():
    report = _report("kitchen1", None)
    assert [row["method"] for row in report["methods"]] == [spec.name for spec in METHODS]
    for row in report["methods"]:
        assert row["needs"]
        assert row["process"]
        assert row["original"]["median_policy_arrival_seconds"] == 2.0


def test_median_uses_frames_2_through_8():
    frames = _frames("optix")
    frames.append({"frame_index": 2, "status": "incomplete", "device": "optix", "arrival_seconds": 50.0})
    assert median_arrival(frames) == 2.0


def test_cpu_only_methods_are_the_four_numpy_sensors():
    assert CPU_ONLY == ("events", "temporal_rgb", "imu", "itof")
    for name in CPU_ONLY:
        assert method_by_name(name).tick_label() == f"{name}*"
        assert method_by_name(name).gpu_accelerated is False
    assert method_by_name("rgb").tick_label() == "rgb"


def test_gpu_method_on_cpu_raises_and_leaves_no_median():
    spec = method_by_name("spad")
    with pytest.raises(WrongDevice) as raised:
        run_frames(spec, [{"frame_index": 2, "status": "ok", "device": "cpu", "arrival_seconds": 3.0}])
    assert "event=wrong_device method=spad expected=cuda actual=cpu" in str(raised.value)
    record = method_record(spec, [], scene="kitchen1", optimized="pending", device="cpu")
    assert "median_policy_arrival_seconds" not in record["original"]


def test_cpu_only_method_keeps_a_cpu_time():
    spec = method_by_name("events")
    _accepted, median = run_frames(spec, _frames("cpu"))
    assert median == 2.0


def test_graph_replay_is_the_only_numeric_optimized_slot():
    assert optimized_value("kitchen_full_33", "mitsuba_stokes", 0.4) == 0.4
    assert optimized_value("kitchen1", "mitsuba_stokes", 0.4) == 0.4
    assert optimized_value("kitchen1", "mitsuba_stokes", None) == "pending"
    assert optimized_value("kitchen_full_33", "rgb", 0.4) == "pending"


def test_stokes_xml_reuse_flag_is_added_once():
    source = (
        '<integrator type="stokes"><integrator type="path">'
        '<integer name="max_depth" value="5" /></integrator></integrator>'
    )
    patched = stokes_xml_with_reuse(source)
    assert patched.count('name="reuse_graph"') == 1
    assert "<integrator type=\"path\">" in patched


def test_packet_holds_the_measurement_with_the_regular_arrays():
    measurement = np.zeros((4, 5, 3), dtype=np.uint8)
    packet = assemble_packet(
        measurement=measurement,
        measurement_key="observation.images.rgb",
        room_rgb=measurement,
        joints=np.asarray([INITIAL_JOINTS[name] for name in CONTROLLED_JOINTS], dtype=np.float32),
        panels=placeholder_panels(),
    )
    images = packet["observation"]["images"]
    assert "observation.images.rgb" in images
    assert "observation.images.room" in images
    assert packet["observation"]["state"].shape == (6,)
    assert packet["release_skew_s"] == 0.0
    assert packet["polarization_in_batch"] is False
    assert set(packet["regular_keys"]) == {"observation.images.room", "observation.state"}


def test_chart_stars_cpu_methods_and_draws_pending_vertically():
    kitchen1 = draw_arrival_chart(_report("kitchen1", None))
    labels = [tick.get_text() for tick in kitchen1.axes[0].get_xticklabels()]
    assert "events*" in labels
    assert "temporal_rgb*" in labels
    assert "imu*" in labels
    assert "itof*" in labels
    assert "rgb" in labels
    assert kitchen1.axes[0].get_xlabel() == ASIDE
    pending = [text for text in kitchen1.axes[0].texts if text.get_text() == "Pending"]
    assert len(pending) == len(METHODS)
    assert {text.get_rotation() for text in pending} == {90}
    assert all(patch.get_height() > 0 for patch in kitchen1.axes[0].patches)

    full = draw_arrival_chart(_report("kitchen_full_33", 0.4))
    pending_full = [text for text in full.axes[0].texts if text.get_text() == "Pending"]
    assert len(pending_full) == len(METHODS) - 1
    assert {text.get_rotation() for text in pending_full} == {90}
    assert 0.4 in {round(patch.get_height(), 6) for patch in full.axes[0].patches}

    labeled = _report("kitchen1", None)
    labeled["samples_per_pixel"] = 32
    titled = draw_arrival_chart(labeled)
    assert titled.axes[0].get_title().endswith(", 32 samples per pixel")
    labeled["resolution"] = "512x512"
    labeled["denoise"] = True
    denoised = draw_arrival_chart(labeled)
    assert denoised.axes[0].get_title().endswith(", 512x512, denoised, 32 samples per pixel")


def test_kitchen1_rgb_smoke_reaches_the_observation_on_optix(tmp_path: Path):
    """One frame, one sample. Checks the device and the packet, not the 8-frame median."""
    from sensor_sim.paths import repo_path
    root = repo_path()
    completed = subprocess.run(
        [
            str(root / ".venv/bin/python"),
            str(root / "scripts/archive/qualification/time_policy_arrival.py"),
            "--scene",
            "kitchen1",
            "--method",
            "rgb",
            "--frames",
            "1",
            "--max-samples",
            "1",
            "--timeout",
            "600",
            "--out",
            str(tmp_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    line = next(item for item in completed.stdout.splitlines() if item.startswith("event=policy_arrival"))
    for field in (
        "scene=kitchen1",
        "method=rgb",
        "device=optix",
        "render_seconds=",
        "emulate_seconds=",
        "pack_seconds=",
        "measurement_key=observation.images.rgb",
        "regular_keys=observation.images.room,observation.state",
        "release_skew_s=0.0",
        "polarization_in_batch=0",
    ):
        assert field in line, line
    report = json.loads((tmp_path / "kitchen1" / "timing.json").read_text(encoding="utf-8"))
    rgb = report["methods"][0]
    assert rgb["needs"]
    assert rgb["process"]
    assert rgb["gpu_accelerated"] is True
    assert rgb["device"] == "optix"
