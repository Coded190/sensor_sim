"""Timing profile: span recorder, per-sensor clocks, policies, budget math, report (CPU only)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from sensor_sim.config import ExperimentConfig
from sensor_sim.envs.timing import CONTROL_HZ, POLICY_BUDGET_S
from sensor_sim.utils.profiler import (
    Profiler,
    collapsed_from_records,
    read_collapsed,
    set_profiler,
    span,
    write_collapsed,
)


def test_spans_nest_and_collapse_to_self_time(tmp_path):
    profiler = Profiler(cuda_sync=False, nvtx=False, record_function=False)
    set_profiler(profiler)
    try:
        with span("a"):
            time.sleep(0.01)
            with span("b", "c"):
                time.sleep(0.02)
        with span("a"):
            pass
    finally:
        set_profiler(None)
    stacks = {tuple(record.stack) for record in profiler.records}
    assert stacks == {("a",), ("a", "b", "c")}
    lines = collapsed_from_records(profiler.records)
    assert lines["a;b;c"] == pytest.approx(20_000, rel=0.5)
    assert lines["a"] == pytest.approx(10_000, rel=0.5)
    summary = profiler.summary()
    assert summary["a"]["count"] == 2
    written = profiler.write(tmp_path)
    assert read_collapsed(written["collapsed"]).keys() == lines.keys()
    assert json.loads(written["spans"].read_text())["spans"][0]["stack"][0] == "a"


def test_span_is_a_shared_noop_without_a_profiler():
    set_profiler(None)
    assert span("x") is span("y")


def test_collapsed_round_trip_keeps_spaces_in_frames(tmp_path):
    path = write_collapsed({"f (a.py:1);g (b.py:2)": 12.0, "f (a.py:1)": 3.0}, tmp_path / "x.collapsed")
    assert read_collapsed(path) == {"f (a.py:1);g (b.py:2)": 12.0, "f (a.py:1)": 3.0}


def test_job_frames_maps_every_grab_job():
    from sensor_sim.sensors.measurements import grab_jobs, job_frames

    packet = {"hand_pose": np.eye(4)}
    names = [job[0] for job in grab_jobs(packet, spp=32, versions=("approximate", "physical"))]
    frames = {name: job_frames(name) for name in names}
    assert frames["stereo_left"] == ("physical", "stereo", "render_left")
    assert frames["approximate_stereo_right"] == ("approximate", "stereo", "render_right")
    assert frames["rgb"] == ("physical", "rgb", "render")
    assert frames["approximate_rgb"] == ("approximate", "rgb", "render")
    # iToF and approximate polarization read the RGB render; they have no render job of their own.
    assert "itof" not in frames and "approximate_itof" not in frames and "approximate_polarization" not in frames
    assert frames["events"] == ("physical", "events", "render")


def _session():
    sys.path.insert(0, str(Path(__file__).parent))
    from test_closed_loop import _gradient_film, _stream_session

    film, distance = _gradient_film()
    return _stream_session(film, distance)


def test_measure_pair_reports_encode_seconds_per_sensor():
    from sensor_sim.eval.profile import sensor_times
    from sensor_sim.sim.fake import FakeFrankaEnv

    pair = _session().measure_pair(FakeFrankaEnv().packet())
    for version in ("approximate", "physical"):
        clock = pair["encode_seconds"][version]
        assert {"polarization", "itof", "events", "imu", "stereo", "pack"} <= set(clock)
    # The legacy clocks are unchanged: render sums exclude the encode keys.
    assert pair["render_seconds"] == pytest.approx(
        sum(v for k, v in pair["sensor_seconds"].items() if not k.startswith("approximate_") and k != "imu")
    )
    times = sensor_times(pair)
    assert set(times) == {"approximate", "physical"}
    assert times["physical"]["stereo"] >= pair["sensor_seconds"]["stereo_left"]
    assert times["physical"]["imu"] == pytest.approx(pair["encode_seconds"]["physical"]["imu"])


def test_diffusion_runs_eight_denoise_steps_and_is_registered():
    from sensor_sim.envs.timing import action_steps_for_policy, net_forwards_per_chunk
    from sensor_sim.policies.base import OBS_IMAGE, OBS_STATE
    from sensor_sim.policies.factory import make_policy

    assert net_forwards_per_chunk("diffusion") == 8
    assert action_steps_for_policy("diffusion") == 8
    policy = make_policy("diffusion", condition="s0_rgb").eval()
    batch = {f"{OBS_IMAGE}.rgb": torch.rand(1, 3, 128, 128), OBS_STATE: torch.rand(1, 8)}
    profiler = Profiler(cuda_sync=False, nvtx=False, record_function=False)
    set_profiler(profiler)
    try:
        chunk = policy.predict_action_chunk(batch)
    finally:
        set_profiler(None)
    assert chunk.shape == (1, 8, 5)
    steps = [record for record in profiler.records if record.stack[0] == "denoise_step"]
    assert len(steps) == 8
    assert sum(1 for record in profiler.records if record.stack == ("encode_obs",)) == 1


FAKE_WORKER = """
import json, sys, time
import numpy as np
print("noise before the ready line")
print(json.dumps({"status": "ready", "device": "cpu", "chunk_size": 50}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    if request.get("cmd") == "close":
        break
    blob = np.load(request["path"])
    assert blob["cam_wrist"].shape == (3, 128, 128) and blob["state"].shape == (8,)
    time.sleep(0.01)
    chunk = np.tile(np.arange(5, dtype=np.float32), (50, 1)).tolist()
    print(json.dumps({"status": "ok", "action_chunk": chunk, "preprocess_s": 0.001,
                      "forward_s": 0.005, "postprocess_s": 0.001}), flush=True)
"""


def test_smolvla_client_talks_to_a_worker_and_splits_ipc(tmp_path, monkeypatch):
    from sensor_sim.policies.factory import make_policy
    from sensor_sim.policies.smolvla import modeling_smolvla
    from sensor_sim.policies.smolvla.modeling_smolvla import WRIST

    worker = tmp_path / "worker.py"
    worker.write_text(FAKE_WORKER, encoding="utf-8")
    monkeypatch.setattr(modeling_smolvla, "WORKER", worker)
    monkeypatch.setenv("SENSOR_SIM_LEROBOT_PYTHON", sys.executable)
    policy = make_policy("smolvla")
    assert policy.in_process is False
    batch = {WRIST: torch.rand(1, 3, 128, 128), "observation.state": torch.rand(1, 8)}
    profiler = Profiler(cuda_sync=False, nvtx=False, record_function=False)
    set_profiler(profiler)
    try:
        chunk = policy.predict_action_chunk(batch)
    finally:
        set_profiler(None)
        policy.close()
    assert chunk.shape == (1, 50, 5)
    response = policy.last_response
    assert response["wait_s"] >= response["forward_s"]
    assert response["ipc_s"] == pytest.approx(response["wait_s"] - 0.007, abs=1e-6)
    stacks = {record.stack for record in profiler.records}
    assert ("worker_roundtrip", "worker", "forward") in stacks
    with pytest.raises(NotImplementedError):
        policy(batch)


def test_gap_table_compares_sense_plus_inference_with_the_chunk():
    from sensor_sim.eval.profile_report import budgets, gap_table

    sensors = {
        "physical": {"stack": {"median_s": 1.0}},
        "approximate": {"stack": {"median_s": 0.1}, "rgb": {"median_s": 0.02}},
    }
    forwards = {
        "act": {
            "physical": {"forward_s": {"median_s": 0.01}, "observation_batch_s": {"median_s": 0.002}},
            "approximate": {"forward_s": {"median_s": 0.01}, "observation_batch_s": {"median_s": 0.002}},
        }
    }
    rows = gap_table(sensors, forwards, ("act",))
    physical = rows["act"]["physical"]
    assert physical["sync_stall_s"] == pytest.approx(1.012)
    assert physical["T_chunk_s"] == pytest.approx(8 / CONTROL_HZ)
    assert physical["async_headroom_s"] == pytest.approx(0.4 - 1.012)
    assert physical["fits_chunk"] == 0
    assert rows["act"]["approximate"]["fits_chunk"] == 1
    assert budgets(("act",))["T_fwd_s"] == POLICY_BUDGET_S


def test_profile_phases_and_report_on_the_fake_backend(tmp_path):
    pytest.importorskip("matplotlib")
    from sensor_sim.eval.profile import ProfileOptions, profile_root, run_closed_loop, run_isolated
    from sensor_sim.eval.profile_report import write_profile_report
    from sensor_sim.policies.factory import make_policy
    from sensor_sim.runs import RunLayout
    from sensor_sim.sim.fake import FakeFrankaEnv

    config = ExperimentConfig(scenes=("kitchen1",))
    run = RunLayout(tmp_path / "run")
    policies = [make_policy("act").eval(), make_policy("diffusion").eval()]
    options = ProfileOptions(policies=("act", "diffusion"), sense_every=2, forward_repeats=2, warmup=1, device="cpu")
    out = profile_root(run) / "spans"
    env = FakeFrankaEnv()
    isolated = run_isolated(config, env, _session(), "kitchen1", policies, options, 4, out)
    assert len(isolated["snapshots"]) == 2
    assert len(isolated["snapshots"][0]["forwards"]["diffusion"]["approximate"]) == 2
    assert len(isolated["actions"]) == 4
    closed = run_closed_loop(config, env, _session(), policies[0], "approximate", 3, out)
    assert closed["replans"] and closed["realtime_factor"] > 0
    assert closed["sim_time_s"] == pytest.approx(closed["steps"] * 0.05)
    report = write_profile_report(config, run, "kitchen1", options)
    summary = json.loads((report / "profile_summary.json").read_text())
    assert summary["gaps"]["act"]["physical"]["T_chunk_s"] == pytest.approx(0.4)
    assert "rgb" in summary["sensors"]["approximate"]
    for name in ("sensor_gap.png", "policy_forward.png", "chunk_budget_act.png", "flame_act_physical.png"):
        assert (report / name).is_file(), name
    assert (report / "realtime_timeline_act_approximate.png").is_file()
    assert "Sync stall" in (report / "profile_summary.md").read_text()


def test_resume_skips_phases_whose_output_exists(tmp_path):
    from sensor_sim.eval.profile import ProfileOptions, _done

    finished = tmp_path / "isolated.json"
    assert not _done(ProfileOptions(), finished)
    finished.write_text("{}\n", encoding="utf-8")
    assert _done(ProfileOptions(), finished)
    assert not _done(ProfileOptions(resume=False), finished)
    assert "--fresh" in ProfileOptions(resume=False).to_args()
    assert "--fresh" not in ProfileOptions().to_args()


def test_rgb_integrator_replays_the_inner_path_tracer():
    # AOVIntegrator renders its inner integrator separately; without reuse_graph there,
    # every RGB render re-traces the path kernel.
    from sensor_sim.sensors.mitsuba.backend import rgb_integrator

    reused = rgb_integrator(True)
    assert reused["reuse_graph"] and reused["integrator"]["reuse_graph"]
    plain = rgb_integrator(False)
    assert "reuse_graph" not in plain and "reuse_graph" not in plain["integrator"]


def test_gpu_chart_drops_stages_after_the_last_recorded_kernel(tmp_path):
    pytest.importorskip("matplotlib")
    from sensor_sim.eval.profile_report import chart_gpu_timeline

    stage = "control_step/sense/physical/rgb"
    ms = 1_000_000
    (tmp_path / "stats_nvtx_pushpop_trace.csv").write_text(
        "Start (ns),End (ns),Name\n"
        f"0,{100 * ms},:control_step/sense\n"
        f"0,{100 * ms},:{stage}/render\n"
        f"{2 * ms},{99 * ms},:{stage}/render/mi.render\n"  # nested: counted once
        f"{500 * ms},{600 * ms},:{stage}\n",  # the trace had already stopped
        encoding="utf-8",
    )
    (tmp_path / "stats_cuda_gpu_trace.csv").write_text(
        f"Start (ns),Duration (ns),Name\n{5 * ms},{90 * ms},render\n{110 * ms},{ms},other\n", encoding="utf-8"
    )
    _path, summary = chart_gpu_timeline(tmp_path, tmp_path)
    assert summary["sense/physical/rgb"]["wall_s"] == pytest.approx(0.1)
    assert summary["sense/physical/rgb"]["gpu_utilization"] == pytest.approx(0.9)
