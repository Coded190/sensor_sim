"""Training logs, the offline probe, eval traces, failure labels and the results table."""

from __future__ import annotations

import csv
import json

import numpy as np
import pytest
import torch

from sensor_sim.config import load_config
from sensor_sim.eval.dataset import dataset_summary
from sensor_sim.eval.results import cell_line, comparisons, flags, write_results
from sensor_sim.eval.stats import wilson_interval
from sensor_sim.eval.trace import EvalTrace, describe
from sensor_sim.policies.encoders.data import POLICY_CHANNELS
from sensor_sim.runs import RunLayout
from sensor_sim.sensors.policy_inputs import LAYOUT_VERSION
from sensor_sim.training.log import TrainLog, read_log
from sensor_sim.training.probe import frame_table, partner_samples, run_probes, variation

TINY = {
    "act": {"dim_model": 32, "n_heads": 4, "dim_feedforward": 64, "n_encoder_layers": 1, "n_vae_encoder_layers": 1},
    "diffusion": {"down_dims": [32, 64], "diffusion_step_embed_dim": 16, "spatial_softmax_num_keypoints": 4},
}


def _demos(folder, episodes: int, steps: int = 18, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    for episode in range(episodes):
        start = rng.uniform(-0.02, 0.02, 3)
        for step in range(steps):
            t = [float(start[0]), float(start[1] + 0.005 * max(0, step - 8)), 0.0]
            rows.append(
                {
                    "episode": episode,
                    "seed": seed + episode,
                    "view_matched": 1,
                    "state": rng.standard_normal(8).tolist(),
                    "action": rng.uniform(-0.01, 0.01, 5).tolist(),
                    "label": rng.uniform(-0.01, 0.01, 5).tolist(),
                    "hand_xyz": [0.0, 0.004 * step, 0.1],
                    "hand_contact_n": float(step >= 8),
                    "t_position": t,
                    "next_t_position": t,
                    "t_yaw": float(start[2]),
                }
            )
    arrays = {}
    for version in ("approximate", "physical"):
        for name, channels in {**POLICY_CHANNELS, "stereo_right": 3}.items():
            arrays[f"{version}_{name}"] = rng.random((len(rows), channels, 128, 128), dtype=np.float32)
        arrays[f"{version}_imu"] = rng.standard_normal((len(rows), 6)).astype(np.float32)
    folder.mkdir(parents=True)
    (folder / "transitions.json").write_text(json.dumps(rows))
    np.savez(folder / "observations.npz", **arrays)
    (folder / "collect_summary.json").write_text(json.dumps({"input_layout": LAYOUT_VERSION}))


def _config(kind: str, *extra: str):
    options = [f"policy.options.{key}={json.dumps(value)}" for key, value in TINY[kind].items()]
    base = ["sim.type=fake", "scenes=[kitchen1]", f"policy.type={kind}", "policy.condition=stereo_imu"]
    return load_config(None, [*base, "train.steps=4", "train.batch_size=2", "train.log_every=2", *options, *extra])


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_training_writes_curves_probes_and_the_model(kind, tmp_path):
    from sensor_sim.training.trainer import train

    run = RunLayout(tmp_path)
    _demos(run.episodes("kitchen1"), 2)
    _demos(run.heldout("kitchen1"), 2, seed=50)
    folder = train(_config(kind, "train.probe_every=2"), run, "kitchen1")
    lines = read_log(folder / "train_log.jsonl", "train")
    assert [row["step"] for row in lines] == [2, 4]
    part = "kld" if kind == "act" else "mse"
    assert all({"loss", part, "grad_norm", "grad_norm_max", "lr", "steps_per_s"} <= set(row) for row in lines)
    probes = read_log(folder / "train_log.jsonl", "probe")
    assert [row["step"] for row in probes] == [1, 2, 4]
    held = probes[-1]["heldout"]
    assert set(held["sensitivity"]) == {"rgb", "stereo", "imu", "state"}
    assert set(held["stem_variation"]) == {"rgb", "stereo"}
    assert set(held["push"]["bias"]) == {"x_mm", "y_mm", "z_mm", "yaw_mrad"}
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["hyperparameters"]["optimizer"]["class"] == "AdamW"
    assert metrics["parameters"] == json.loads((folder / "model.json").read_text())["parameters"] > 0
    assert metrics["rgb_max"] is not None
    assert "ResNetTrunk" in (folder / "architecture.txt").read_text()


@pytest.mark.parametrize("kind", ["act", "diffusion"])
def test_probing_does_not_change_the_trained_weights(kind, tmp_path, monkeypatch):
    from sensor_sim.training.trainer import train

    # On a GPU two runs with the same settings already differ by about 1e-6.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    weights = []
    for name, every in (("with", 1), ("without", 0)):
        run = RunLayout(tmp_path / name)
        _demos(run.episodes("kitchen1"), 2)
        torch.manual_seed(0)
        folder = train(_config(kind, f"train.probe_every={every}"), run, "kitchen1")
        weights.append(torch.load(folder / "model.pt"))
    assert weights[0].keys() == weights[1].keys()
    assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])


def test_the_log_reports_the_norm_before_clipping_and_survives_nan(tmp_path):
    log = TrainLog(tmp_path / "log.jsonl", every=2)
    log.step(0, {"loss": 1.0}, grad_norm=4.0, lr=0.1, clip=1.0)
    log.step(1, {"loss": 3.0}, grad_norm=0.5, lr=0.1, clip=1.0)
    log.write("train", 3, loss=float("nan"))
    first, broken = read_log(tmp_path / "log.jsonl")
    assert first["loss"] == 2.0 and first["grad_norm_max"] == 4.0 and first["clipped_share"] == 0.5
    assert broken["loss"] == "nan"


def test_partners_are_the_same_time_step_of_another_demo():
    rows = [{"episode": e, "hand_contact_n": float(s == 1)} for e in (3, 7) for s in range(3)]
    table = frame_table(rows)
    assert table["touched"].tolist() == [False, True, True] * 2
    assert partner_samples(np.arange(6), table).tolist() == [3, 4, 5, 0, 1, 2]


def test_stem_variation_is_zero_for_a_collapsed_stem():
    assert variation(torch.ones(4, 8, 2, 2)) == 0.0
    assert variation(torch.randn(64, 8, 2, 2)) > 0.9


def test_probes_restore_the_training_mode():
    policy = torch.nn.Linear(1, 1)
    policy.train()
    assert run_probes(policy, []) == {} and policy.training


def _episode(end: tuple[float, float], yaw: float = 0.0, contact: bool = True) -> dict:
    steps = 20
    t = np.zeros((steps, 3))
    t[:, :2] = np.linspace((0.0, -0.17), end, steps)
    return {
        "t_m": t,
        "t_yaw_rad": np.full(steps, yaw),
        "goal_m": np.zeros(3),
        "goal_yaw_rad": np.float64(0.0),
        "contact_n": np.full(steps, 1.0 if contact else 0.0),
        "coverage": np.zeros(steps),
        "action": np.zeros((steps, 5)),
        "pinch_m": np.zeros((steps, 3)),
    }


@pytest.mark.parametrize(
    ("end", "yaw", "contact", "label"),
    [
        ((0.0, 0.0), 0.0, True, "success"),
        ((0.0, -0.005), 0.0, True, "near_miss"),
        ((0.0, -0.17), 0.0, False, "never_touched"),
        ((0.0, -0.168), 0.0, True, "touched_not_pushed"),
        ((0.0, -0.12), 0.0, True, "lost_contact"),
        ((0.0, -0.02), 0.5, True, "rotated"),
        ((0.02, -0.01), 0.0, True, "off_line"),
        ((0.0, -0.02), 0.0, True, "short"),
        ((0.0, 0.02), 0.0, True, "overshoot"),
    ],
)
def test_outcome_labels(end, yaw, contact, label):
    result = describe(_episode(end, yaw, contact), np.array([*end, 0.0]), yaw)
    assert result["outcome"] == label
    assert result["along_error_m"] == pytest.approx(end[1]) and result["across_error_m"] == pytest.approx(-end[0])


def test_the_trace_stores_every_step_and_pads_a_short_episode(tmp_path):
    trace = EvalTrace()
    pose = {"position": np.zeros(3), "goal": np.array([0.0, 0.1, 0.0]), "yaw": 0.0, "goal_yaw": 0.0}
    packet = {"hand_pose": np.eye(4), "t_position": np.zeros(3), "t_yaw": 0.0}
    for steps in (12, 7):
        for step in range(steps):
            image = np.full((3, 4, 4), float(step))
            trace.step(step, packet, np.ones(5), {"step_tee_force_n": 2.0}, image=image, replan=step % 8 == 0)
        assert trace.finish(pose, seed=steps)["contact_steps"] == steps
    stored = np.load(trace.write(tmp_path / "t.npz"))
    assert stored["length"].tolist() == [12, 7] and stored["image_count"].tolist() == [2, 1]  # the replans
    assert stored["action"].shape == (2, 12, 5) and stored["image"].shape == (2, 2, 4, 4, 3)
    assert stored["replan"][0].sum() == 2 and stored["image"].dtype == np.uint8


def test_wilson_interval_matches_known_values():
    assert wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-3)
    assert wilson_interval(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-3)


def test_flags_catch_an_ignored_camera_a_collapsed_stem_and_a_turning_bias():
    mae = {"x_mm": 1.0, "y_mm": 1.0, "z_mm": 1.0, "yaw_mrad": 1.0}
    held = {
        "all": {"mae": dict(mae, x_mm=5.0)},
        "push": {"bias": {"yaw_mrad": 1.9}},
        "stem_variation": {"rgb": 0.01, "stereo": 0.3},
        "sensitivity": {"rgb": {"xy_mm": 0.0, "yaw_mrad": 0.0}, "state": {"xy_mm": 4.0, "yaw_mrad": 3.0}},
    }
    summary = {
        "train": [{"loss": "nan", "grad_norm": 1.0, "grad_norm_max": 1.0}],
        "probes": [{"step": 1, "train": {"all": {"mae": mae}}, "heldout": held}],
        "train_xy_mm": 1.0,
        "heldout_xy_mm": 3.0,
    }
    from collections import Counter

    found = flags(summary, Counter(never_touched=3, success=7), 10)
    assert set(found) == {
        "loss_not_finite",
        "stem_collapsed:rgb",
        "ignores:rgb",
        "yaw_bias:+1.9mrad",
        "overfit",
        "often_not_pushed",
    }


def _eval(run: RunLayout, policy: str, condition: str, version: str, coverage: list[float]) -> None:
    path = run.eval_file("kitchen1", version, condition, policy, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    episodes = [
        {"seed": 10_000 + i, "success": int(c >= 0.8), "coverage": c, "position_error_m": 0.01, "yaw_error_deg": 1.0}
        for i, c in enumerate(coverage)
    ]
    path.write_text(json.dumps({"episodes": episodes}))


def test_results_cover_every_policy_and_compare_the_same_start_poses(tmp_path):
    run = RunLayout(tmp_path)
    _demos(run.episodes("kitchen1"), 3)
    _eval(run, "act", "s0_rgb", "physical", [0.5, 0.7, 0.9])
    _eval(run, "act", "stereo", "physical", [0.6, 0.8, 1.0])
    _eval(run, "act", "stereo", "approximate", [0.5, 0.7, 0.9])
    _eval(run, "smolvla", "all", "physical", [0.1, 0.2, 0.3])
    write_results(load_config(None, ["scenes=[kitchen1]"]), run)
    payload = json.loads((run.report / "results.json").read_text())
    assert [(c["policy"], c["condition"], c["version"]) for c in payload["cells"]] == [
        ("act", "s0_rgb", "physical"),
        ("act", "stereo", "approximate"),
        ("act", "stereo", "physical"),
        ("smolvla", "all", "physical"),
    ]
    gain = payload["comparisons"]["gain_over_rgb"]
    assert len(gain) == 1 and gain[0]["coverage_change"] == pytest.approx(0.1) and gain[0]["n"] == 3
    assert payload["comparisons"]["physical_minus_approximate"][0]["coverage_change"] == pytest.approx(0.1)
    with (run.report / "results.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 4
    assert "| act | stereo | physical | 2/3" in (run.report / "results.md").read_text()
    assert "comparisons. If no sensor made any difference" in (run.report / "results.md").read_text()
    assert (run.report / "charts" / "kitchen1" / "coverage.png").stat().st_size > 1000
    line = cell_line(run, "kitchen1", "act", "stereo", "physical", 0)
    assert "success=2/3" in line and "flags=no_training_log" in line
    assert comparisons([]) == {"gain_over_rgb": [], "physical_minus_approximate": [], "all_minus_best_single": []}


def test_dataset_summary_finds_a_frozen_sensor(tmp_path):
    folder = tmp_path / "demos"
    _demos(folder, 3)
    arrays = dict(np.load(folder / "observations.npz"))
    arrays["physical_polarization"][:] = 0.0
    np.savez(folder / "observations.npz", **arrays)
    summary = dataset_summary(folder)
    assert summary["episodes"] == 3 and summary["per_episode"][0]["first_contact_step"] == 8
    assert summary["inputs"]["physical_polarization"]["constant_frames"] == 54
    assert summary["inputs"]["physical_rgb"]["constant_frames"] == 0
    assert summary["approximate_vs_physical"]["polarization"]["physical_std"] == 0.0
    assert summary["approximate_vs_physical"]["rgb"]["standardized_rmse"] == pytest.approx(
        2**0.5, abs=0.02
    )  # unrelated
