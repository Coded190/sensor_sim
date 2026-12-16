"""collect keeps only successful episodes when ``collect.require_success`` is on."""

import json

import numpy as np
import pytest

from sensor_sim.config import load_config
from sensor_sim.envs import rollouts
from sensor_sim.runs import RunLayout


class _Env:
    """Final pose succeeds on even seeds; odd seeds leave the T 2 cm short."""

    def __init__(self):
        self.seed = None

    def predicate_pose(self):
        position = np.zeros(3) if self.seed % 2 == 0 else np.array([0.02, 0.0, 0.0])
        return {"position": position, "goal": np.zeros(3), "yaw": 0.0, "goal_yaw": 0.0, "gripper_open": False}


class _Session:
    def __init__(self):
        self.episodes = 0

    def begin_episode(self, seed=0):
        self.episodes += 1


def _fake_episode(env, *, steps, seed, **_kwargs):
    env.seed = seed
    rows = []
    for step in range(steps):
        done = seed % 2 == 0 and step >= 2
        rows.append(
            {
                "t_position": [0.05, 0.0, 0.0],
                "next_t_position": [0.0 if done else 0.05, 0.0, 0.0],
                "t_yaw": 0.0,
                "next_t_yaw": 0.0,
                "view_matched": 1,
                "step": step,
            }
        )
    images = {
        "fast_rgb": np.full((steps, 3, 4, 4), 0.5, dtype=np.float32),
        "physical_rgb": np.full((steps, 3, 4, 4), 0.5, dtype=np.float32),
        "seed": np.full((steps,), seed),
    }
    return rows, images


@pytest.fixture
def gated(monkeypatch):
    monkeypatch.setattr(rollouts, "collect_episode", _fake_episode)
    monkeypatch.setattr(rollouts, "timing_actor", lambda config: None)

    def run(tmp_path, overrides):
        config = load_config(None, ["sim.type=fake", "collect.steps=4", *overrides])
        layout = RunLayout(tmp_path)
        rollouts._collect(config, layout, "kitchen1", _Env(), _Session())
        return layout.episodes("kitchen1")

    return run


def test_failed_episodes_are_dropped_and_the_kept_ones_renumbered(gated, tmp_path):
    folder = gated(tmp_path, ["collect.episodes=2", "collect.require_success=true"])
    rows = json.loads((folder / "transitions.json").read_text())
    assert sorted({row["episode"] for row in rows}) == [0, 1]
    assert sorted({row["seed"] for row in rows}) == [0, 2]
    arrays = np.load(folder / "observations.npz")
    assert sorted(set(arrays["seed"].tolist())) == [0, 2]
    summary = json.loads((folder / "collect_summary.json").read_text())
    assert summary["attempts"] == 3 and summary["kept"] == 2
    assert summary["success_rate"] == pytest.approx(2 / 3)
    assert summary["completion_step_max"] == 2
    assert [item["episode"] for item in summary["episodes"]] == [0, None, 1]


def test_running_out_of_attempts_raises_and_keeps_the_summary(gated, tmp_path):
    with pytest.raises(rollouts.CheckFailed, match="collect_success"):
        gated(tmp_path, ["collect.episodes=3", "collect.require_success=true", "collect.max_attempts=4"])
    summary = json.loads((tmp_path / "episodes" / "kitchen1" / "collect_summary.json").read_text())
    assert summary["attempts"] == 4 and summary["kept"] == 2


def test_without_the_gate_every_episode_is_kept(gated, tmp_path):
    folder = gated(tmp_path, ["collect.episodes=2"])
    rows = json.loads((folder / "transitions.json").read_text())
    assert sorted({row["seed"] for row in rows}) == [0, 1]


def test_a_crash_while_saving_leaves_no_summary_and_no_partial_archive(gated, tmp_path, monkeypatch):
    def crash(path, **_arrays):
        path.write_bytes(b"half an archive")
        raise OSError("disk full")

    monkeypatch.setattr(rollouts.np, "savez_compressed", crash)
    with pytest.raises(OSError, match="disk full"):
        gated(tmp_path, ["collect.episodes=2"])
    # The grid reads collect_summary.json as "the demos are complete".
    assert sorted(path.name for path in (tmp_path / "episodes" / "kitchen1").iterdir()) == ["transitions.json"]


def test_a_crashed_collect_resumes_and_matches_an_uninterrupted_one(gated, tmp_path, monkeypatch):
    overrides = ["collect.episodes=3", "collect.require_success=true"]
    whole = gated(tmp_path / "whole", overrides)
    ran = []

    def crash_on_seed_3(env, *, steps, seed, **kwargs):
        if seed == 3 and 3 not in ran:
            ran.append(seed)
            raise RuntimeError("renderer crash")
        ran.append(seed)
        return _fake_episode(env, steps=steps, seed=seed, **kwargs)

    monkeypatch.setattr(rollouts, "collect_episode", crash_on_seed_3)
    with pytest.raises(RuntimeError, match="renderer crash"):
        gated(tmp_path / "resumed", overrides)
    assert not (tmp_path / "resumed" / "episodes" / "kitchen1" / "collect_summary.json").exists()
    resumed = gated(tmp_path / "resumed", overrides)

    assert ran == [0, 1, 2, 3, 3, 4]  # finished attempts, kept or dropped, do not run again
    for name in ("transitions.json", "collect_summary.json"):
        assert (resumed / name).read_text() == (whole / name).read_text()
    left, right = np.load(resumed / "observations.npz"), np.load(whole / "observations.npz")
    assert left.files == right.files
    assert all(np.array_equal(left[key], right[key]) for key in left.files)
    assert not list((tmp_path / "resumed" / "collect_partial").rglob("*.npz"))


def test_attempts_made_with_other_settings_are_not_reused(tmp_path):
    def folder(*overrides):
        return rollouts.PartialDemos(load_config(None, list(overrides)), tmp_path).folder

    assert folder() == folder("collect.episodes=7")
    assert len({folder(), folder("collect.steps=9"), folder("sensors.challenge=camouflage"), folder("seed=5")}) == 4


def test_directional_probe_partitions(tmp_path, monkeypatch):
    monkeypatch.setattr(rollouts, "collect_episode", _fake_episode)
    monkeypatch.setattr(rollouts, "timing_actor", lambda config: None)
    layout = RunLayout(tmp_path)
    env = _Env()
    env.episode_start = {}
    base = ["sim.type=fake", "task.sampler=kitchen1-directional-v1", "collect.steps=4"]
    for split, n, seed, path in (
        ("probe_validation", 10, 23000, layout.probe_validation),
        ("heldout", 20, 24000, layout.heldout),
    ):
        config = load_config(None, [*base, f"collect.split={split}", f"collect.episodes={n}"])
        rollouts._collect(config, layout, "kitchen1", env, _Session())
        rows = json.loads((path("kitchen1") / "transitions.json").read_text())
        assert {r["seed"] for r in rows} == set(range(seed, seed + n))
    assert not layout.episodes("kitchen1").exists()
    for arg in ("collect.episodes=11", "collect.require_success=true", "task.sampler=other"):
        with pytest.raises(ValueError, match="probe_validation"):
            load_config(None, [*base, "collect.split=probe_validation", arg])
