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
