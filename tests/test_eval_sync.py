"""``eval.mode=sync`` measures every step from its own snapshot, and eval seeds are offset from collect seeds."""

import numpy as np
import pytest
import torch

from sensor_sim.config import load_config
from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval import evaluate
from sensor_sim.runs import RunLayout
from sensor_sim.sensors.base import SENSOR_NAMES


class _Env:
    def __init__(self):
        self.seeds = []
        self.step_i = 0

    def reset(self, seed):
        self.seeds.append(seed)
        self.step_i = 0

    def packet(self):
        return {
            "hand_pose": np.eye(4),
            "t_position": np.zeros(3),
            "t_yaw": 0.0,
            "snapshot_id": f"fake-{self.step_i}",
            "physics_step": self.step_i * 25,
            "time_s": self.step_i * 0.05,
        }

    def step(self, action):
        self.step_i += 1
        return self.packet()

    def predicate_pose(self):
        return {"position": np.zeros(3), "goal": np.zeros(3), "yaw": 0.0, "goal_yaw": 0.0, "gripper_open": False}


class _Session:
    def __init__(self):
        self.seeds = []
        self.measured = []

    def begin_episode(self, seed=0):
        self.seeds.append(seed)

    def measure_pair(self, packet, versions=("fast", "physical")):
        self.measured.append((packet["snapshot_id"], tuple(versions)))
        end = packet["time_s"]
        item = {"snapshot_id": packet["snapshot_id"], "t_start": end - 0.05, "t_end": end}
        pair = {version: {name: dict(item) for name in SENSOR_NAMES} for version in versions}
        pair.update(
            view={"snapshot_id": packet["snapshot_id"]},
            sensor_seconds={"rgb": 0.01},
            physical_seconds=0.01,
            fast_seconds=0.0,
        )
        return pair


class _Policy:
    name = "act"

    def __init__(self):
        self.seen = []
        self.planned = []
        self.seeds = []

    def reset(self, seed=None):
        self.seeds.append(seed)

    def observation_batch(self, packet, measurements, allow_dark=False):
        self.seen.append(packet["snapshot_id"])
        return {"snapshot_id": packet["snapshot_id"]}

    def predict_action_chunk(self, batch):
        self.planned.append(batch["snapshot_id"])
        return torch.zeros(1, 16, 5)


@pytest.mark.parametrize("episodes", [2])
def test_sync_eval_measures_each_step_and_offsets_seeds(tmp_path, episodes):
    steps = 10
    config = load_config(
        None,
        [
            "sim.type=fake",
            "seed=3",
            f"eval.episodes={episodes}",
            f"eval.steps={steps}",
            "eval.mode=sync",
            "policy.version=physical",
        ],
    )
    env, session, policy = _Env(), _Session(), _Policy()
    record = evaluate._evaluate(config, RunLayout(tmp_path), "kitchen1", policy, env, session)

    expected = [3 + evaluate.EVAL_SEED_OFFSET + episode for episode in range(episodes)]
    assert env.seeds == expected and session.seeds == expected and policy.seeds == expected
    assert [item["seed"] for item in record["episodes"]] == expected
    # One physical-only measurement per step, each from the step's own snapshot.
    assert len(session.measured) == episodes * steps
    assert all(versions == ("physical",) for _, versions in session.measured)
    assert [sid for sid, _ in session.measured[:steps]] == [f"fake-{i}" for i in range(steps)]
    # Every step enters the policy's history; it replans on the step it replans at.
    ta = record["n_action_steps"]
    assert policy.seen[:steps] == [f"fake-{i}" for i in range(steps)]
    assert policy.planned[:2] == ["fake-0", f"fake-{ta}"]
    assert record["eval_mode"] == "sync"
    assert record["episodes"][0]["sync_snapshots"] == [f"fake-{i}" for i in range(steps)]


def test_unknown_eval_mode_is_rejected(tmp_path):
    config = load_config(None, ["sim.type=fake", "eval.mode=async", "eval.steps=1"])
    with pytest.raises(ValueError, match="eval.mode"):
        evaluate._evaluate(config, RunLayout(tmp_path), "kitchen1", _Policy(), _Env(), _Session())


def test_a_sensor_fault_stops_the_eval_instead_of_scoring_a_failure(tmp_path, monkeypatch):
    config = load_config(None, ["sim.type=fake", "eval.mode=sync", "eval.steps=2", "eval.episodes=1"])
    monkeypatch.setattr(evaluate, "release_sensors", lambda *_, **__: {"observation": None})
    with pytest.raises(ClosedLoopError, match="sync_incomplete"):
        evaluate._evaluate(config, RunLayout(tmp_path), "kitchen1", _Policy(), _Env(), _Session())
    assert not list(tmp_path.rglob("seed*.json"))


def test_a_checkpoint_from_another_input_layout_is_refused(tmp_path):
    (tmp_path / "metrics.json").write_text("{}")  # written before the layout was recorded
    evaluate.check_layout(tmp_path, "s0_rgb")
    evaluate.check_layout(tmp_path, "imu")
    with pytest.raises(ValueError, match="input_layout"):
        evaluate.check_layout(tmp_path, "stereo")
