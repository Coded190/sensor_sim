"""``eval.mode=sync`` measures every step from its own snapshot, and eval seeds are offset from collect seeds."""

import numpy as np
import pytest
import torch

from sensor_sim.config import load_config
from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval import evaluate
from sensor_sim.runs import RunLayout
from sensor_sim.sensors.base import ALL_SENSORS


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
        self.sensors = []

    def begin_episode(self, seed=0):
        self.seeds.append(seed)

    def measure_pair(self, packet, versions=("approximate", "physical"), sensors=ALL_SENSORS):
        self.measured.append((packet["snapshot_id"], tuple(versions)))
        self.sensors.append(tuple(sensors))
        end = packet["time_s"]
        item = {"snapshot_id": packet["snapshot_id"], "t_start": end - 0.05, "t_end": end}
        pair = {version: {name: dict(item) for name in sensors} for version in versions}
        pair.update(
            view={"snapshot_id": packet["snapshot_id"]},
            sensor_seconds={"rgb": 0.01},
            physical_seconds=0.01,
            approximate_seconds=0.0,
        )
        return pair


class _Policy:
    name = "act"

    def __init__(self, n_obs_steps=1):
        self.n_obs_steps = n_obs_steps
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


@pytest.mark.parametrize(
    ("condition", "n_obs_steps", "always"),
    [("all", 1, ("events", "imu")), ("events", 2, ("events",)), ("stokes", 2, ()), ("s0_rgb", 1, ())],
)
def test_sync_eval_measures_what_the_policy_reads_when_it_reads_it(tmp_path, condition, n_obs_steps, always):
    episodes, steps = 2, 20
    config = load_config(
        None,
        [
            "sim.type=fake",
            "seed=3",
            f"eval.episodes={episodes}",
            f"eval.steps={steps}",
            "eval.mode=sync",
            "policy.version=physical",
            f"policy.condition={condition}",
        ],
    )
    env, session, policy = _Env(), _Session(), _Policy(n_obs_steps)
    record = evaluate._evaluate(config, RunLayout(tmp_path), "kitchen1", policy, env, session)

    expected = [3 + evaluate.EVAL_SEED_OFFSET + episode for episode in range(episodes)]
    assert env.seeds == expected and session.seeds == expected and policy.seeds == expected
    assert [item["seed"] for item in record["episodes"]] == expected
    ta = record["n_action_steps"]
    reads = evaluate.sensors_read(condition, session)
    # Images only on the steps a plan reads: the replan step and the ``n_obs_steps - 1`` before it.
    observed = [i for i in range(steps) if i % ta == 0 or i % ta > ta - n_obs_steps]
    wanted = [(f"fake-{i}", reads if i in observed else always) for i in range(steps)]
    wanted = [item for item in wanted if item[1]]
    assert all(versions == ("physical",) for _, versions in session.measured)
    assert [sid for sid, _ in session.measured] == [sid for sid, _ in wanted] * episodes
    assert session.sensors == [sensors for _, sensors in wanted] * episodes
    # Those steps enter the policy's history in order, and it replans on the newest one.
    assert policy.seen == [f"fake-{i}" for i in observed] * episodes
    assert policy.planned == [f"fake-{i}" for i in range(0, steps, ta)] * episodes
    assert record["eval_mode"] == "sync"
    for episode in record["episodes"]:
        timing = episode["timing"]
        assert timing["complete_observations"] == len(observed)
        assert timing["observations_per_wall_second"] > 0
        assert timing["chunk_deadlines"] == len(policy.planned) // episodes - 1
        assert episode["replans"][0]["chunk_deadline_missed"] is None
        for row in episode["replans"]:
            assert row["simulation_age_s"] == 0
            assert row["replan_stall_s"] >= row["age_at_enqueue_s"] >= row["age_s"] >= row["snapshot_service_s"]
    assert record["episodes"][0]["sync_snapshots"] == [f"fake-{i}" for i in observed]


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
    with pytest.raises(ValueError, match="input_layout"):
        evaluate.check_layout(tmp_path)


def test_chunk_deadline_includes_all_wall_work_between_queued_plans():
    assert evaluate.chunk_deadline(1, 1.2, 0.2)["chunk_deadline_missed"] is False
    late = evaluate.chunk_deadline(1, 1.21, 0.2)
    assert late["chunk_deadline_missed"] is True
    assert late["chunk_late_s"] == pytest.approx(0.01)
    assert not evaluate.chunk_deadline(1, 1.21, 0.4)["chunk_deadline_missed"]
