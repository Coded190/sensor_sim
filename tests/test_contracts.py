"""Every registered component honours its interface, and new ones plug in without editing src/.

These run on CPU with the kinematic backend and an untrained ACT policy, so a
new robot, backend, task or policy gets the same checks as the built-in ones.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sensor_sim.policies.base import ACTION, OBS_IMAGE, OBS_STATE, POLICIES, Policy, PolicyEntry
from sensor_sim.policies.factory import load_policy, make_policy
from sensor_sim.robots.base import ROBOTS, get_robot
from sensor_sim.scenes.base import SCENE_SOURCES, SceneSource
from sensor_sim.scenes.placement import load_placement
from sensor_sim.sensors.base import SENSOR_BACKENDS, SENSORS
from sensor_sim.sim.base import SIMS
from sensor_sim.tasks.base import TASKS, get_task
from sensor_sim.utils.registry import Registry, RegistryError


def test_registry_rejects_duplicates_and_reports_known_names():
    registry: Registry[int] = Registry("thing")
    registry.register("a")(1)
    registry.register("a")(1)  # re-registering the same object is fine (module reloads)
    with pytest.raises(RegistryError, match="already registered"):
        registry.register("a")(2)
    with pytest.raises(RegistryError, match="registered: a"):
        registry.get("b")


@pytest.mark.parametrize("name", ROBOTS.names())
def test_robots_describe_state_and_action(name):
    spec = get_robot(name)
    assert spec.urdf.is_file()
    assert len(spec.state_names) > 0 and len(spec.action_names) > 0


@pytest.mark.parametrize("name", TASKS.names())
def test_tasks_score_and_demonstrate(name):
    from sensor_sim.sim.base import room_pose  # noqa: F401 - imported for the backend registry

    task = get_task(name)
    env = SIMS.get("fake").build("kitchen1", load_placement("kitchen1"), get_robot("franka_panda"))
    packet = env.reset(0)
    action = task.expert_action(packet)
    assert np.asarray(action).shape == (len(get_robot("franka_panda").action_names),)
    env.step(action)
    assert task.success(env.predicate_pose()) in (True, False)
    assert task.position_error_m(env.predicate_pose()) >= 0.0


@pytest.mark.parametrize("name", SIMS.names())
def test_backends_declare_how_they_run(name):
    entry = SIMS.get(name)
    assert callable(entry.build)
    assert isinstance(entry.needs_isaac, bool)


def test_fake_backend_follows_the_packet_contract():
    env = SIMS.get("fake").build("kitchen1", load_placement("kitchen1"), get_robot("franka_panda"))
    packet = env.reset(0)
    for key in (
        "snapshot_id",
        "physics_step",
        "time_s",
        "state",
        "state_names",
        "hand_pose",
        "pose_history",
        "mitsuba_snapshot",
    ):
        assert key in packet
    after = env.step(np.zeros(5, dtype=np.float32))
    assert after["physics_step"] > packet["physics_step"]


@pytest.mark.parametrize("name", SCENE_SOURCES.names())
def test_scene_sources_are_scene_sources(name):
    assert issubclass(SCENE_SOURCES.get(name), SceneSource)


@pytest.mark.parametrize("name", SENSOR_BACKENDS.names())
def test_sensor_backends_are_builders(name):
    assert callable(SENSOR_BACKENDS.get(name))


def _batch(policy: Policy, size: int = 2) -> dict:
    state_dim = getattr(policy.config, "state_dim", 8)
    action_dim = getattr(policy.config, "action_dim", 5)
    return {
        f"{OBS_IMAGE}.rgb": torch.rand(size, 3, 128, 128),
        f"{OBS_IMAGE}.polarization": torch.rand(size, 3, 128, 128),
        f"{OBS_IMAGE}.stereo": torch.rand(size, 3, 128, 128),
        f"{OBS_IMAGE}.stereo_right": torch.rand(size, 3, 128, 128),
        f"{OBS_IMAGE}.itof": torch.rand(size, 3, 128, 128),
        f"{OBS_IMAGE}.events": torch.rand(size, 2, 128, 128),
        "observation.imu": torch.rand(size, 6),
        OBS_STATE: torch.rand(size, state_dim),
        ACTION: torch.rand(size, policy.training_chunk_size(), action_dim),
    }


IN_PROCESS_POLICIES = [name for name in POLICIES.names() if POLICIES.get(name).policy.in_process]


@pytest.mark.parametrize("name", IN_PROCESS_POLICIES)
@pytest.mark.parametrize("condition", ["s0_rgb", "all"])
def test_policies_train_predict_and_round_trip(name, condition, tmp_path):
    torch.manual_seed(0)
    policy = make_policy(name, condition=condition)
    assert isinstance(policy, Policy)
    batch = _batch(policy)
    loss, info = policy(batch)
    loss.backward()
    assert torch.isfinite(loss) and isinstance(info, dict)
    policy.eval()
    chunk = policy.predict_action_chunk(batch)
    executed = POLICIES.get(name).action_steps
    assert chunk.shape == (batch[ACTION].shape[0], executed, batch[ACTION].shape[2])
    assert policy.select_action(batch).shape == batch[ACTION][:, 0].shape
    loaded = load_policy(policy.save_pretrained(tmp_path / "ckpt"))
    torch.testing.assert_close(loaded.predict_action_chunk(batch), chunk)


def test_a_new_policy_plugs_in_without_editing_src(capsys, tmp_path):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class ConstantConfig:
        chunk: int = 8
        action_dim: int = 5

    class ConstantPolicy(Policy):
        name = "constant_test"

        def __init__(self, config=None, stats=None):
            super().__init__()
            self.config = config or ConstantConfig()
            self.bias = torch.nn.Parameter(torch.zeros(self.config.action_dim))

        def forward(self, batch):
            loss = torch.mean((batch[ACTION] - self.bias) ** 2)
            return loss, {"mse": float(loss)}

        def predict_action_chunk(self, batch):
            size = batch[OBS_STATE].shape[0]
            return self.bias.detach().expand(size, self.config.chunk, -1)

        def stats(self):
            return {}

    POLICIES.register("constant_test")(PolicyEntry(config=ConstantConfig, policy=ConstantPolicy))
    try:
        policy = make_policy("constant_test")
        batch = {OBS_STATE: torch.zeros(3, 8), ACTION: torch.ones(3, 8, 5)}
        assert policy.select_action(batch).shape == (3, 5)
        assert load_policy(policy.save_pretrained(tmp_path / "c")).name == "constant_test"
        from sensor_sim.cli import main

        assert main(["list"]) == 0
        assert "constant_test" in capsys.readouterr().out
    finally:
        POLICIES._items.pop("constant_test", None)


def test_a_new_sensor_backend_plugs_in_without_editing_src():
    SENSOR_BACKENDS.register("null_test")(lambda scene, **kwargs: ("session", scene, kwargs))
    try:
        from sensor_sim.config import load_config
        from sensor_sim.envs.factory import make_sensor_session

        config = load_config(None, ["sensors.renderer=null_test"])
        session = make_sensor_session(config, "kitchen1", spp=2)
        assert session[0] == "session" and session[2]["spp"] == 2
    finally:
        SENSOR_BACKENDS._items.pop("null_test", None)


def test_a_new_sensor_plugs_in_without_editing_src(monkeypatch, capsys):
    from sensor_sim.cli import main
    from sensor_sim.config import load_config
    from sensor_sim.envs.factory import make_sensor_session
    from sensor_sim.sensors.stream import SensorSession

    class DummySensor:
        def measure(self, packet, *, version):
            return np.array([packet["physics_step"], int(version == "physical")])

    monkeypatch.setitem(SENSORS._items, "dummy_test", DummySensor)
    monkeypatch.setitem(SENSOR_BACKENDS._items, "dummy_test", lambda scene, **kwargs: SensorSession(None))
    config = load_config(None, ["sensors.renderer=dummy_test", "sensors.extra=[dummy_test]"])
    session = make_sensor_session(config, "kitchen1")
    np.testing.assert_array_equal(
        session.extra_sensors["dummy_test"].measure({"physics_step": 2}, version="approximate"), [2, 0]
    )
    assert main(["list"]) == 0
    assert "dummy_test" in capsys.readouterr().out


def test_fake_backend_restores_state_and_replays_action():
    env = SIMS.get("fake").build("kitchen1", load_placement("kitchen1"), get_robot("franka_panda"))
    action = np.array([0.01, 0.0, 0.0, 0.0, 0.5])
    try:
        env.reset(7)
        env.step(action)
        state = env.get_state()
        saved = env.packet()
        expected = env.step(action)
        env.set_state(state)
        state["joints"][:] = 0
        state["pose_history"][:] = 0
        actual = env.packet()
        for key in ("state", "pose_history", "t_position"):
            np.testing.assert_array_equal(actual[key], saved[key])
        assert actual["physics_step"] == saved["physics_step"]
        replay = env.step(action)
        for key in ("state", "pose_history", "t_position"):
            np.testing.assert_array_equal(replay[key], expected[key])
        assert replay["physics_step"] == expected["physics_step"]
    finally:
        env.close()
        env.close()


def test_jobs_that_run_at_the_same_time_write_frames_to_their_own_folders(tmp_path, monkeypatch):
    from sensor_sim.config import load_config
    from sensor_sim.envs import factory
    from sensor_sim.runs import RunLayout
    from sensor_sim.sensors import base

    folders = []
    monkeypatch.setattr(
        base, "SENSOR_BACKENDS", {"mitsuba": lambda _scene, **options: folders.append(options["frames_dir"])}
    )
    for job in ("collect-train", "collect-heldout"):
        factory.make_sensor_session(load_config(None), "kitchen1", run=RunLayout(tmp_path), job=job)
    assert folders == [tmp_path / "frames" / "kitchen1" / name for name in ("collect-train", "collect-heldout")]
