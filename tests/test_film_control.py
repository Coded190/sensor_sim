import numpy as np

from sensor_sim.sensors.analyzer import analyzer, noisy_film
from sensor_sim.sensors.film_control import encode
from sensor_sim.sim.directional import OFFSET, offset_start, proposal, split_seed
from sensor_sim.training.jobs import digest


def test_offsets_and_identity():
    assert split_seed("screen_dev", 0, OFFSET) == 60000
    assert split_seed("eval", 0, OFFSET) == 70000
    offsets = []
    for i in range(60000, 60032):
        s = offset_start(proposal(i, 0), 0)
        diff = np.subtract(s.t, s.goal)
        a = s.goal_yaw
        side = diff @ [np.cos(a), np.sin(a), 0]
        offsets.append(side)
        assert 0.006 <= abs(side) <= 0.013
        assert 0.105 <= diff @ [-np.sin(a), np.cos(a), 0] <= 0.135
        assert abs(s.yaw - a) <= 0.12
    assert min(offsets) < 0 < max(offsets)
    assert digest({"bounds": (1, 2)}) == digest({"bounds": [1, 2]}) != digest({"bounds": [1, 3]})


def test_film_occlusion():
    cam = dict(origin_m=[0, 0, 1], target_m=[0, 0, 0], up=[0, 1, 0], fov_deg=60)
    tee = dict(vertices=[[-0.4, -0.4, 0], [0.4, -0.4, 0], [0.4, 0.4, 0], [-0.4, 0.4, 0]], faces=[[0, 1, 2, 3]])
    film = np.zeros((9, 9, 15))
    film[:, :, :6] = 1
    depth = np.full((9, 9), 1.5)
    depth[4, 4] = 0.5
    out = encode(dict(stokes=film, distance_m=depth), cam, np.eye(4), tee)["stokes"]
    np.testing.assert_array_equal(out[..., :6], film[..., :6])
    assert out[4, 4, 6] == out[0, 0, 6] == 0
    np.testing.assert_allclose(out[4, 5, 6:9], 0.6)
    assert not film[..., 6:].any()
    np.testing.assert_array_equal(noisy_film(out, 10000, 1), noisy_film(out, 10000, 1))
    assert not np.array_equal(noisy_film(out, 10000, 2), noisy_film(out, 10000, 1))


def test_reconstruction():
    raw = np.array([[0, 1, 1, 1], [0, 1, 0, -1], [0, 0, 1, 0.0]])
    out, channels = analyzer(raw)
    np.testing.assert_allclose(raw, out)
    np.testing.assert_allclose(channels[0], [0, 1, 1, 1])


def test_virtual_clock_no_future_action():
    from scripts.experiments.measured_delay import command

    chunk = np.arange(40).reshape(8, 5)
    plans = [(0, 0.101, chunk), (8, 0.52, chunk + 100)]
    assert command(plans, 2)[1] is None
    np.testing.assert_array_equal(command(plans, 3)[0], chunk[0])
    np.testing.assert_array_equal(command(plans, 10)[0], chunk[7])
    np.testing.assert_array_equal(command(plans, 11)[0], chunk[0] + 100)
    np.testing.assert_array_equal(command(plans, 19)[0], np.zeros(5))


def test_quartet_and_scene_hash():
    from pathlib import Path

    from sensor_sim.config import load_config
    from sensor_sim.envs.factory import make_env
    from sensor_sim.scenes.provenance import scene_provenance

    def config(gain):
        return load_config(
            Path("configs/experiments/kitchen1-raised.yaml"),
            [
                "task.sampler=kitchen1-offset-v4",
                "sensors.challenge=retarder-control-left",
                f"sensors.analyzer_gain={gain}",
                "sensors.polarization_sensor=ideal",
            ],
        )

    env = make_env(config(0), "kitchen1", backend="fake")
    try:
        starts = [env.reset(i)["episode_start"] for i in range(60000, 60004)]
    finally:
        env.close()
    assert len({tuple(s["joints"]) for s in starts}) == 1
    assert len({s["direction"] for s in starts}) == 4
    assert all(s["version"] == OFFSET for s in starts)
    a, b = [scene_provenance(config(g), "kitchen1") for g in (0, 10000)]
    assert a["scene_sha256"] == b["scene_sha256"]
    assert a["observations_sha256"] != b["observations_sha256"]
