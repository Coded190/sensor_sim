from pathlib import Path

import numpy as np
import pytest
from scripts.experiments.fidelity import analyzer, events, phasor, playback, stereo
from scripts.experiments.paired_act import compare, paired

from sensor_sim.config import ConfigError, load_config


def test_analyzer():
    raw = np.array([[1.0, 1, 0], [0.6, 0, 0], [0, 0.6, 0]])
    restored, channels = analyzer(raw)
    np.testing.assert_allclose(restored, raw)
    np.testing.assert_allclose(channels[0], [0.6, 0.6, 0])
    np.testing.assert_allclose(channels[1:], raw[1:])
    a, b = analyzer(raw, 10, 2, 5)
    assert a[0].max() <= 1 and b[0].max() <= 1
    np.testing.assert_equal(analyzer(raw, 10, 2, 5)[0], a)


def test_range_and_events():
    assert phasor([0.3], [1])[0] == pytest.approx(0.3)
    assert np.isnan(phasor([0], [1])[0])
    assert 0.3 < phasor([0.3, 0.5], [1, 0.2])[0] < 0.5

    def pulse(t):
        return np.array([0.8 if 0.01 < t < 0.04 else 0.1])

    assert events(pulse, 1)[0][1] == 0
    records = events(pulse, 8)
    assert any(r[1] > 0 for r in records) and any(r[2] > 0 for r in records)
    left = np.random.default_rng(1).random((128, 128, 3))
    right = np.roll(left, -5, 1)
    r = stereo(left, right, 90, 0.018)
    assert r[64, 64] == pytest.approx(0.018 * 64 / 5, rel=0.02)
    assert np.isnan(r[:, :4]).all()
    assert np.isnan(stereo(np.ones_like(left), np.ones_like(left), 90, 0.018)).all()


def test_timing():
    rows = playback([0.06] * 16, [False] * 16, 0.05)
    assert rows[2][3] == "waiting" and rows[3][3] == "masked" and rows[8][3] == "stale"
    assert all(j is None or j * 0.05 + 0.11 <= i * 0.05 for i, j, _, _ in rows)


def test_pairs():
    ids = range(8)
    a = np.ones((3, 2, 8))
    b = a * 0
    assert paired(a, b, ids, shared=True)["gain"]
    r = compare(dict(rgb=b, intact=a, dropout=a, missing=b, dropout_missing=a), ids, shared=False)
    assert r["promote_dropout"]
    a[0] = 0
    assert not paired(a, b, ids, shared=False)["gain"]
    with pytest.raises(ValueError):
        paired(a, b, [0] * 8, shared=True)


def test_shared_sampler_is_development_only():
    with pytest.raises(ConfigError, match="development"):
        load_config(Path("configs/experiments/kitchen1-raised.yaml"), ["task.sampler=kitchen1-shared-v2"])


def test_shared_quartet():
    from contextlib import closing

    from sensor_sim.envs.factory import make_env

    config = load_config(
        Path("configs/experiments/kitchen1-raised.yaml"),
        ["task.sampler=kitchen1-shared-v2", "task.development_starts=true"],
    )
    with closing(make_env(config, "kitchen1", backend="fake")) as env:
        packets = [env.reset(i) for i in range(20000, 20004)]
    assert len({p["episode_start"]["direction"] for p in packets}) == 4
    for p in packets:
        assert p["episode_start"]["version"] == config.task.sampler
        np.testing.assert_array_equal(p["state"], packets[0]["state"])
