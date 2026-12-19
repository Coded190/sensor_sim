"""Synthetic checks of the noninferiority test, Holm correction and power analysis."""

import numpy as np
import pytest
from scripts.experiments import fidelity_stats as s

IDS = range(0, 128)


def arms(delta_by_quartet):
    b = np.zeros((3, 2, 128))
    a = b + np.repeat(delta_by_quartet, 4)
    return a, b


def test_noninferiority_ties_wins_losses():
    a, b = arms(np.zeros(32))
    tie = s.noninferiority(a, b, IDS, 2.5)
    assert tie["lcb"] == 0 and tie["verdict"] == "noninferior" and tie["p"] < 0.001
    a, b = arms(np.full(32, -10.0))
    loss = s.noninferiority(a, b, IDS, 5)
    assert loss["verdict"] == "inconclusive" and loss["p"] == 1
    rng = np.random.default_rng(0)
    a, b = arms(rng.normal(-2.5, 8, 32))
    near = s.noninferiority(a, b, IDS, 2.5)
    assert (near["lcb"] > -2.5) == (near["p"] < 0.025) or abs(near["lcb"] + 2.5) < 0.2
    swapped = s.noninferiority(*arms(-np.repeat(1.0, 32))[::-1], IDS, 2.5)
    assert swapped["mean"] == 1
    for bad in (range(1, 129), range(0, 126)):
        with pytest.raises(ValueError):
            s.noninferiority(*arms(np.zeros(32)), bad, 2.5)
    a, b = arms(np.zeros(32))
    a[0, 0, 5] = np.nan
    with pytest.raises(ValueError, match="missing"):
        s.noninferiority(a, b, IDS, 2.5)
    with pytest.raises(ValueError):
        s.noninferiority(a, b, IDS, 0)


def test_holm():
    out = s.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert [out[k]["reject"] for k in "abcd"] == [True, False, False, True]
    assert out["d"]["adjusted"] == pytest.approx(0.02)
    assert out["a"]["adjusted"] == pytest.approx(0.03)
    assert out["c"]["adjusted"] == pytest.approx(0.06)
    assert out["b"]["adjusted"] == pytest.approx(0.06)  # monotone, not 0.04
    assert s.holm({"x": 0.05})["x"]["reject"]
    tied = s.holm({"x": 0.02, "y": 0.02})
    assert all(v["adjusted"] == pytest.approx(0.04) for v in tied.values())
    for bad in ({}, {"x": 1.5}):
        with pytest.raises(ValueError):
            s.holm(bad)


def test_power_matches_simulation():
    assert s.required_quartets(8.0, 2.5) == 81
    assert s.power(8.0, 81, 2.5) == pytest.approx(0.8, abs=0.01)
    assert s.required_quartets(8.0, 2.5, family=4) > s.required_quartets(8.0, 2.5)
    assert s.required_quartets(8.0, 5.0) < s.required_quartets(8.0, 2.5)
    groups = np.random.default_rng(1).normal(0, 8.0, 400)
    simulated = s.simulated_power(groups, 81, 2.5, reps=300, inner=500)
    assert simulated == pytest.approx(0.8, abs=0.08)
    assert s.simulated_power(groups, 81, 2.5, effect=-2.5, reps=200, inner=500) < 0.1
    assert s.sigma_for(0.24, 1.0) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        s.required_quartets(8.0, 2.5, effect=-3)


def test_plan_and_latency():
    rng = np.random.default_rng(2)
    values = np.zeros((3, 2, 2, 128, 5))
    values[..., 0] = 100 * (rng.random((3, 2, 2, 128)) < 0.3)
    result = s.plan({"x": values}, IDS, families=(1, 4))
    m = result["measured"]["x"]
    assert 0.3 < m["discordance"] < 0.5 and m["quartets"] == 32
    rows = {(r["scenario"], r["margin_pp"], r["family"]): r for r in result["rows"]}
    assert rows[("measured_x", 2.5, 4)]["quartets"] > rows[("measured_x", 2.5, 1)]["quartets"]
    assert rows[("measured_x", 5.0, 1)]["simulated_quartets"] >= rows[("measured_x", 5.0, 1)]["quartets"]
    assert rows[("assumed_discordance_0.4", 5.0, 1)]["basis"] == "assumed"
    ms = np.r_[np.full(50, 10.0), np.full(50, 12.0)]
    out = s.latency_interval(ms)
    assert out["median"][0] == 11 and out["median"][1] <= 11 <= out["median"][2]
    with pytest.raises(ValueError):
        s.latency_interval([1.0] * 5)
