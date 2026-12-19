"""Checks for the experiment-only visible T and stopping controls."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/experiments"))
    return [importlib.import_module(n) for n in ("visible_t", "act_followup", "act_followup_report")]


def test_palette_and_pairing(modules):
    t, _, _ = modules

    def bank(n):
        return {
            "splits": {
                k: {"kept": list(range(a, a + b))}
                for k, a, b in zip(t.SPLITS, (62000, 63000, 64000), (n, 8, 20), strict=True)
            }
        }

    a = t.schedule(bank(52))
    b = t.schedule(bank(104))
    fixed = t.schedule(bank(52), fixed=True)
    assert all(a[i] == b[i] for i in a)
    assert all(a[i] == fixed[i] for i in a if i >= 63000)
    assert len({fixed[i] for i in range(62000, 62052)}) == 1
    for d in range(4):
        assert np.array_equal(np.bincount([a[i] for i in range(70000 + d, 70128, 4)]), [4] * 8)
    assert {t.material(i)["type"] for i in range(8)} == {"diffuse", "pplastic"}
    with pytest.raises(ValueError):
        t.assignment([1, 1], 0)


def test_expert_resets_and_withdraws(modules, monkeypatch):
    t, _, _ = modules
    from sensor_sim.tasks.place_t import expert

    monkeypatch.setattr(expert, "scripted_push", lambda p: np.ones(5))
    monkeypatch.setattr(expert, "stem_axis", lambda *a: np.array([1.0, 0.0]))
    w = t.Withdraw()
    p = dict(physics_step=0, t_position=[0, 0, 0], t_yaw=0.0, goal=[0, 0, 0], goal_yaw=0.0)
    assert w(p)[0] == 1
    p["physics_step"] = 25
    for i in range(11):
        np.testing.assert_allclose(w(p), [-0.02 if i < 4 else 0, 0, 0.02 if 4 <= i < 10 else 0, 0, 0])
    assert w(dict(p, physics_step=0))[0] == 1


def test_followup_plan(modules, tmp_path):
    _, f, r = modules
    stages = ["primary", "stopping", "fixed", "withdraw"]
    cells = [c for s in stages for c in f.cells(s)]
    targets = [f.paths(tmp_path, c) for c in cells]
    assert len({v[-1] for v in targets}) == len(cells)
    assert all(v[0].sensors.film_px == 128 and v[0].sensors.spp == 32 for v in targets)
    assert {c[-1] for c in cells} == {2, 4, 8}
    assert all(
        ("retarder" in v[0].sensors.challenge) == (c[0] == "frozen") for c, v in zip(cells, targets, strict=True)
    )
    assert {str(v[0].eval.drop_sensors) for c, v in zip(cells, targets, strict=True) if c[0] == "state"} == {"('rgb',)"}
    a = np.zeros((3, 128))
    assert r.contrast(a + 5, a)["interval_pp"] == [5, 5]
    with pytest.raises(ValueError):
        r.contrast(a[:, :4], a[:, :4])


def test_grouped_evaluation_restores_pairs(modules, tmp_path, monkeypatch):
    import json

    from sensor_sim.eval import evaluate as ev

    t, f, _ = modules
    c, source, run, _, path = f.paths(tmp_path, next(f.cells("primary")))
    seeds = [ev.eval_seed(c, i) for i in range(c.eval.episodes)]
    looks = t.assignment(seeds, 3)
    source.parent.mkdir(parents=True)
    (source.parent / "study.json").write_text(json.dumps(dict(looks=looks)))
    selected, traced = [], []
    monkeypatch.setattr(t, "apply_look", lambda wrist, index: selected.append(index))
    monkeypatch.setattr(ev.EvalTrace, "write", lambda trace, dest: traced.extend(r["seed"] for r in trace.episodes))

    def simulate(config, layout, scene):
        trace = ev.EvalTrace()
        rows = []
        for i in range(config.eval.episodes):
            seed = ev.eval_seed(config, i)
            t.apply_look(None, looks[seed])
            trace.episodes.append(dict(seed=seed))
            rows.append(dict(seed=seed, episode=i))
        trace.write(path)
        return dict(episodes=rows)

    monkeypatch.setattr(ev, "evaluate", simulate)
    d = f.evaluate_visible(c, run, source, path)
    assert selected == list(range(8))
    assert traced == seeds == [r["seed"] for r in d["episodes"]]
    assert [d["execution_order"][r["execution_index"]] for r in d["episodes"]] == seeds
    assert json.loads(path.read_text()) == d


def test_last_action_changes_alignment(modules):
    _, _, report = modules
    rows = [dict(coverage=0.79, success=0), dict(coverage=0.80, success=1)]
    final, success, ever = report.coverage_outcomes(rows, np.array([[0.82], [0.78]]))
    np.testing.assert_allclose(final, [0.79, 0.8])
    assert success.tolist() == [False, True]
    assert ever.all()
    rows[0]["success"] = 1
    with pytest.raises(ValueError, match="success drift"):
        report.coverage_outcomes(rows, np.array([[0.82], [0.78]]))


def test_visible_horizons_reuse_weights(modules, tmp_path):
    _, f, _ = modules
    h = importlib.import_module("visible_horizons")
    targets = set()
    for cell in h.cells():
        *_, ck, path = h.paths(tmp_path, cell)
        baseline = f.paths(tmp_path, (*cell[:-1], 8))
        assert ck == baseline[3]
        assert path != baseline[4]
        targets.add(path)
    assert len(targets) == 6
