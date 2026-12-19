"""Checks use synthetic inputs and do not initialize a renderer."""

import json
import signal
from argparse import Namespace

import numpy as np
import pytest
import yaml
from scripts.experiments import fidelity_replay as r
from scripts.experiments.fidelity_summary import align, compare, family, frontier, frozen
from scripts.experiments.registry_tables import meeting_row


def test_domains():
    reg = r.load_registry()
    for entry in reg.parameters.values():
        row = meeting_row(entry, reg)
        assert row["range"] and row["default"] is not None
        assert row["backends"] and "Unspecified" not in str(row["range"])
    rules = yaml.safe_load(r.RULES.read_text())
    for case in rules["pilot"].values():
        values = r.resolve(case, reg, rules)
        cfg = r.config("left", values)
        assert [cfg.sensors.film_px, cfg.sensors.spp, cfg.policy.version] == values[:3]
        assert cfg.sensors.max_depth == (values[3] or 0)
    for case in (
        "reference",
        "custom",
        "typo",
        [128, True, "physical", None],
        [129, 32, "approximate", None],
        [128, 32, "physical", 3],
        [128, 32, "physical", 0],
        [128, 32, "physical", -1],
        [128, 32, "fake", None],
    ):
        with pytest.raises(ValueError):
            r.resolve(case, reg, rules)


def test_pairs(tmp_path):
    ids = range(8)
    rows = [{"seed": i} for i in ids]
    assert align(rows[::-1], ids) == rows
    for bad in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            align(bad, ids)
    a = np.zeros((3, 2, 8))
    for k in (-10, 0, 10):
        result = compare(a + k, a, ids)
        assert result["mean"] == k and result["noninferiority_sensitivity_pp"]["5"] == (k >= 0)
        assert (result["noninferiority"]["5"]["verdict"] == "noninferior") == (k >= 0)
    results = {"tie": compare(a, a, ids), "loss": compare(a - 10, a, ids)}
    assert {k: v["reject"] for k, v in family(results, 5).items()} == {"tie": True, "loss": False}
    assert frontier({"a": (1, 2), "b": (1, 2), "c": (2, 2), "d": (3, 1)}) == ["a", "b", "d"]
    with pytest.raises(FileNotFoundError):
        frozen(tmp_path, tmp_path, "s0_rgb")


def test_stop_resume(tmp_path, monkeypatch):
    args = Namespace(bank=tmp_path, out=tmp_path / "result", execute=False, seconds=30)
    split = dict(kept=list(range(4)), attempts=[dict(seed=i) for i in range(4)])
    (tmp_path / "bank.json").write_text(json.dumps(dict(identity={}, splits=dict(train_pool=split))))
    monkeypatch.setattr(r, "packets", lambda *_: [])
    monkeypatch.setattr(r, "scene_provenance", lambda *_: {})
    monkeypatch.setattr(r.subprocess, "check_output", lambda *a, **k: "test")
    signals = {}
    monkeypatch.setattr(signal, "signal", lambda s, h: signals.update({s: h}))
    monkeypatch.setattr(signal, "alarm", lambda s: None)
    r.run(args)
    assert not args.out.exists()
    args.execute = True
    calls = []

    def simulate(*args):
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError()
        return np.zeros(1), [1], ["mock"]

    monkeypatch.setattr(r, "measure", simulate)
    with pytest.raises(InterruptedError):
        r.run(args)
    r.run(args)
    assert len(calls) == 15
    r.run(args)
    assert len(calls) == 15
    with pytest.raises(SystemExit):
        signals[signal.SIGTERM]()
    with pytest.raises(SystemExit):
        r.run(args)
    assert len(calls) == 15
    (args.out / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="resume mismatch"):
        r.run(args)
