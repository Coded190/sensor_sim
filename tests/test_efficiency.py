"""Selected capture, ACT restart and experiment ownership."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from sensor_sim.config import ConfigError, load_config, replace
from sensor_sim.envs.capture import capture_plan, require_inputs
from sensor_sim.envs.closed_loop import collect_episode
from sensor_sim.errors import ClosedLoopError
from sensor_sim.runs import RunLayout
from sensor_sim.training import trainer
from sensor_sim.training.jobs import evaluation_plan, verify_evaluation, verify_training, weights_hash
from sensor_sim.utils.jobs import driver_lock, run_logged
from test_closed_loop import FakeFrankaEnv, _gradient_film, _stream_session
from test_run_logs import _config, _demos


@pytest.mark.parametrize(
    "setting",
    [
        "collect.versions=[]",
        "collect.versions=[approximate,approximate]",
        "collect.conditions=[lidar]",
        "eval.device=tpu",
    ],
)
def test_bad_selection(setting):
    with pytest.raises(ConfigError):
        load_config(None, [setting])


def test_union():
    cfg = load_config(None, ["collect.versions=[physical]", "collect.conditions=[stokes,stereo_imu,itof]"])
    plan = capture_plan(cfg)
    # Physical iToF has its own sub-pixel first-hit render by default; with itof_subpixels=0 it reads rgb.
    assert set(plan["films"]) == {"polarization", "rgb", "itof", "stereo_left", "stereo_right"}
    legacy = load_config(None, ["collect.versions=[physical]", "collect.conditions=[itof]", "sensors.itof_subpixels=0"])
    assert set(capture_plan(legacy)["films"]) == {"rgb"}
    assert "physical_stereo_right" in plan["derived"]
    assert "physical_imu" in plan["derived"]


@pytest.mark.parametrize(
    "versions,conditions",
    [
        (("physical",), ("s0_rgb",)),
        (("physical",), ("stokes",)),
        (("approximate", "physical"), ("events", "stereo_imu")),
        (("approximate",), ("itof",)),
    ],
)
def test_subset(versions, conditions):
    session = _stream_session(*_gradient_film())

    def collect(**kw):
        session.begin_episode(4)
        return collect_episode(
            FakeFrankaEnv(), version="physical", steps=2, seed=4, session=session, policy=lambda *_: np.zeros(5), **kw
        )

    rows, full = collect()
    plan = capture_plan(replace(load_config(None), collect=dict(versions=versions, conditions=conditions)))
    subset, arrays = collect(versions=versions, sensors=tuple(plan["streams"]))
    assert set(arrays) == set(plan["derived"])
    for k, v in arrays.items():
        np.testing.assert_array_equal(v, full[k])
    for a, b in zip(rows, subset, strict=True):
        for key in ("label", "action", "view", "physics_step", "snapshot_id"):
            assert a[key] == b[key]


def test_inputs(tmp_path):
    path = tmp_path / "observations.npz"
    np.savez(path, physical_rgb=np.ones(1))
    with np.load(path) as data:
        require_inputs(data, "physical", "s0_rgb")
        with pytest.raises(ClosedLoopError, match="uncollected"):
            require_inputs(data, "physical", "stokes")


def test_resume(tmp_path, monkeypatch):
    from sensor_sim.policies.act.modeling_act import ACTPolicy

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    scene = "kitchen1"
    cfg = _config(
        "act", "train.save_every=2", "train.probe_every=0", "train.log_every=3", "policy.options.dropout=0.15"
    )
    draws = []
    gather = ACTPolicy.gather

    def watch(self, data, draw):
        draws.append(draw.tolist())
        return gather(self, data, draw)

    monkeypatch.setattr(ACTPolicy, "gather", watch)
    ref, run = (RunLayout(tmp_path / name) for name in ("continuous", "interrupted"))
    for layout in (ref, run):
        _demos(layout.episodes(scene), 2)
    torch.manual_seed(42)
    expected = trainer.train(cfg, ref, scene)
    save = trainer.save_boundary

    def crash(*args):
        save(*args)
        raise InterruptedError

    monkeypatch.setattr(trainer, "save_boundary", crash)
    torch.manual_seed(42)
    with pytest.raises(InterruptedError):
        trainer.train(cfg, run, scene)
    assert not list(run.root.rglob("final"))
    monkeypatch.setattr(trainer, "save_boundary", save)
    with pytest.raises(ClosedLoopError, match="resume_mismatch"):
        trainer.train(replace(cfg, train={"resume": True, "lr": 0.7}), run, scene)
    torch.manual_seed(12)
    actual = trainer.train(replace(cfg, train={"resume": True}), run, scene)
    assert actual.name == "final"
    assert trainer.train(cfg, run, scene) == actual
    assert draws[:4] == draws[4:]
    assert (expected / "model.pt").read_bytes() == (actual / "model.pt").read_bytes() or all(
        torch.equal(x, y)
        for x, y in zip(
            torch.load(expected / "model.pt").values(), torch.load(actual / "model.pt").values(), strict=True
        )
    )
    metrics = json.loads((actual / "metrics.json").read_text())
    assert metrics["loss"] == json.loads((expected / "metrics.json").read_text())["loss"]
    verify_training(cfg, run, scene, actual, metrics)
    source = metrics["provenance"]
    rec = {
        "plan": evaluation_plan(cfg, weights_hash(actual), source, source),
        "episodes": [{"seed": 10000 + i} for i in range(cfg.eval.episodes)],
        "provenance": {"source": source, "target": source},
    }
    verify_evaluation(cfg, scene, actual, rec)
    with pytest.raises(ClosedLoopError):
        verify_evaluation(replace(cfg, eval={"device": "cuda"}), scene, actual, rec)
    from sensor_sim.scenes.provenance import scene_provenance

    target = scene_provenance(cfg, "diningroom")
    transfer = replace(cfg, eval={"target_scene": "diningroom", "target_scene_sha256": target["scene_sha256"]})
    rec["plan"] = evaluation_plan(transfer, weights_hash(actual), source, target)
    rec["provenance"]["target"] = target
    verify_evaluation(transfer, scene, actual, rec)
    with pytest.raises(ClosedLoopError, match="target_digest_mismatch"):
        verify_evaluation(replace(transfer, eval={"target_scene_sha256": "0" * 64}), scene, actual, rec)
    (actual / "stats.json").write_text("{}")
    with pytest.raises(ClosedLoopError):
        verify_training(cfg, run, scene, actual, metrics)


def test_driver(tmp_path):
    with driver_lock(tmp_path):
        with pytest.raises(RuntimeError), driver_lock(tmp_path):
            pytest.fail("duplicate driver")
        with pytest.raises(subprocess.CalledProcessError):
            run_logged(tmp_path, "test", [sys.executable, "-c", "raise SystemExit(3)"])
        assert json.loads((tmp_path / "jobs/test.json").read_text())["exit"] == 3
    with driver_lock(tmp_path):
        run_logged(tmp_path, "test", [sys.executable, "-c", "print('ok')"])
        assert json.loads((tmp_path / "jobs/test.json").read_text())["status"] == "done"


def test_capture_manifest_and_partial_cache(tmp_path):
    from sensor_sim.envs.rollouts import PartialDemos
    from sensor_sim.training.jobs import verify_capture

    cfg = load_config(None, ["collect.versions=[physical]", "collect.conditions=[s0_rgb]"])
    other = replace(cfg, collect={"conditions": ("stokes",)})
    assert PartialDemos(cfg, tmp_path).folder != PartialDemos(other, tmp_path).folder
    summary = {"capture": {**capture_plan(cfg), "present": ["physical_rgb"]}}
    np.savez(tmp_path / "observations.npz", physical_rgb=np.zeros(1))
    verify_capture(cfg, tmp_path, summary)
    with pytest.raises(ClosedLoopError, match="capture_mismatch"):
        verify_capture(other, tmp_path, summary)
    np.savez(tmp_path / "observations.npz", approximate_rgb=np.zeros(1))
    with pytest.raises(ClosedLoopError, match="archive_mismatch"):
        verify_capture(cfg, tmp_path, summary)


def test_plan_changes_for_inputs(tmp_path, monkeypatch):
    from sensor_sim.training import jobs

    cfg = _config("act")
    run = RunLayout(tmp_path)
    _demos(run.episodes("kitchen1"), 2)

    def plan(config=cfg, scene=None):
        return jobs.training_plan(config, run, "kitchen1", scene or {"layout": 5})

    before = plan()
    assert plan(replace(cfg, train={"resume": True})) == before
    assert plan(replace(cfg, train={"batch_size": 1})) != before
    assert plan(scene={"layout": 4}) != before
    assert plan(replace(cfg, train={"episodes": 1})) != before
    with monkeypatch.context() as context:
        context.setattr(jobs, "code_hash", lambda: "changed")
        assert plan() != before
    _demos(run.heldout("kitchen1"), 1, seed=50)
    after = plan()
    assert after != before
    path = run.episodes("kitchen1") / "transitions.json"
    rows = json.loads(path.read_text())
    rows[0]["state"][0] += 1
    path.write_text(json.dumps(rows))
    assert plan() != after


def test_interruption_record(tmp_path, monkeypatch):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", stop)
    with pytest.raises(KeyboardInterrupt):
        run_logged(tmp_path, "stop", ["command"])
    assert json.loads((tmp_path / "jobs/stop.json").read_text())["status"] == "interrupted"


def test_live_event_reset_on_fixed_frames():
    session = _stream_session(*_gradient_film())
    frames = [np.full((32, 32), 1.0, dtype=np.float32) for _ in range(6)]

    def replay(seed):
        session.begin_episode(seed)
        return [session._live_events(frame, i * 0.05) for i, frame in enumerate(frames)]

    a = replay(800)
    b = replay(801)
    c = replay(800)
    for first, repeat in zip(a, c, strict=True):
        np.testing.assert_array_equal(first, repeat)
    assert any(not np.array_equal(first, other) for first, other in zip(a, b, strict=True))


def test_reject_changed_view_for_single_stack():
    session = _stream_session(*_gradient_film())
    measure = session.measure_pair

    def wrong(*a, **kw):
        pair = measure(*a, **kw)
        pair["physical"]["view"]["physics_step"] += 1
        return pair

    session.measure_pair = wrong
    with pytest.raises(ClosedLoopError, match="view_mismatch"):
        collect_episode(
            FakeFrankaEnv(),
            version="physical",
            versions=("physical",),
            sensors=("rgb",),
            steps=1,
            seed=0,
            session=session,
            policy=lambda *_: np.zeros(5),
        )


def test_serial_child_retains_driver_ownership(tmp_path):
    with driver_lock(tmp_path) as owner_fd:
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            pass_fds=(owner_fd,),
        )
    with child:
        with pytest.raises(RuntimeError), driver_lock(tmp_path):
            pytest.fail("duplicate launch while worker is alive")
        child.communicate(timeout=5)
    with driver_lock(tmp_path):
        pass
