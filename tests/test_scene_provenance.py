import json
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.config import load_config
from sensor_sim.envs.timing import CONTROL_TICKS
from sensor_sim.errors import ClosedLoopError
from sensor_sim.scenes.challenges import light_transition
from sensor_sim.scenes.provenance import require_provenance, scene_provenance
from sensor_sim.training.probe import pose_errors


def test_scene_provenance_is_path_independent_and_detects_changes(tmp_path, monkeypatch):
    from sensor_sim.scenes import provenance

    roots = [tmp_path / name for name in ("a", "b")]
    for root in roots:
        (root / "bundle").mkdir(parents=True)
        (root / "bundle" / "mesh.ply").write_text("mesh")
        (root / "lighting.json").write_text(json.dumps({"b": 2, "a": 1}, indent=2))
    active = roots[0]
    monkeypatch.setattr(provenance, "scene_root", lambda _: active)
    config = load_config(overrides=("sim.type=isaac",))
    original = scene_provenance(config, "kitchen1")
    active = roots[1]
    (active / "lighting.json").write_text('{"a":1,"b":2}')
    assert scene_provenance(config, "kitchen1") == original
    (active / "lighting.json").write_text('{"a":1,"b":3}')
    with pytest.raises(ClosedLoopError, match="scene_provenance_mismatch"):
        require_provenance(original, scene_provenance(config, "kitchen1"), Path("test"), required=True)
    with pytest.raises(ClosedLoopError, match="missing_scene_provenance"):
        require_provenance(original, None, Path("test"), required=True)


def test_transition_uses_episode_ticks_and_pose_wraps():
    assert light_transition(0) == 1.0
    assert light_transition(22 * CONTROL_TICKS) == pytest.approx(0.55)
    assert light_transition(24 * CONTROL_TICKS) == pytest.approx(0.1)
    angle = np.radians([179.0, -179.0])
    positions = np.column_stack(([0.0, 0.003], [0.0, 0.004], np.sin(angle), np.cos(angle)))
    xy, yaw = pose_errors(positions[:1], positions[1:])
    assert xy[0] == pytest.approx(5.0)
    assert yaw[0] == pytest.approx(2.0)


def test_eval_uses_pinned_target_with_source_checkpoint(tmp_path, monkeypatch):
    from sensor_sim.eval import evaluate as evaluation
    from sensor_sim.policies import factory
    from sensor_sim.runs import RunLayout

    class Handle:
        def close(self):
            pass

        def set_missing(self, _sensors):
            pass

    config = load_config(overrides=("sim.type=fake", "scenes=[kitchen1]", "require_scene_provenance=true"))
    run = RunLayout(tmp_path)
    checkpoint = run.checkpoint("kitchen1", config.policy.version, config.policy.condition, "act", 0)
    final = checkpoint / "final"
    final.mkdir(parents=True)
    source = scene_provenance(config, "kitchen1")
    target = scene_provenance(config, "diningroom")
    (final / "metrics.json").write_text(
        json.dumps(
            {
                "input_layout": source["observations"]["layout"],
                "provenance": source,
            }
        )
    )
    seen = []

    def load(path):
        assert path == checkpoint
        seen.append("source")
        return Handle()

    def backend(_config, scene, **_kwargs):
        assert scene == "diningroom"
        seen.append("target")
        return Handle()

    def score(config, _run, scene, _policy, _env, _session, record):
        assert scene == "diningroom"
        assert record == {"source": source, "target": target}
        assert "diningroom" in config.eval_key
        return {"success": True}

    monkeypatch.setattr(factory, "load_policy", load)
    monkeypatch.setattr(evaluation, "make_env", backend)
    monkeypatch.setattr(evaluation, "make_sensor_session", backend)
    monkeypatch.setattr(evaluation, "_evaluate", score)
    from sensor_sim.config import replace

    transfer = replace(config, eval={"target_scene": "diningroom", "target_scene_sha256": target["scene_sha256"]})
    assert evaluation.evaluate(transfer, run, "kitchen1") == {"success": True}
    assert seen == ["source", "target", "target"]
    wrong = replace(transfer, eval={"target_scene_sha256": "0" * 64})
    with pytest.raises(ClosedLoopError, match="eval_target_digest_mismatch"):
        evaluation.evaluate(wrong, run, "kitchen1")


def test_render_target_keeps_source_and_separates_results():
    from sensor_sim.config import ConfigError, load_config

    assert (load_config().sensors.film_px, load_config().sensors.spp) == (128, 32)
    base = ["sensors.film_px=256", "sensors.spp=64"]
    source = load_config(overrides=base)
    trial = load_config(overrides=[*base, "eval.target_film_px=128", "eval.target_spp=32"])
    assert trial.sensors == source.sensors
    assert trial.checkpoint_key == source.checkpoint_key
    assert trial.eval_key != source.eval_key
    shown = trial.evaluation_view()
    assert (shown.sensors.film_px, shown.sensors.spp) == (128, 32)
    for bad in (["eval.target_spp=32"], ["eval.target_film_px=128"], ["eval.target_film_px=64", "eval.target_spp=32"]):
        with pytest.raises(ConfigError):
            load_config(overrides=[*base, *bad])
