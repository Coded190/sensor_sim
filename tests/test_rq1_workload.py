import fcntl
import json
from collections import Counter

import pytest
import yaml
from scripts.experiments.rq1_workload import prepare

from sensor_sim.sim.directional import SPLITS


def test_dry_run(tmp_path):
    spec = dict(
        overrides=[],
        training_seeds=[0, 1, 2],
        recipes=[dict(condition=c, modality_dropout=p) for c, p in [("s0_rgb", 0), ("stokes", 0), ("stokes", 0.3)]],
        views=["nominal", "oblique"],
        materials=["matched-matte", "polarizing-plastic"],
        capture="full",
        replan_steps=8,
        policy_px=128,
        steps_per_episode=125,
        start_ids=SPLITS,
    )
    path = tmp_path / "defaults.yaml"
    path.write_text(yaml.safe_dump(spec))
    prepare(path, tmp_path)
    out = tmp_path / "dry-run.json"
    first = out.read_bytes()
    manifest = json.loads(first)
    assert manifest["status"] == "blocked-unqualified-optics"
    assert Counter(j["stage"] for j in manifest["jobs"]) == dict(collect=12, train=36, eval=60)
    with (tmp_path / "workload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            prepare(path, tmp_path)
    prepare(path, tmp_path)
    assert first == out.read_bytes()
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="drift"):
        prepare(path, tmp_path)
    spec["overrides"] = ["policy.options.dropout_rgb=true"]
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="recipe mismatch"):
        prepare(path, tmp_path)
