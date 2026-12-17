import fcntl
import json
from collections import Counter

import pytest
import yaml
from scripts.experiments.rq1_workload import prepare

from sensor_sim.sim.directional import SPLITS


def test_raised_study(tmp_path):
    """The raised study pins complete quartets, the qualified sampler, 64 spp and the two streams it reads."""
    from scripts.experiments.rq1_workload import CONFIG, workload

    spec = dict(
        overrides=[],
        training_seeds=[0, 1, 2],
        recipes=[dict(condition=c, modality_dropout=p) for c, p in [("s0_rgb", 0), ("stokes", 0), ("stokes", 0.3)]],
        views=["left", "right"],
        materials=["matched-matte", "polarizing-plastic"],
        capture="rq1-streams",
        replan_steps=8,
        policy_px=128,
        steps_per_episode=125,
        start_ids={k: list(v) for k, v in SPLITS.items()},
    )
    raised = CONFIG.with_name("kitchen1-raised.yaml")
    jobs = workload(spec, raised)["jobs"]
    assert Counter(j["stage"] for j in jobs) == dict(collect=12, train=36, eval=60)
    assert all(j["cell"].startswith("raised-") for j in jobs)
    assert [j["collect"]["episodes"] for j in jobs if j["stage"] == "collect"][:3] == [52, 8, 20]

    from scripts.experiments.rq1_queue import command, ordered, output

    queue = ordered(jobs, "plastic")
    assert [j["stage"] for j in queue] == ["train"] * 18 + ["eval"] * 30
    assert queue == ordered(list(jobs), "plastic")
    assert len({output(tmp_path, j) for j in queue}) == 48
    first = command(tmp_path, queue[0])
    assert first[1] == "train" and first[first.index("--run-dir") + 1] == str(tmp_path / queue[0]["cell"])
    with pytest.raises(ValueError, match="unplaced"):
        ordered(jobs, "glass")
    for bad in ("sensors.spp=32", "task.sampler=kitchen1-directional-v1", "collect.episodes=50"):
        with pytest.raises(ValueError, match="recipe mismatch"):
            workload(dict(spec, overrides=[bad]), raised)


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
