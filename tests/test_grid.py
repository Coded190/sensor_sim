"""The grid scheduler's job list, completion checks, memory estimates and out-of-memory handling."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sensor_sim.config import load_config
from sensor_sim.paths import repo_path

CONFIG = repo_path("configs", "experiments", "push-t-kitchen1-prelim.yaml")


def _module():
    spec = importlib.util.spec_from_file_location("grid", repo_path("scripts", "experiments", "grid.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["grid"] = module  # dataclasses look the module up while the class is built
    spec.loader.exec_module(module)
    return module


grid = _module()


def _args(run_dir: Path, **changes) -> argparse.Namespace:
    values = {
        "config": CONFIG,
        "overrides": [],
        "run_dir": run_dir,
        "policies": "act,diffusion,smolvla",
        "versions": "physical,fast",
        "conditions": None,
        "stages": "collect,train,eval,report",
        "studies": "",
        "smolvla_steps": None,
        "freeze_vision": False,
        "gpu_fraction": 0.9,
        "max_jobs_per_gpu": 12,
        "cpu_slots": 16,
        "stop_on_failure": False,
        "dry_run": True,
    }
    values.update(changes)
    return argparse.Namespace(**values)


def test_the_full_grid_has_one_collect_48_trains_48_evals_and_a_report(tmp_path):
    jobs = grid.Grid(_args(tmp_path)).jobs
    assert len(jobs) == 98
    assert sum(name.startswith("train-") for name in jobs) == 48
    assert sum(name.startswith("eval-") for name in jobs) == 48
    assert jobs["eval-act-all-physical"].deps == ["train-act-all-physical"]
    assert jobs["train-act-all-physical"].deps == ["collect"]
    assert len(jobs["report"].deps) == 48


def test_smolvla_trains_in_the_lerobot_environment_with_the_config_steps(tmp_path):
    job = grid.Grid(_args(tmp_path)).jobs["train-smolvla-stereo-fast"]
    assert job.argv[1].endswith("train_smolvla.py")
    assert job.argv[job.argv.index("--steps") + 1] == str(load_config(CONFIG).train.steps)
    assert "--freeze-vision" not in job.argv
    frozen = grid.Grid(_args(tmp_path, freeze_vision=True)).jobs["train-smolvla-stereo-fast"]
    assert "--freeze-vision" in frozen.argv and frozen.kind == "train_smolvla_frozen"


def test_memory_guesses_grow_with_the_images_a_condition_feeds():
    assert grid.default_gpu_mib("train_act", "all") > grid.default_gpu_mib("train_act", "s0_rgb")
    assert grid.default_gpu_mib("train_smolvla", "all") > 16_000  # > a 16 GB card: measured OOM
    assert grid.default_gpu_mib("train_smolvla_frozen", "all") < 9_000  # fits: measured 7026 MiB
    assert grid.default_gpu_mib("eval_act", "all") == grid.default_gpu_mib("eval_act", "imu")


def test_a_measured_peak_replaces_the_first_guess(tmp_path):
    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["train-smolvla-s0_rgb-physical"]
    job.peak_gpu_mib = 6108.0
    scheduler.learn(job)
    assert scheduler.need_gpu(job) == pytest.approx(6108.0 * grid.SAFETY)
    scheduler.save()
    again = grid.Grid(_args(tmp_path))
    assert again.need_gpu(again.jobs[job.name]) == pytest.approx(6108.0 * grid.SAFETY, abs=1)


@pytest.mark.parametrize(
    "line",
    [
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB.",
        '>>> cuda_check(): API error 0719 (CUDA_ERROR_LAUNCH_FAILED): "unspecified launch failure"',
        "jit_malloc(): out of memory!",
    ],
)
def test_out_of_memory_messages_are_recognized(line):
    assert grid.OOM_PATTERNS.search(line)


def test_an_eval_is_done_only_when_newer_than_its_checkpoint(tmp_path):
    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["eval-act-imu-fast"]
    assert not scheduler.is_done(job)
    metrics = scheduler.checkpoint(job) / "metrics.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text("{}")
    result = scheduler.run.eval_file(scheduler.scene, "fast", "imu", "act", 0)
    result.parent.mkdir(parents=True)
    episodes = load_config(CONFIG).eval.episodes
    result.write_text(json.dumps({"episodes": [{}] * episodes}))
    old = time.time() - 100
    os.utime(result, (old, old))
    assert not scheduler.is_done(job)  # the checkpoint was retrained after this eval
    os.utime(result, None)
    assert scheduler.is_done(job)
    result.write_text(json.dumps({"episodes": [{}] * (episodes - 1)}))
    assert not scheduler.is_done(job)  # evaluated with another episode count


def test_a_checkpoint_is_stale_after_new_demos_or_another_step_count(tmp_path):
    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["train-act-imu-fast"]
    metrics = scheduler.checkpoint(job) / "metrics.json"
    metrics.parent.mkdir(parents=True)
    steps = load_config(CONFIG).train.steps
    metrics.write_text(json.dumps({"steps": steps - 1}))
    assert not scheduler.is_done(job)
    metrics.write_text(json.dumps({"steps": steps}))
    assert scheduler.is_done(job)
    summary = scheduler.run.episodes(scheduler.scene) / "collect_summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text("{}")
    later = time.time() + 100
    os.utime(summary, (later, later))
    assert not scheduler.is_done(job)


def test_a_smolvla_checkpoint_counts_only_with_the_current_vision_recipe(tmp_path):
    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["train-smolvla-imu-fast"]
    folder = scheduler.checkpoint(job)
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(
        json.dumps({"vision_encoder": "trainable", "steps": load_config(CONFIG).train.steps})
    )
    assert scheduler.is_done(job)
    scheduler.switch_to_frozen()
    assert not scheduler.is_done(job)
    assert job.status == "pending" and "--freeze-vision" in job.argv
    assert grid.Grid(_args(tmp_path)).freeze_vision  # the switch persists in state.json


def test_resume_marks_finished_jobs_done(tmp_path):
    episodes = tmp_path / "episodes" / "kitchen1"
    episodes.mkdir(parents=True)
    (episodes / "collect_summary.json").write_text(json.dumps({"kept": load_config(CONFIG).collect.episodes}))
    jobs = grid.Grid(_args(tmp_path)).jobs
    assert jobs["collect"].status == "done"
    assert jobs["train-act-all-fast"].status == "pending"


def test_stopping_kills_a_job_that_ignores_sigterm():
    script = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, start_new_session=True)
    assert process.stdout is not None
    process.stdout.readline()
    grid.terminate([process], grace_s=0.5)
    process.stdout.close()
    assert process.returncode == -signal.SIGKILL


def test_a_crashed_job_is_retried_and_a_python_error_is_not(tmp_path, capsys):
    scheduler = grid.Grid(_args(tmp_path))
    scheduler.logs.mkdir(parents=True)
    crashed, broken = scheduler.jobs["eval-act-imu-fast"], scheduler.jobs["eval-act-all-fast"]
    for job, code in ((crashed, "import os; os.abort()"), (broken, "raise SystemExit(1)")):
        job.process = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.DEVNULL)
        job.process.wait()
        job.status, job.attempts = "running", 1
    scheduler.reap([])
    assert crashed.status == "pending" and broken.status == "failed"
    assert "event=grid_crash job=eval-act-imu-fast signal=6" in capsys.readouterr().out
    crashed.process = subprocess.Popen([sys.executable, "-c", "import os; os.abort()"], stderr=subprocess.DEVNULL)
    crashed.process.wait()
    crashed.status, crashed.attempts = "running", grid.MAX_ATTEMPTS
    scheduler.reap([])
    assert crashed.status == "failed"


STUDIES = "cross,camouflage,drop,samples,seeds"


def test_studies_add_jobs_with_their_own_files(tmp_path):
    main = grid.Grid(_args(tmp_path)).jobs
    jobs = grid.Grid(_args(tmp_path, studies=STUDIES)).jobs
    added = [job for name, job in jobs.items() if name not in main]
    # cross 3 policies x 16, camouflage 16, drop 2 x (6 + 1 + 6), samples 4 x 2 x 2, seeds 2 x 16
    assert sum(job.family == "eval" for job in added) == 48 + 16 + 26 + 16 + 32
    assert sum(job.family == "train" for job in added) == 2 + 16 + 32
    assert all(job.study for job in added) and not any(job.study for job in main.values())
    scheduler = grid.Grid(_args(tmp_path, studies=STUDIES))
    files = [
        scheduler.run.eval_file(scheduler.scene, job.version, job.condition, job.policy, job.eval_key)
        for job in jobs.values()
        if job.family == "eval"
    ]
    assert len(set(files)) == len(files)
    folders = [scheduler.checkpoint(job) for job in jobs.values() if job.family == "train"]
    assert len(set(folders)) == len(folders)


def test_the_command_of_a_study_job_writes_the_file_the_grid_waits_for(tmp_path):
    for job in grid.Grid(_args(tmp_path, studies=STUDIES)).jobs.values():
        if not job.study or job.kind == "report":
            continue
        overrides = [job.argv[i + 1] for i, part in enumerate(job.argv) if part == "--set"]
        config = load_config(CONFIG, overrides)
        assert (config.policy.type, config.policy.condition, config.policy.version) == (
            job.policy,
            job.condition,
            job.version,
        )
        assert config.checkpoint_key == job.checkpoint_key
        if job.family == "eval":
            assert config.eval_key == job.eval_key


def test_studies_wait_for_the_main_grid(tmp_path):
    scheduler = grid.Grid(_args(tmp_path, studies=STUDIES))
    main = [job for job in scheduler.jobs.values() if not job.study and job.kind != "report"]
    for job in main:
        job.status = "done"
    main[-1].status = "running"
    assert not any(job.study for job in scheduler.ready())
    main[-1].status = "failed"  # one broken cell does not hold back the studies of the others
    ready = scheduler.ready()
    assert any(job.study == "cross" for job in ready) and any(job.study == "seeds" for job in ready)


def test_unknown_studies_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="unknown studies"):
        grid.Grid(_args(tmp_path, studies="cros"))
