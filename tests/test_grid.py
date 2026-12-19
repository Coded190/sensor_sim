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
from sensor_sim.training.identity import ACT_SEMANTICS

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
        "versions": "physical,approximate",
        "conditions": None,
        "stages": "collect,train,eval,report",
        "studies": "",
        "study_policies": "act",
        "skip_main": False,
        "freeze_vision": False,
        "gpu_fraction": 0.9,
        "max_jobs_per_gpu": 12,
        "cpu_slots": 16,
        "stop_on_failure": False,
        "share": None,
        "same_as": None,
        "allow_uncommitted": True,
        "dry_run": True,
    }
    values.update(changes)
    return argparse.Namespace(**values)


def test_the_full_grid_has_two_collects_48_trains_48_evals_and_a_report(tmp_path):
    jobs = grid.Grid(_args(tmp_path)).jobs
    assert len(jobs) == 99
    assert sum(name.startswith("train-") for name in jobs) == 48
    assert sum(name.startswith("eval-") for name in jobs) == 48
    assert jobs["eval-act-all-physical"].deps == ["train-act-all-physical"]
    assert jobs["train-act-all-physical"].deps == ["collect", "collect-heldout"]
    assert len(jobs["report"].deps) == 48


def test_smolvla_trains_in_the_lerobot_environment_with_the_config_steps(tmp_path):
    job = grid.Grid(_args(tmp_path)).jobs["train-smolvla-stereo-approximate"]
    assert job.argv[1].endswith("train_smolvla.py")
    assert job.argv[job.argv.index("--steps") + 1] == str(load_config(CONFIG).recipe("smolvla").steps)
    assert "--freeze-vision" not in job.argv
    frozen = grid.Grid(_args(tmp_path, freeze_vision=True)).jobs["train-smolvla-stereo-approximate"]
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


@pytest.fixture
def scheduler_only(monkeypatch):
    """Test ordering and process adoption independently of artifact contents."""
    from sensor_sim.training import jobs

    monkeypatch.setattr(jobs, "verify_training", lambda *args: None)
    monkeypatch.setattr(jobs, "verify_evaluation", lambda *args: None)


def test_an_eval_is_done_only_when_newer_than_its_checkpoint(tmp_path, scheduler_only):
    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["eval-act-imu-approximate"]
    assert not scheduler.is_done(job)
    metrics = scheduler.checkpoint(job) / "metrics.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text(json.dumps({"training_semantics": ACT_SEMANTICS}))
    result = scheduler.run.eval_file(scheduler.scene, "approximate", "imu", "act", 0)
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


def test_a_checkpoint_is_stale_after_new_demos_or_another_step_count(tmp_path, scheduler_only):
    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["train-act-imu-approximate"]
    metrics = scheduler.checkpoint(job) / "metrics.json"
    metrics.parent.mkdir(parents=True)
    steps = load_config(CONFIG).train.steps
    metrics.write_text(json.dumps({"training_semantics": ACT_SEMANTICS, "steps": steps - 1}))
    assert not scheduler.is_done(job)
    metrics.write_text(json.dumps({"training_semantics": ACT_SEMANTICS, "steps": steps}))
    assert scheduler.is_done(job)
    metrics.write_text(
        json.dumps(
            {"training_semantics": ACT_SEMANTICS, "steps": steps, "hyperparameters": {"batch_size": 3, "lr": 1e-4}}
        )
    )
    assert not scheduler.is_done(job)  # trained with another batch size
    metrics.write_text(json.dumps({"training_semantics": ACT_SEMANTICS, "steps": steps}))
    summary = scheduler.run.episodes(scheduler.scene) / "collect_summary.json"
    summary.parent.mkdir(parents=True)
    summary.write_text("{}")
    later = time.time() + 100
    os.utime(summary, (later, later))
    assert not scheduler.is_done(job)


def test_a_smolvla_checkpoint_counts_only_with_the_current_vision_recipe(tmp_path):
    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["train-smolvla-imu-approximate"]
    folder = scheduler.checkpoint(job)
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(
        json.dumps({"vision_encoder": "trainable", "steps": load_config(CONFIG).recipe("smolvla").steps})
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
    assert jobs["train-act-all-approximate"].status == "pending"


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
    crashed, broken = scheduler.jobs["eval-act-imu-approximate"], scheduler.jobs["eval-act-all-approximate"]
    for job, code in ((crashed, "import os; os.abort()"), (broken, "raise SystemExit(1)")):
        job.process = subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.DEVNULL)
        job.process.wait()
        job.status, job.attempts = "running", 1
    scheduler.reap([])
    assert crashed.status == "pending" and broken.status == "failed"
    assert "event=grid_crash job=eval-act-imu-approximate signal=6" in capsys.readouterr().out
    crashed.process = subprocess.Popen([sys.executable, "-c", "import os; os.abort()"], stderr=subprocess.DEVNULL)
    crashed.process.wait()
    crashed.status, crashed.attempts = "running", grid.MAX_ATTEMPTS
    scheduler.reap([])
    assert crashed.status == "failed"


STUDIES = "all"


def test_studies_add_jobs_with_their_own_files(tmp_path):
    main = grid.Grid(_args(tmp_path)).jobs
    jobs = grid.Grid(_args(tmp_path, studies=STUDIES)).jobs
    added = [job for name, job in jobs.items() if name not in main]
    # cross 3 policies x 16, camouflage 16, drop 2 x (6 + 1 + 6), samples 4 x 2 x 2, seeds 2 x 16, challenges 2 x 16
    assert sum(job.family == "eval" for job in added) == 48 + 16 + 26 + 16 + 32 + 32
    assert sum(job.family == "train" for job in added) == 2 + 16 + 32 + 32
    assert sum(job.family == "collect" for job in added) == 4
    assert all(job.study for job in added) and not any(job.study for job in main.values())
    scheduler = grid.Grid(_args(tmp_path, studies=STUDIES))
    files = [
        scheduler.layout(job).eval_file(scheduler.scene, job.version, job.condition, job.policy, job.eval_key)
        for job in jobs.values()
        if job.family == "eval"
    ]
    assert len(set(files)) == len(files)
    folders = [scheduler.checkpoint(job) for job in jobs.values() if job.family == "train"]
    assert len(set(folders)) == len(folders)


def _job_config(job):
    from sensor_sim.cli import _config, build_parser

    command = next(i for i, part in enumerate(job.argv) if part in ("collect", "train", "eval", "report"))
    return _config(build_parser().parse_args(job.argv[command:]))


def test_the_command_of_a_study_job_writes_the_file_the_grid_waits_for(tmp_path):
    for job in grid.Grid(_args(tmp_path, studies=STUDIES)).jobs.values():
        if not job.study or job.family not in ("train", "eval"):
            continue
        config = _job_config(job)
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


def test_challenge_runs_share_nothing_with_the_main_run(tmp_path):
    jobs = grid.Grid(_args(tmp_path, studies="challenges")).jobs
    train = jobs["train-act-itof-physical-trained_in_dim"]
    assert train.deps == ["collect-dim", "collect-heldout-dim"]
    for name in (
        "collect-dim",
        "collect-heldout-dim",
        train.name,
        "eval-act-itof-physical-trained_in_dim",
        "report-dim",
    ):
        assert _job_config(jobs[name]).sensors.challenge == "dim"
        assert jobs[name].argv[jobs[name].argv.index("--run-dir") + 1] == str(tmp_path / "challenges" / "dim")
    assert len(jobs["report-dim"].deps) == 16


def test_heldout_demos_have_their_own_seeds_and_folder(tmp_path):
    scheduler = grid.Grid(_args(tmp_path))
    config = _job_config(scheduler.jobs["collect-heldout"])
    assert (config.collect.split, config.collect.episodes, config.seed) == ("heldout", 6, 500)
    folder = scheduler.run.heldout(scheduler.scene)
    folder.mkdir(parents=True)
    (folder / "collect_summary.json").write_text(json.dumps({"kept": 6}))
    assert scheduler.is_done(scheduler.jobs["collect-heldout"]) and not scheduler.is_done(scheduler.jobs["collect"])


def test_skip_main_leaves_only_what_the_studies_need(tmp_path):
    def pending(studies: str) -> set[str]:
        jobs = grid.Grid(_args(tmp_path, skip_main=True, studies=studies)).jobs.values()
        return {job.name for job in jobs if job.status == "pending"}

    challenges = pending("challenges")
    assert len(challenges) == 2 * (2 + 16 + 16 + 1) and "collect" not in challenges
    seeds = pending("seeds")
    assert "collect" in seeds and "train-act-all-approximate-1" in seeds and "train-act-all-approximate" not in seeds
    # The main checkpoints are not made here, so their cross-version evals cannot run.
    assert not any(name.startswith(("eval", "train", "collect")) for name in pending("cross"))


def test_a_second_driver_is_refused_until_the_lock_is_stale(tmp_path):
    first, second = grid.Grid(_args(tmp_path)), grid.Grid(_args(tmp_path))
    first.lock()
    with pytest.raises(SystemExit, match="another driver uses"):
        second.lock()
    first.lock_path.write_text(json.dumps({"host": "other-machine", "pid": 1}))
    with pytest.raises(SystemExit, match="other-machine"):
        second.lock()
    old = time.time() - 2 * grid.LOCK_STALE_S
    os.utime(first.lock_path, (old, old))
    second.lock()
    assert json.loads(second.lock_path.read_text())["pid"] == os.getpid()


def test_a_lock_of_a_dead_process_on_this_machine_does_not_block(tmp_path):
    scheduler = grid.Grid(_args(tmp_path))
    done = subprocess.Popen([sys.executable, "-c", ""])
    done.wait()
    scheduler.grid_dir.mkdir(parents=True)
    (scheduler.grid_dir / "driver.lock").write_text(json.dumps({"host": grid.platform.node(), "pid": done.pid}))
    scheduler.lock()


def test_the_grid_waits_while_other_programs_fill_the_card(tmp_path, capsys):
    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["collect"]
    busy = [{"index": 0, "name": "gpu", "total": 16000.0, "used": 13500.0}]
    assert scheduler.place(job, busy) is None and scheduler.place_alone(job, busy) is None
    assert scheduler.place_alone(job, busy) is None
    assert capsys.readouterr().out.count("event=grid_wait") == 1
    assert scheduler.place(job, [{**busy[0], "used": 200.0}]) == 0
    scheduler.gpu_mib[scheduler.key(job)] = 20000.0  # more than the card has: waiting would never end
    assert scheduler.place_alone(job, busy) == 0


def test_the_seed_study_can_run_diffusion_alone(tmp_path):
    main = grid.Grid(_args(tmp_path)).jobs
    jobs = grid.Grid(_args(tmp_path, studies="seeds", study_policies="diffusion")).jobs
    added = [job for name, job in jobs.items() if name not in main and job.kind != "report"]
    assert len(added) == 2 * 2 * 16 and {job.policy for job in added} == {"diffusion"}
    job = jobs["train-diffusion-itof-approximate-2"]
    config = _job_config(job)
    assert (config.policy.type, config.train_seed, job.checkpoint_key) == ("diffusion", 2, "2")
    with pytest.raises(SystemExit, match="study-policies"):
        grid.Grid(_args(tmp_path, study_policies="smolvla"))


def test_a_new_driver_takes_over_a_job_that_still_runs(tmp_path, scheduler_only):
    first = grid.Grid(_args(tmp_path))
    name = "train-act-imu-approximate"
    metrics = first.checkpoint(first.jobs[name]) / "metrics.json"
    # Like an installed command: the process shows its interpreter before the job's own arguments.
    argv = [str(tmp_path / "job.py"), "--run-dir", str(tmp_path)]
    Path(argv[0]).write_text("import sys\nsys.stdin.read()\n")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
    process = subprocess.Popen([sys.executable, *argv], env=env, stdin=subprocess.PIPE, start_new_session=True)
    try:
        deadline = time.time() + 10
        while not any(p[0] == process.pid and p[1][1:] == argv for p in grid.job_processes()):
            assert time.time() < deadline
            time.sleep(0.05)
        second = grid.Grid(_args(tmp_path, max_jobs_per_gpu=1))
        job = second.jobs[name]
        job.argv = ["sensor-sim", *argv[1:]]  # an eval starts as sensor-sim and goes on as Isaac's Python
        second.adopt()
        assert [j.name for j in second.running()] == [name]
        assert job.gpu == 1 and job.process.pid == process.pid and job.process.poll() is None
        assert abs(time.time() - job.started) < 30
        # The job counts towards its card's limit, so the next one goes to the other card.
        cards = [{"index": i, "total": 97_887.0, "used": 0.0, "name": "test"} for i in (0, 1)]
        other = second.jobs["train-act-imu-physical"]
        assert second.place(other, cards[1:]) is None
        assert second.place(other, cards) == 0

        steps = load_config(CONFIG).train.steps
        metrics.parent.mkdir(parents=True)
        metrics.write_text(json.dumps({"training_semantics": ACT_SEMANTICS, "steps": steps}))
        process.stdin.close()
        process.wait()
        second.reap(cards)
        assert job.status == "done"
    finally:
        process.kill()
        process.wait()


def test_a_taken_over_job_that_ends_without_output_is_retried(tmp_path):
    scheduler = grid.Grid(_args(tmp_path, stages="train"))
    job = scheduler.jobs["train-act-imu-approximate"]
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    job.process = grid.AdoptedProcess(process.pid, lambda: scheduler.is_done(job))
    job.status, job.gpu, job.attempts = "running", 0, 1
    assert job.process.poll() is None
    process.kill()
    process.wait()
    scheduler.reap([{"index": 0, "total": 97_887.0, "name": "test"}])
    assert job.status == "pending"


def _work(share: str, run_dir: Path) -> dict:
    """The trainings and evals of one share, with the command of each."""
    jobs = grid.Grid(_args(run_dir, share=share)).jobs.values()
    return {job.name: job.argv for job in jobs if job.family in ("train", "eval")}


def test_the_two_shares_repeat_no_work_and_make_the_whole_experiment(tmp_path):
    one, two, everything = (_work(share, tmp_path) for share in ("1", "2", "all"))
    assert not set(one) & set(two)
    assert {**one, **two} == everything
    assert sum(name.startswith("train-") for name in everything) == 122
    assert sum(name.startswith("eval-") for name in everything) == 178


@pytest.mark.parametrize("share", ["1", "2", "all"])
def test_every_study_of_a_share_finds_the_checkpoint_it_needs(tmp_path, share):
    jobs = grid.Grid(_args(tmp_path, share=share)).jobs
    for job in jobs.values():
        assert all(dep in jobs for dep in job.deps), job.name


def test_a_share_starts_its_stages_in_order(tmp_path):
    scheduler = grid.Grid(_args(tmp_path, share="1"))
    assert [job.name for job in scheduler.ready()] == ["collect", "collect-heldout"]
    for name in ("collect", "collect-heldout"):
        scheduler.jobs[name].status = "done"
    ready = scheduler.ready()
    ranks = [job.stage for job in ready]
    assert ranks == sorted(ranks)
    assert ready[0].policy == "act" and not ready[0].study
    assert ready[-1].study == "seeds" and "train.seed=1" in " ".join(ready[-1].argv)


def test_share_2_refuses_to_collect_its_own_demos(tmp_path):
    with pytest.raises(SystemExit, match="Copy them first"):
        grid.Grid(_args(tmp_path, share="2")).check_identity()


def test_uncommitted_changes_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(grid, "uncommitted", lambda: " M src/sensor_sim/config.py")
    with pytest.raises(SystemExit, match="uncommitted changes"):
        grid.Grid(_args(tmp_path, allow_uncommitted=False)).check_identity()


def test_a_run_must_match_the_other_machine_except_for_its_hardware(tmp_path, monkeypatch):
    mine = {"code": "a", "demos": "d", "gpu": ["RTX 5080"], "driver": "580", "host": "one"}
    monkeypatch.setattr(grid, "fingerprint", lambda *_: dict(mine))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({**mine, "gpu": ["RTX PRO 6000"], "driver": "595", "host": "two"}))
    run = tmp_path / "run"
    grid.Grid(_args(run, same_as=other)).check_identity()
    assert json.loads((run / "grid" / "fingerprint.json").read_text()) == mine
    other.write_text(json.dumps({**mine, "demos": "e"}))
    with pytest.raises(SystemExit, match="demos: d here, e there"):
        grid.Grid(_args(run, same_as=other)).check_identity()


def test_grid_refuses_missing_act_artifact_identity(tmp_path):
    from sensor_sim.errors import ClosedLoopError

    scheduler = grid.Grid(_args(tmp_path))
    job = scheduler.jobs["train-act-imu-approximate"]
    path = scheduler.checkpoint(job) / "metrics.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"training_semantics": ACT_SEMANTICS, "steps": load_config(CONFIG).train.steps}))
    with pytest.raises(ClosedLoopError, match="missing_training_identity"):
        scheduler.is_done(job)


def test_capture_must_cover_shared_grid(tmp_path):
    opts = ["collect.versions=[physical]", "collect.conditions=[s0_rgb,stokes]"]
    with pytest.raises(SystemExit, match="collect.conditions"):
        grid.Grid(_args(tmp_path, policies="act", overrides=opts))
    scheduler = grid.Grid(
        _args(tmp_path, policies="act", versions="physical", conditions="s0_rgb,stokes", overrides=opts)
    )
    assert len([job for job in scheduler.jobs.values() if job.family == "train"]) == 2


def test_transfer_job_finds_source_checkpoint_and_pinned_result(tmp_path):
    overrides = ["eval.target_scene=diningroom", "eval.target_scene_sha256=" + "a" * 64]
    scheduler = grid.Grid(_args(tmp_path, policies="act", overrides=overrides))
    job = scheduler.jobs["eval-act-all-physical"]
    assert job.checkpoint_key == "0"
    assert job.eval_key == "0-room_diningroom-aaaaaaaaaaaa"
