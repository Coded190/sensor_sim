"""The sensor-sim command line: parsing, config overrides and the Isaac re-exec decision."""

from __future__ import annotations

import pytest

from sensor_sim import cli
from sensor_sim.cli import build_parser, launch


@pytest.mark.parametrize(
    "argv",
    [
        ["list"],
        ["scenes", "export", "--scenes", "kitchen1"],
        ["sensors", "check"],
        ["smoke", "--scenes", "kitchen1"],
        ["collect", "--set", "collect.steps=8"],
        ["train", "--condition", "stokes", "--version", "approximate"],
        ["eval", "--seed", "3"],
        ["report", "--run-dir", "/tmp/x"],
        ["publish-run"],
    ],
)
def test_every_subcommand_parses(argv):
    args = build_parser().parse_args(argv)
    assert args.command == argv[0]


def test_flags_override_the_config_file(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text("name: demo\nscenes: [kitchen1, diningroom]\ntrain: {steps: 7}\n", encoding="utf-8")
    args = build_parser().parse_args(
        [
            "train",
            "--config",
            str(path),
            "--scenes",
            "ultramodern",
            "--seed",
            "4",
            "--condition",
            "stokes",
            "--set",
            "train.lr=0.5",
        ]
    )
    config = cli._config(args)
    assert config.name == "demo"
    assert config.scenes == ("ultramodern",)
    assert config.seed == 4
    assert config.policy.condition == "stokes"
    assert config.train.steps == 7
    assert config.train.lr == 0.5


def test_list_prints_every_registry(capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    for line in ("robots: franka_panda", "physics backends: fake, isaac", "policies: act", "tasks: place_t"):
        assert line in out


def test_isaac_commands_reexec_and_fake_backend_does_not(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(launch, "in_isaac", lambda: False)
    monkeypatch.setattr(
        launch, "reexec_under_isaac", lambda argv: calls.append(argv) or (_ for _ in ()).throw(SystemExit(0))
    )
    monkeypatch.setenv("SENSOR_SIM_OUTPUT_DIR", str(tmp_path))
    with pytest.raises(SystemExit):
        cli.main(["smoke", "--scenes", "kitchen1"])
    assert calls == [["smoke", "--scenes", "kitchen1"]]

    # The kinematic backend never needs Isaac's interpreter. Stop right after the decision.
    def stop(*_args, **_kwargs):
        raise SystemExit(0)

    monkeypatch.setattr("sensor_sim.envs.rollouts.smoke", stop)
    with pytest.raises(SystemExit):
        cli.main(["smoke", "--scenes", "kitchen1", "--set", "sim.type=fake"])
    assert len(calls) == 1


def test_isaac_environment_requires_configuration(monkeypatch, tmp_path):
    monkeypatch.delenv("SENSOR_SIM_ISAAC", raising=False)
    monkeypatch.delenv("SENSOR_SIM_ISAAC_VENV", raising=False)
    monkeypatch.setattr("sensor_sim.paths._REPO_ROOT", tmp_path)  # this checkout may have its own .venv-isaac
    with pytest.raises(FileNotFoundError, match="SENSOR_SIM_ISAAC"):
        launch.isaac_environment({})


def test_publish_copies_only_finished_artifacts(monkeypatch, tmp_path):
    from sensor_sim.publication import verify

    run, root = release_fixture(tmp_path)
    monkeypatch.setenv("SENSOR_SIM_RESULTS_DIR", str(tmp_path))
    assert cli._publish(run, "experiment", dry_run=True) == 0
    assert not (root / "runs").exists()
    for _ in range(2):
        assert cli._publish(run, "experiment") == 0
    files = verify(root / "runs/run")["files"]
    assert len(files) == 12 and "report/charts/latency.png" in files
    assert not any("steps" in name or "secret" in name or "observations" in name for name in files)


def release_fixture(tmp_path):
    import json

    run = tmp_path / "source/run"
    root = tmp_path / "experiment"
    plan = root / "experiment/plans/date/readme.md"
    plan.parent.mkdir(parents=True)
    plan.write_text("original")
    data = {
        "run.json": {"config": {"name": "sample"}, "git": {"commit": "123"}},
        "config.yaml": {"name": "sample"},
        "episodes/room/collect_summary.json": {
            "episodes": [{"episode": 0, "seed": 0}],
            "kept": 1,
            "provenance": {"scene": 1},
            "dataset_sha256": "abc",
        },
        "report/results.md": "table",
        "report/results.csv": "row",
        "report/results.json": {"rows": [0]},
        "report/charts/latency.png": "chart",
        "report/secret.json": {"password": "bad"},
        "episodes/observations.npz": "raw",
        "checkpoints/room/physical/all/act/seed0/steps/1/model.pt": "old",
    }
    for name, value in {
        "model.pt": "weights",
        "config.json": {"type": "act"},
        "stats.json": {"mean": 0},
        "run.json": data["run.json"],
        "metrics.json": {"policy": "act", "provenance": {"scene": 1}, "dataset": {"sha256": "abc"}},
    }.items():
        data["checkpoints/room/physical/all/act/seed0/final/" + name] = value
    for name, value in data.items():
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
    return run, root


def test_release_interruption_retry_and_integrity(tmp_path, monkeypatch):
    import os
    import shutil

    from sensor_sim.publication import publish, verify

    run, root = release_fixture(tmp_path)
    target = root / "runs/run"
    original = shutil.copyfile

    def corrupt(src, dst):
        original(src, dst)
        if dst.name == "model.pt":
            dst.write_text("damaged")

    def interrupt(src, dst):
        raise InterruptedError

    for fn, error in ((interrupt, InterruptedError), (corrupt, ValueError)):
        with monkeypatch.context() as mp:
            mp.setattr(shutil, "copyfile", fn)
            with pytest.raises(error):
                publish(run, root, plan="date")
        assert not target.exists()
    publish(run, root, plan="date")
    report = run / "report/results.md"
    stat = report.stat()
    report.write_text('"other"')
    os.utime(report, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(FileExistsError):
        publish(run, root, plan="date")
    assert (root / "experiment/plans/date/readme.md").read_text() == "original"
    verify(target)
    report.write_text("password: abc")
    with pytest.raises(ValueError, match="secret"):
        publish(run, root, plan="date")
    report.unlink()
    with pytest.raises(FileNotFoundError):
        publish(run, root, plan="date")
    (target / "report/results.md").unlink()
    with pytest.raises(ValueError, match="checksum"):
        verify(target)


def test_checks_do_not_replace_the_latest_collection(monkeypatch, tmp_path):
    from sensor_sim.utils import run_metadata

    args = build_parser().parse_args(["collect", "--output-dir", str(tmp_path)])
    config = cli._config(args)
    monkeypatch.setattr(run_metadata, "new_run_id", iter(("collect-run", "check-run")).__next__)
    collection = cli._run_dir(args, config)
    args.command = "sensors"
    assert cli._run_dir(args, config).name == "check-run"
    assert run_metadata.latest_run_dir(config.name, tmp_path) == collection
