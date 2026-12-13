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
        ["train", "--condition", "stokes", "--version", "fast"],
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
    from shutil import which

    if which("rsync") is None:
        pytest.skip("rsync is required to verify publish-run")
    run = tmp_path / "run"
    results = tmp_path / "results"
    files = (
        "run.json",
        "config.yaml",
        "report/charts/latency.png",
        "checkpoints/kitchen1/physical/all/act/seed0/final/model.pt",
        "checkpoints/kitchen1/physical/all/act/seed0/steps/00000001/model.pt",
        "episodes/kitchen1/observations.npz",
        "eval/kitchen1/result.json",
        "frames/kitchen1/stokes.exr",
    )
    for name in files:
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
    monkeypatch.setenv("SENSOR_SIM_RESULTS_DIR", str(results))
    assert cli._publish(run, "experiment") == 0
    assert cli._publish(run, "experiment") == 0
    copied = {
        path.relative_to(results / "experiment" / "run").as_posix() for path in results.rglob("*") if path.is_file()
    }
    assert copied == set(files[:4])


def test_checks_do_not_replace_the_latest_collection(monkeypatch, tmp_path):
    from sensor_sim.utils import run_metadata

    args = build_parser().parse_args(["collect", "--output-dir", str(tmp_path)])
    config = cli._config(args)
    monkeypatch.setattr(run_metadata, "new_run_id", iter(("collect-run", "check-run")).__next__)
    collection = cli._run_dir(args, config)
    args.command = "sensors"
    assert cli._run_dir(args, config).name == "check-run"
    assert run_metadata.latest_run_dir(config.name, tmp_path) == collection
