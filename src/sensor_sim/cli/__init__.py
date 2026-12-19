"""The ``sensor-sim`` command line.

    sensor-sim list                                 registered robots, backends, sensors, tasks, policies
    sensor-sim scenes build|read|export|fit-check   Blender layout -> placement -> scene bundle
    sensor-sim scenes snap|check                    rest the T on its surface; check the setup
    sensor-sim scenes light                         place and calibrate each room's area light (GPU)
    sensor-sim sensors check                        one static film per sensor (no physics)
    sensor-sim smoke                                8 scripted steps under Isaac at 1 spp
    sensor-sim collect                              expert episodes with both sensor stacks
    sensor-sim train                                fit the policy on collected episodes
    sensor-sim eval                                 closed-loop evaluation with streamed sensors
    sensor-sim report                               latency, physical-vs-approximate and sensor-gain tables
    sensor-sim profile                              timing profile: spans, py-spy, torch.profiler, nsys
    sensor-sim publish-run                          copy a finished run to SENSOR_SIM_RESULTS_DIR

Every command reads an experiment config (``--config``, default
``configs/experiments/place-t-sensor-comparison.yaml``) and accepts
``--set key=value`` overrides and ``--preset NAME`` (film, spp, stack and path depth
from ``configs/registry/parameter_constraints.yaml``; a ``--set`` of the same key is refused). Commands that write create or reuse a run
directory under ``SENSOR_SIM_OUTPUT_DIR`` (default ``outputs/``).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from sensor_sim.paths import repo_path
from sensor_sim.stacks import stack_name

DEFAULT_CONFIG = repo_path("configs", "experiments", "place-t-sensor-comparison.yaml")
# Commands that start a new run directory unless --run-dir is given.
NEW_RUN = {"collect", "smoke", "sensors"}
# Commands that step the physics backend (and may need Isaac's interpreter).
STEPS_PHYSICS = {"collect", "smoke", "eval"}
# ``profile`` launches its own per-pass children (under Isaac when needed).


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="experiment YAML (default: place-t-sensor-comparison.yaml)")
    common.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    common.add_argument(
        "--preset",
        help="render preset from configs/registry/parameter_constraints.yaml: development (128/32), historical (256/64) "
        "or approximate; reference and custom are refused",
    )
    common.add_argument("--scenes", help="comma-separated rooms; overrides scenes in the config")
    common.add_argument("--backend", help="overrides sim.type in the config")
    common.add_argument("--seed", type=int, help="overrides seed in the config")
    common.add_argument("--run-dir", type=Path, help="existing run directory (default: new run, or the latest)")
    common.add_argument("--output-dir", type=Path, help="root containing experiment run directories")
    common.add_argument("--log-level", default="INFO")

    policy = argparse.ArgumentParser(add_help=False)
    policy.add_argument("--condition", help="sensor condition, e.g. s0_rgb, stokes, all (sets policy.condition)")
    policy.add_argument(
        "--version",
        choices=("physical", "approximate", "fast"),
        help="sensor stack (sets policy.version); fast is the old name of approximate",
    )

    parser = argparse.ArgumentParser(prog="sensor-sim", description="Closed-loop robot sensor simulation.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show registered components")
    scenes = sub.add_parser("scenes", parents=[common], help="author and export scene bundles")
    scenes.add_argument("action", choices=("build", "read", "export", "fit-check", "snap", "check", "light"))
    sensors = sub.add_parser("sensors", parents=[common], help="sensor checks")
    sensors.add_argument("action", choices=("check",))
    for name, text in (
        ("smoke", "8 scripted steps under the physics backend at 1 spp"),
        ("collect", "record expert episodes with both sensor stacks"),
    ):
        sub.add_parser(name, parents=[common], help=text)
    sub.add_parser("train", parents=[common, policy], help="train the policy on collected episodes")
    sub.add_parser("eval", parents=[common, policy], help="closed-loop evaluation")
    sub.add_parser("report", parents=[common], help="write the report tables and charts")
    release = sub.add_parser("publish-run", parents=[common], help="verify and publish a finished ACT run")
    release.add_argument("--dry-run", action="store_true")
    release.add_argument("--plan", help="dated folder under experiment/plans (required if ambiguous)")
    release.add_argument("--recovery", type=Path, help="Phase 1 polarizing camouflage evidence")
    release.add_argument("--experiment", help="results project directory name")
    release.add_argument("--run-id", help="immutable release ID (defaults to source directory name)")
    profile = sub.add_parser(
        "profile", parents=[common, policy], help="time sensors, policy forwards and action consumption"
    )
    profile.add_argument("--policies", default="act,diffusion,smolvla", help="comma-separated policy types")
    profile.add_argument("--tools", default="spans,torch,pyspy,nsys", help="passes to run; spans always runs")
    profile.add_argument("--profile-steps", type=int, default=40, help="isolated-phase control steps")
    profile.add_argument("--sense-every", type=int, default=4, help="measure both stacks every N control steps")
    profile.add_argument("--forward-repeats", type=int, default=10, help="forward passes per policy and stack")
    profile.add_argument("--closed-loop-steps", type=int, default=40, help="control steps per closed-loop run")
    profile.add_argument("--warmup", type=int, default=2, help="sensed snapshots before recording")
    profile.add_argument("--device", default="cuda")
    profile.add_argument("--fresh", action="store_true", help="rerun spans-pass phases that already finished")
    profile.add_argument("--report-only", action="store_true", help="only rebuild the charts from saved passes")
    profile.add_argument("--inner", help=argparse.SUPPRESS)
    return parser


def _scene_setup(args, config) -> int:
    """``scenes snap`` rewrites placement.json, ``scenes light`` writes lighting.json
    (lighting_colors.json, or lighting.json with ``--set sensors.room_colors=false``); ``scenes check`` writes scene_checks/scenes.json."""
    import json

    from sensor_sim.paths import output_root
    from sensor_sim.scenes.check import check_room
    from sensor_sim.scenes.placement import load_placement, write_placement
    from sensor_sim.scenes.support import snap_placement
    from sensor_sim.utils.events import event_line

    if args.action == "snap":
        for scene in config.scenes:
            write_placement(scene, snap_placement(scene, load_placement(scene)))
        return 0
    if args.action == "light":
        from sensor_sim.scenes.lighting import calibrate

        for scene in config.scenes:
            calibrate(scene, config.sensors.room_colors)
        return 0
    reports = [check_room(scene) for scene in config.scenes]
    destination = (args.output_dir or output_root()) / "scene_checks" / "scenes.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    for report in reports:
        event_line(
            "scene_check",
            scene=report["scene"],
            passed=report["passed"],
            failures=";".join(report["failures"]),
            warnings=";".join(report["warnings"]),
        )
    event_line("scene_check_done", path=str(destination))
    return 0 if all(report["passed"] for report in reports) else 1


def _config(args):
    from sensor_sim.config import ConfigError, load_config, replace

    path = args.config if args.config is not None else (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    config = load_config(path, args.overrides)
    if args.preset:
        from sensor_sim.presets import apply

        if getattr(args, "version", None):
            raise ConfigError(f"--preset {args.preset} sets the sensor stack; drop --version")
        config = apply(config, args.preset, args.overrides)
        if args.command == "collect":
            if any(o.partition("=")[0].strip() in ("collect.versions", "collect") for o in args.overrides):
                raise ConfigError("--preset conflicts with explicit collection versions")
            config = replace(config, collect={"versions": (config.policy.version,)})
    if args.scenes:
        config = replace(config, scenes=tuple(part for part in args.scenes.split(",") if part))
    if args.backend:
        config = replace(config, sim={"type": args.backend})
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    policy = {}
    if getattr(args, "condition", None):
        policy["condition"] = args.condition
    if getattr(args, "version", None):
        policy["version"] = stack_name(args.version)
    if policy:
        config = replace(config, policy=policy)
    return config


def _run_dir(args, config) -> Path:
    from sensor_sim.utils.run_metadata import latest_run_dir, new_run_dir

    if args.run_dir is not None:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        return args.run_dir.resolve()
    if args.command in NEW_RUN:
        return new_run_dir(config.name, args.output_dir, select_latest=args.command == "collect")
    return latest_run_dir(config.name, args.output_dir)


def _save_run_config(run_dir: Path, config) -> None:
    import yaml

    from sensor_sim.config import to_dict

    config_file = run_dir / "config.yaml"
    try:
        with config_file.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(to_dict(config), handle, sort_keys=False)
    except FileExistsError:
        pass


def _list() -> int:
    from sensor_sim.policies.base import POLICIES
    from sensor_sim.robots.base import ROBOTS
    from sensor_sim.scenes.base import SCENE_SOURCES
    from sensor_sim.sensors.base import SENSOR_BACKENDS, SENSOR_NAMES, SENSORS
    from sensor_sim.sim.base import SIMS
    from sensor_sim.tasks.base import TASKS

    for title, registry in (
        ("robots", ROBOTS),
        ("physics backends", SIMS),
        ("scene sources", SCENE_SOURCES),
        ("sensor backends", SENSOR_BACKENDS),
        ("tasks", TASKS),
        ("policies", POLICIES),
    ):
        print(f"{title}: {', '.join(registry.names())}")
    print(f"sensors: {', '.join(sorted(set(SENSOR_NAMES) | set(SENSORS.names())))}")
    return 0


def _publish(run_dir: Path, experiment: str, *, plan=None, recovery=None, dry_run=False, run_id=None) -> int:
    from sensor_sim.paths import results_root
    from sensor_sim.publication import publish

    if Path(experiment).name != experiment or experiment in {"", "..", "."}:
        raise ValueError("invalid experiment")
    root = results_root() / experiment
    if not plan:
        choices = list((root / "experiment/plans").glob("*/readme.md"))
        if len(choices) != 1:
            raise ValueError("specify --plan with a dated experiment plan")
        plan = choices[0].parent.name
    record = publish(run_dir, root, plan=plan, recovery=recovery, dry_run=dry_run, run_id=run_id)
    event = "release_checked" if dry_run else "run_published"
    print(f"event={event} path={root / 'runs' / record['run_id']} files={len(record['files'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.command == "list":
        return _list()
    if args.command == "profile" and not args.inner:
        return _profile_driver(args, argv)

    from sensor_sim.utils.events import configure_logging

    configure_logging(args.log_level)
    config = _config(args)

    if args.command in STEPS_PHYSICS:
        from sensor_sim.cli.launch import in_isaac, isaac_environment, reexec_under_isaac
        from sensor_sim.envs.factory import needs_isaac

        if needs_isaac(config) and not in_isaac():
            if len(config.scenes) == 1:
                reexec_under_isaac(argv)
            # Kit owns process-global state. Give each room its own Isaac process.
            run_dir = _run_dir(args, config)
            _save_run_config(run_dir, config)
            isaac, env = isaac_environment()
            for scene in config.scenes:
                command = [str(isaac), "-m", "sensor_sim", *argv, "--run-dir", str(run_dir), "--scenes", scene]
                result = subprocess.run(command, env=env, check=False)
                if result.returncode:
                    return result.returncode
            return 0

    if args.command == "scenes":
        from sensor_sim.scenes.base import SCENE_SOURCES

        if args.action in ("snap", "check", "light"):
            return _scene_setup(args, config)
        layout = SCENE_SOURCES.get(config.scene_source)()

        for scene in config.scenes:
            if args.action == "build":
                layout.build(scene)
            elif args.action == "read":
                layout.read(scene)
            elif args.action == "export":
                layout.export(scene)
            else:
                from sensor_sim.paths import output_root

                layout.fit_check(scene, (args.output_dir or output_root()) / "fit_check")
        return 0

    from sensor_sim.config import to_dict
    from sensor_sim.runs import RunLayout
    from sensor_sim.utils.run_metadata import RunRecord
    from sensor_sim.utils.seeding import seed_everything

    if args.command == "publish-run":
        return _publish(
            args.run_dir or _run_dir(args, config),
            args.experiment or config.name,
            plan=args.plan,
            recovery=args.recovery,
            dry_run=args.dry_run,
            run_id=args.run_id,
        )
    run_dir = _run_dir(args, config)
    run = RunLayout(run_dir)
    print(f"event=run_dir path={run_dir}", flush=True)
    _save_run_config(run_dir, config)

    command = f"{args.command} {getattr(args, 'action', '')}".strip()
    checkpoints = []
    with RunRecord(run_dir, command, to_dict(config), config.seed):
        seed_everything(config.train_seed if args.command == "train" else config.seed)
        if args.command == "report":
            from sensor_sim.eval.report import write_report

            write_report(config, run)
            return 0
        for scene in config.scenes:
            if args.command == "sensors":
                from sensor_sim.envs.rollouts import sensor_check

                sensor_check(config, run, scene)
            elif args.command == "smoke":
                from sensor_sim.envs.rollouts import smoke

                smoke(config, run, scene)
            elif args.command == "collect":
                from sensor_sim.envs.rollouts import collect

                collect(config, run, scene)
            elif args.command == "train":
                from sensor_sim.training.trainer import train

                checkpoints.append(train(config, run, scene))
            elif args.command == "eval":
                from sensor_sim.eval.evaluate import evaluate

                evaluate(config, run, scene)
            elif args.command == "profile":
                from sensor_sim.eval.profile import run_pass

                run_pass(config, run, scene, args.inner, _profile_options(args))
    for checkpoint in checkpoints:
        shutil.copyfile(run_dir / "run.json", checkpoint / "run.json")
    return 0


def _profile_options(args):
    from sensor_sim.eval.profile import ProfileOptions

    return ProfileOptions(
        policies=tuple(part for part in args.policies.split(",") if part),
        tools=tuple(part for part in args.tools.split(",") if part),
        steps=int(args.profile_steps),
        sense_every=int(args.sense_every),
        forward_repeats=int(args.forward_repeats),
        closed_loop_steps=int(args.closed_loop_steps),
        warmup=int(args.warmup),
        device=args.device,
        resume=not args.fresh,
    )


def _profile_driver(args, argv: list[str]) -> int:
    """Run each pass in its own process (under Isaac, py-spy or nsys as needed), then write the report."""
    from sensor_sim.config import to_dict
    from sensor_sim.eval.profile import drive_passes
    from sensor_sim.eval.profile_report import write_profile_report
    from sensor_sim.runs import RunLayout
    from sensor_sim.utils.events import configure_logging
    from sensor_sim.utils.run_metadata import RunRecord

    configure_logging(args.log_level)
    config = _config(args)
    run_dir = _run_dir(args, config)
    _save_run_config(run_dir, config)
    run = RunLayout(run_dir)
    print(f"event=run_dir path={run_dir}", flush=True)
    options = _profile_options(args)
    base = [token for token in argv if token not in ("--report-only",)]
    # The child gets the same options; --run-dir and --scenes are set per child.
    base = _drop_option(_drop_option(base, "--run-dir"), "--scenes")
    with RunRecord(run_dir, "profile", to_dict(config), config.seed):
        for scene in config.scenes:
            if not args.report_only:
                drive_passes(config, run, scene, options, base)
            write_profile_report(config, run, scene, options)
    return 0


def _drop_option(argv: list[str], name: str) -> list[str]:
    out, skip = [], False
    for token in argv:
        if skip:
            skip = False
            continue
        if token == name:
            skip = True
            continue
        if token.startswith(name + "="):
            continue
        out.append(token)
    return out


def entry() -> None:
    """Console-script entry point: expected failures print ``reason=...`` and exit non-zero."""
    import traceback

    from sensor_sim.config import ConfigError
    from sensor_sim.errors import ClosedLoopError
    from sensor_sim.scenes.placement import PlacementError
    from sensor_sim.utils.registry import RegistryError

    try:
        code = int(main() or 0)
    except (
        ClosedLoopError,
        PlacementError,
        ConfigError,
        RegistryError,
        FileNotFoundError,
        NotImplementedError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        code = 1
    except Exception:
        traceback.print_exc()
        code = 1
    if code != 0:
        sys.stdout.flush()
        sys.stderr.flush()
        from sensor_sim.cli.launch import in_isaac

        if in_isaac():
            # Kit's shutdown ended the process with status 0 after a smoke
            # traceback, so make reported a crash as a pass. Skip it on failure.
            os._exit(code)
    sys.exit(code)
