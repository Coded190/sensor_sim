"""Timing profile of the closed loop: sensors, policy forward passes and action consumption.

``sensor-sim profile`` runs one or more *passes*. Each pass is a separate
process (under Isaac when ``sim.type`` needs it), so py-spy and Nsight Systems
can wrap it from the outside:

| Pass    | Tool around the process | Phases inside                               |
|---------|-------------------------|---------------------------------------------|
| spans   | none                    | isolated, closed_loop (headline numbers)    |
| torch   | none                    | torch.profiler around the forward passes    |
| pyspy   | ``py-spy record``       | isolated (short)                            |
| nsys    | ``nsys profile``        | isolated (short), closed_loop for one policy |

Every pass enables the span profiler (``sensor_sim.utils.profiler``), so the
same stage names appear as spans, NVTX ranges and torch.profiler labels.

Phases:

- **isolated**: the stages run one after another with CUDA synchronized at each
  span edge. Every ``sense_every`` control steps (and whenever the action queue is
  empty) both sensor stacks are measured, then every policy runs
  ``forward_repeats`` forward passes on each stack. The first policy's chunk
  drives the arm. This gives per-component costs without contention.
- **closed_loop**: the evaluation loop of ``eval.evaluate`` with a stream that
  renders only the policy's own stack, so stalls and observation age are those
  of real operation with that stack.
- **torch**: ``torch.profiler`` over 27 forwards per policy and stack.

Outputs go to ``<run>/profile/<pass>/`` and ``<run>/profile/raw/<tool>/``;
``profile_report.write_profile_report`` turns them into ``<run>/report/profile/``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sensor_sim.config import ExperimentConfig
from sensor_sim.envs.timing import CONTROL_HZ, action_steps_for_policy
from sensor_sim.runs import RunLayout
from sensor_sim.utils.events import event_line
from sensor_sim.utils.profiler import Profiler, set_profiler, span
from sensor_sim.utils.timeline import TimelineRecorder, set_timeline

PASSES = ("spans", "torch", "pyspy", "nsys")
VERSIONS = ("physical", "approximate")
# Sensor condition each policy reads. SmolVLA has only an RGB input.
POLICY_CONDITION = {"act": "all", "diffusion": "all", "smolvla": "s0_rgb"}
TORCH_PROFILE_STEPS = 27  # wait 2, warmup 5, active 20


@dataclass(frozen=True)
class ProfileOptions:
    policies: tuple[str, ...] = ("act", "diffusion", "smolvla")
    tools: tuple[str, ...] = PASSES
    steps: int = 40  # isolated control steps (spans pass)
    sense_every: int = 4
    forward_repeats: int = 10
    closed_loop_steps: int = 40
    warmup: int = 2  # sensed snapshots before recording (graph record, cuDNN autotune)
    device: str = "cuda"
    pyspy_rate: int = 100
    resume: bool = True  # skip spans-pass phases whose output already exists
    extra: dict = field(default_factory=dict)

    def to_args(self) -> list[str]:
        return [
            "--policies",
            ",".join(self.policies),
            "--profile-steps",
            str(self.steps),
            "--sense-every",
            str(self.sense_every),
            "--forward-repeats",
            str(self.forward_repeats),
            "--closed-loop-steps",
            str(self.closed_loop_steps),
            "--warmup",
            str(self.warmup),
            "--device",
            self.device,
            *([] if self.resume else ["--fresh"]),
        ]


def profile_root(run: RunLayout) -> Path:
    return run.root / "profile"


# ---------------------------------------------------------------------------
# Policies


def load_profile_policies(config: ExperimentConfig, run: RunLayout, scene: str, options: ProfileOptions) -> list:
    """Trained checkpoints from the run; an untrained policy (flagged) when one is missing."""
    import torch

    from sensor_sim.policies.factory import load_policy, make_policy

    device = options.device if (options.device != "cuda" or torch.cuda.is_available()) else "cpu"
    loaded = []
    for kind in options.policies:
        condition = POLICY_CONDITION.get(kind, config.policy.condition)
        checkpoint = run.checkpoint(scene, config.policy.version, condition, kind, config.seed)
        try:
            policy = load_policy(checkpoint, device=device)
            trained = 1
        except FileNotFoundError:
            policy = make_policy(kind, condition=condition)
            policy.to(device)
            policy.eval()
            trained = 0
        policy.profile_trained = trained  # type: ignore[attr-defined]
        event_line("profile_policy", policy=kind, condition=condition, trained=trained, checkpoint=str(checkpoint))
        loaded.append(policy)
    return loaded


def _forward(policy, packet: dict, measurements: dict, version: str) -> tuple[np.ndarray, dict]:
    times: dict[str, float] = {}
    with span("policy", policy.name, version):
        started = time.perf_counter()
        with span("observation_batch"):
            batch = policy.observation_batch(packet, measurements, allow_dark=version == "approximate")
        times["observation_batch_s"] = time.perf_counter() - started
        started = time.perf_counter()
        with span("predict_action_chunk"):
            chunk = policy.predict_action_chunk(batch)
        _sync()
        times["forward_s"] = time.perf_counter() - started
    response = getattr(policy, "last_response", None)
    if policy.name == "smolvla" and response:
        times["worker_forward_s"] = float(response.get("forward_s", 0.0))
        times["ipc_s"] = float(response.get("ipc_s", 0.0))
    return chunk[0].detach().cpu().numpy(), times


def _sync() -> None:
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Per-sensor seconds of one measured pair


def sensor_times(pair: dict) -> dict[str, dict[str, float]]:
    """Seconds to produce each sensor's measurement, per stack: render jobs + its encode.

    Stereo is both eye renders. IMU has no render. ``pack`` is the resize of all
    sensors into policy tensors, kept separate because it is shared.
    """
    from sensor_sim.sensors.measurements import job_frames

    out: dict[str, dict[str, float]] = {"physical": {}, "approximate": {}}
    for name, seconds in (pair.get("sensor_seconds") or {}).items():
        if name in ("imu", "approximate_imu"):
            continue  # legacy key: the whole encode of a stack
        version, sensor, _part = job_frames(str(name))
        out[version][sensor] = out[version].get(sensor, 0.0) + float(seconds)
    for version, clock in (pair.get("encode_seconds") or {}).items():
        for sensor, seconds in clock.items():
            out[version][sensor] = out[version].get(sensor, 0.0) + float(seconds)
    return {version: values for version, values in out.items() if values}


# ---------------------------------------------------------------------------
# Phases


def run_isolated(config, env, session, scene, policies, options: ProfileOptions, steps: int, out: Path) -> dict:
    """Serial, synchronized stages; see the module docstring."""
    from sensor_sim.envs.closed_loop import clip_policy_action

    env.reset(config.seed)
    session.begin_episode()
    for policy in policies:
        policy.reset()
    drive = policies[0]
    drive_version = config.policy.version
    rows: list[dict] = []
    act_rows: list[dict] = []
    queue: deque = deque()
    profiler = Profiler()
    # Warmup: record Mitsuba graphs, compile kernels, start the SmolVLA worker.
    for _ in range(max(0, int(options.warmup))):
        packet = env.packet()
        pair = session.measure_pair(packet)
        for policy in policies:
            for version in VERSIONS:
                _forward(policy, packet, pair[version], version)
    set_profiler(profiler)
    try:
        for step in range(int(steps)):
            with span("control_step", step=step):
                started = time.perf_counter()
                with span("sim", "packet"):
                    packet = env.packet()
                packet_s = time.perf_counter() - started
                if step % max(1, int(options.sense_every)) == 0 or not queue:
                    started = time.perf_counter()
                    with span("sense", step=step):
                        pair = session.measure_pair(packet)
                    row: dict = {
                        "step": step,
                        "snapshot_id": packet["snapshot_id"],
                        "measure_pair_s": time.perf_counter() - started,
                        "sensors": sensor_times(pair),
                        "render_seconds": {k: float(v) for k, v in (pair.get("sensor_seconds") or {}).items()},
                        "pack": {v: float(pair["encode_seconds"][v].get("pack", 0.0)) for v in VERSIONS},
                        "approximate_seconds": float(pair["approximate_seconds"]),
                        "physical_seconds": float(pair["physical_seconds"]),
                        "forwards": {},
                    }
                    for policy in policies:
                        per_version = {}
                        for version in VERSIONS:
                            samples = []
                            for _ in range(max(1, int(options.forward_repeats))):
                                chunk, times = _forward(policy, packet, pair[version], version)
                                samples.append(times)
                                if policy is drive and version == drive_version and not queue:
                                    ta = action_steps_for_policy(policy.name)
                                    queue.extend(np.asarray(action, dtype=np.float32) for action in chunk[:ta])
                            per_version[version] = samples
                        row["forwards"][policy.name] = per_version
                    rows.append(row)
                if not queue:
                    queue.append(np.zeros(5, dtype=np.float32))
                action = clip_policy_action(queue.popleft())
                started = time.perf_counter()
                with span("act", "env.step"):
                    after = env.step(action)
                act_rows.append(
                    {
                        "step": step,
                        "env_step_s": time.perf_counter() - started,
                        "packet_s": packet_s,
                        "sim_s": float(after["time_s"]) - float(packet["time_s"]),
                    }
                )
    finally:
        set_profiler(None)
    written = profiler.write(out / "isolated")
    record = {
        "phase": "isolated",
        "scene": scene,
        "steps": int(steps),
        "sense_every": int(options.sense_every),
        "forward_repeats": int(options.forward_repeats),
        "spp": int(config.sensors.spp),
        "drive_policy": drive.name,
        "trained": {policy.name: int(getattr(policy, "profile_trained", 0)) for policy in policies},
        "snapshots": rows,
        "actions": act_rows,
        "files": {key: str(value) for key, value in written.items()},
    }
    (out / "isolated.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    event_line("profile_isolated", steps=steps, snapshots=len(rows), out=str(out))
    return record


def run_closed_loop(config, env, session, policy, version: str, steps: int, out: Path) -> dict:
    """The evaluation loop with one stack streamed. Writes the Gantt timeline and replan rows."""
    from sensor_sim.envs.closed_loop import clip_policy_action
    from sensor_sim.sensors.stream import SensorStream

    env.reset(config.seed)
    policy.reset()
    session.begin_episode()
    stream = SensorStream(session, versions=(version,))
    # Warm the renderer outside the record: one complete snapshot.
    stream.submit(env.packet())
    stream.finish_until_complete()
    stream = SensorStream(session, versions=(version,))
    ta = action_steps_for_policy(policy.name)
    queue: deque = deque()
    timeline = TimelineRecorder()
    profiler = Profiler()
    replans: list[dict] = []
    step_rows: list[dict] = []
    set_timeline(timeline)
    set_profiler(profiler)
    started_episode = time.perf_counter()
    try:
        for step in range(int(steps)):
            step_started = time.perf_counter()
            with timeline.span("main_loop", f"step_{step}"), span("control_step", step=step):
                live = env.packet()
                stream.submit(live)
                stream.pump(max_grabs=1)
                if not queue:
                    t_need = time.perf_counter()
                    obs = stream.latest_complete()
                    waited = 0
                    if obs is None:
                        with span("wait_for_observation"):
                            obs = stream.finish_until_complete()
                        waited = 1
                    age_s = float(time.perf_counter() - obs.kick_wall_s)
                    policy_started = time.perf_counter()
                    chunk, times = _forward(policy, obs.packet, obs.pair[version], version)
                    timeline.add(
                        "policy", f"sample_chunk_{step}", policy_started, time.perf_counter(), kind=policy.name
                    )
                    queue.extend(np.asarray(action, dtype=np.float32) for action in chunk[:ta])
                    replans.append(
                        {
                            "step": step,
                            "snapshot_id": obs.snapshot_id,
                            "obs_sim_time_s": float(obs.time_s),
                            "sim_time_s": float(live["time_s"]),
                            "age_s": age_s,
                            "produce_s": float(obs.produce_s),
                            "stall_s": float(time.perf_counter() - t_need),
                            "waited_for_complete": waited,
                            "sensors": sensor_times(obs.pair),
                            **times,
                        }
                    )
                action = clip_policy_action(queue.popleft())
                action_started = time.perf_counter()
                with span("act", "env.step"):
                    after = env.step(action)
                sim_s = float(after["time_s"]) - float(live["time_s"])
                timeline.add("action_chunk", f"step_{step}", action_started, time.perf_counter())
                stream.pump(max_grabs=1)
            step_rows.append({"step": step, "wall_s": time.perf_counter() - step_started, "sim_s": sim_s})
    finally:
        set_profiler(None)
        set_timeline(None)
    wall = time.perf_counter() - started_episode
    folder = out / f"closed_loop_{policy.name}_{version}"
    written = profiler.write(folder)
    timeline.write(folder / "timeline.json")
    # Read from the simulator's clock, not from the nominal 50 ms per action.
    sim_time = float(sum(row["sim_s"] for row in step_rows))
    record = {
        "phase": "closed_loop",
        "policy": policy.name,
        "version": version,
        "steps": int(steps),
        "n_action_steps": ta,
        "control_hz": CONTROL_HZ,
        "wall_s": wall,
        "sim_time_s": sim_time,
        "realtime_factor": sim_time / wall if wall > 0 else None,
        "stream_completed": stream.completed,
        "stream_dropped_pending": stream.dropped_pending,
        "replans": replans,
        "steps_wall": step_rows,
        "trained": int(getattr(policy, "profile_trained", 0)),
        "files": {key: str(value) for key, value in written.items()},
    }
    (folder / "closed_loop.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    event_line(
        "profile_closed_loop",
        policy=policy.name,
        version=version,
        steps=steps,
        realtime_factor=record["realtime_factor"],
        replans=len(replans),
    )
    return record


def run_torch(config, env, session, policies, out: Path, raw: Path) -> dict:
    """torch.profiler over the forward passes of each policy, on one measured snapshot per stack."""
    import torch
    from torch._C._profiler import _ExperimentalConfig
    from torch.profiler import ProfilerActivity, profile, schedule

    env.reset(config.seed)
    session.begin_episode()
    packet = env.packet()
    session.measure_pair(packet)  # warm renders; the second pair has a real event history
    env.step(np.zeros(5, dtype=np.float32))
    packet = env.packet()
    pair = session.measure_pair(packet)
    raw.mkdir(parents=True, exist_ok=True)
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
    files: dict[str, dict] = {}
    profiler = Profiler()
    set_profiler(profiler)
    try:
        for policy in policies:
            for version in VERSIONS:
                tag = f"{policy.name}_{version}"
                if policy.name == "smolvla":
                    batch = policy.observation_batch(packet, pair[version], allow_dark=version == "approximate")
                    response = policy.profile_worker(batch, out=raw / tag, repeats=TORCH_PROFILE_STEPS)
                    files[tag] = dict(response.get("files", {}))
                    continue
                for _ in range(3):
                    _forward(policy, packet, pair[version], version)
                with profile(
                    activities=activities,
                    schedule=schedule(wait=2, warmup=5, active=TORCH_PROFILE_STEPS - 7, repeat=1),
                    record_shapes=True,
                    profile_memory=True,
                    with_stack=True,
                    # export_stacks writes an empty file without verbose stacks.
                    experimental_config=_ExperimentalConfig(verbose=True),
                ) as prof:
                    for _ in range(TORCH_PROFILE_STEPS):
                        _forward(policy, packet, pair[version], version)
                        prof.step()
                folder = raw / tag
                folder.mkdir(parents=True, exist_ok=True)
                entry = {"trace": str(folder / f"{tag}_trace.json")}
                prof.export_chrome_trace(entry["trace"])
                for metric in ("self_cuda_time_total", "self_cpu_time_total"):
                    if metric == "self_cuda_time_total" and not torch.cuda.is_available():
                        continue
                    target = folder / f"{tag}_{metric.split('_')[1]}.stacks"
                    try:
                        prof.export_stacks(str(target), metric)
                        entry[metric] = str(target)
                    except Exception as exc:
                        entry[f"{metric}_error"] = str(exc)[:200]
                sort = "self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total"
                table = folder / f"{tag}_top_ops.txt"
                table.write_text(prof.key_averages().table(sort_by=sort, row_limit=25), encoding="utf-8")
                entry["table"] = str(table)
                files[tag] = entry
    finally:
        set_profiler(None)
    profiler.write(out / "torch")
    record = {"phase": "torch", "files": files, "steps": TORCH_PROFILE_STEPS}
    (out / "torch.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


# ---------------------------------------------------------------------------
# One pass (inner process) and the driver (outer process)


def run_pass(config: ExperimentConfig, run: RunLayout, scene: str, name: str, options: ProfileOptions) -> dict:
    """Run the phases of pass ``name`` in this process."""
    from sensor_sim.envs.factory import make_env, make_sensor_session

    out = profile_root(run) / name
    out.mkdir(parents=True, exist_ok=True)
    raw = profile_root(run) / "raw"
    summary: dict = {"pass": name, "scene": scene, "started": time.time(), "versions": _versions()}

    def new_session():
        # One per phase, closed at its end: a phase must not pay for the scenes of an earlier one.
        return closing(make_sensor_session(config, scene, run=run))

    def isolated(steps: int) -> None:
        with new_session() as session:
            run_isolated(config, env, session, scene, policies, options, steps, out)

    def closed_loop(policy, version: str, steps: int) -> None:
        with new_session() as session:
            run_closed_loop(config, env, session, policy, version, steps, out)

    with closing(make_env(config, scene)) as env:
        policies = load_profile_policies(config, run, scene, options)
        try:
            if name == "spans":
                if _done(options, out / "isolated.json"):
                    event_line("profile_phase_skip", phase="isolated", reason="output_exists")
                else:
                    isolated(options.steps)
                for policy in policies:
                    for version in VERSIONS:
                        if _done(options, out / f"closed_loop_{policy.name}_{version}" / "closed_loop.json"):
                            event_line(
                                "profile_phase_skip",
                                phase=f"closed_loop_{policy.name}_{version}",
                                reason="output_exists",
                            )
                            continue
                        closed_loop(policy, version, options.closed_loop_steps)
            elif name == "torch":
                with new_session() as session:
                    run_torch(config, env, session, policies, out, raw / "torch")
            elif name == "pyspy":
                isolated(min(options.steps, 16))
            elif name == "nsys":
                isolated(min(options.steps, 8))
                closed_loop(policies[0], config.policy.version, min(options.closed_loop_steps, 16))
            else:
                raise ValueError(f"unknown profile pass {name}")
        finally:
            for policy in policies:
                close = getattr(policy, "close", None)
                if close is not None:
                    close()
    summary["finished"] = time.time()
    (out / "pass.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _done(options: ProfileOptions, path: Path) -> bool:
    """A phase is complete once its final JSON exists; it is written last."""
    return options.resume and path.is_file()


def _versions() -> dict:
    versions: dict[str, object] = {"python": sys.version.split()[0], "executable": sys.executable}
    for module in ("torch", "mitsuba", "drjit", "numpy"):
        try:
            imported = __import__(module)
            versions[module] = str(getattr(imported, "__version__", "?"))
            if module == "mitsuba":
                versions["mitsuba_file"] = str(imported.__file__)
        except Exception:
            versions[module] = None
    try:
        import mitsuba

        from sensor_sim.sensors.mitsuba.backend import source_mitsuba_build

        versions["mitsuba_reuse_graph"] = bool(source_mitsuba_build(str(mitsuba.__file__)))
    except Exception:
        versions["mitsuba_reuse_graph"] = None
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        versions["gpu"] = torch.cuda.get_device_name(0)
    return versions


def _inner_command(argv_tail: list[str], config: ExperimentConfig) -> tuple[list[str], dict]:
    from sensor_sim.envs.factory import needs_isaac

    if needs_isaac(config):
        from sensor_sim.cli.launch import isaac_environment

        isaac, env = isaac_environment()
        return [str(isaac), "-m", "sensor_sim", *argv_tail], env
    return [sys.executable, "-m", "sensor_sim", *argv_tail], dict(os.environ)


def drive_passes(config: ExperimentConfig, run: RunLayout, scene: str, options: ProfileOptions, base_argv: list[str]):
    """Outer process: one child per pass, wrapped in py-spy or nsys where asked."""
    root = profile_root(run)
    raw = root / "raw"
    results = {}
    for name in PASSES:
        if name not in options.tools and not (name == "spans"):
            continue
        tail = [*base_argv, "--inner", name, "--run-dir", str(run.root), "--scenes", scene]
        command, env = _inner_command(tail, config)
        log = root / name / "pass.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        if name == "pyspy":
            pyspy = shutil.which("py-spy") or str(Path(sys.executable).with_name("py-spy"))
            if not Path(pyspy).is_file():
                results[name] = {"status": "skipped", "reason": "py-spy not installed"}
                continue
            (raw / "pyspy").mkdir(parents=True, exist_ok=True)
            command = [
                pyspy,
                "record",
                "--native",
                "--subprocesses",
                "--rate",
                str(options.pyspy_rate),
                "--format",
                "raw",
                "-o",
                str(raw / "pyspy" / "profile.txt"),
                "--",
                *command,
            ]
        elif name == "nsys":
            nsys = shutil.which("nsys")
            if nsys is None:
                results[name] = {"status": "skipped", "reason": "nsys not found"}
                continue
            (raw / "nsys").mkdir(parents=True, exist_ok=True)
            command = [
                nsys,
                "profile",
                "-t",
                "cuda,nvtx,osrt,cublas,cudnn",
                "--cuda-graph-trace=node",
                "--force-overwrite=true",
                "-o",
                str(raw / "nsys" / "profile"),
                *command,
            ]
        event_line("profile_pass_start", name=name, command=" ".join(command[:6]))
        started = time.perf_counter()
        # Append, so a resumed pass keeps the log of the phases it skips.
        with log.open("a" if options.resume else "w", encoding="utf-8") as handle:
            completed = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
        seconds = time.perf_counter() - started
        status = "ok" if completed.returncode == 0 else f"exit_{completed.returncode}"
        if name == "pyspy" and completed.returncode != 0 and "--native" in command:
            # Native unwinding can fail on some Kit libraries; retry Python-only frames.
            command.remove("--native")
            with log.open("a", encoding="utf-8") as handle:
                handle.write("\nevent=pyspy_retry native=0\n")
                completed = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
            status = ("ok" if completed.returncode == 0 else f"exit_{completed.returncode}") + "_python_frames_only"
        if name == "nsys" and completed.returncode == 0:
            _nsys_stats(raw / "nsys")
        results[name] = {"status": status, "seconds": seconds, "log": str(log)}
        event_line("profile_pass_done", name=name, status=status, seconds=seconds)
    passes = root / "passes.json"
    if options.resume and passes.is_file():
        # A partial rerun (e.g. --tools spans) keeps the status of passes it did not run.
        results = {**json.loads(passes.read_text(encoding="utf-8")), **results}
    passes.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def _nsys_stats(folder: Path) -> None:
    report = folder / "profile.nsys-rep"
    nsys = shutil.which("nsys")
    if nsys is None or not report.is_file():
        return
    for name in ("nvtx_pushpop_trace", "cuda_gpu_trace", "nvtx_sum", "cuda_gpu_kern_sum"):
        subprocess.run(
            [
                nsys,
                "stats",
                "--force-export=true",
                "--report",
                name,
                "--format",
                "csv",
                "-o",
                str(folder / "stats"),
                str(report),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
