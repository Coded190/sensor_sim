"""Closed-loop evaluation with a continuous sensor stream.

Sensors render continuously; when the action queue is empty the policy replans
on the newest complete same-snapshot observation, and its chunk is executed
for ``action_steps_for_policy`` control steps. Each episode is scored by the
task's success predicate and the final distance of the object to its goal.
"""

from __future__ import annotations

import json
import time
from collections import deque
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from sensor_sim.config import ExperimentConfig
from sensor_sim.envs.closed_loop import clip_policy_action
from sensor_sim.envs.factory import make_env, make_sensor_session, make_task
from sensor_sim.envs.timing import (
    CONTROL_HZ,
    CONTROL_TICKS,
    PHYSICS_DT,
    action_steps_for_policy,
    chunk_budget_s,
    free_sensor_s,
    model_call_hz,
    net_forwards_per_chunk,
    policy_budget_s,
    realtime_chunk_ok,
    realtime_replan_ok,
)
from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval.trace import EvalTrace
from sensor_sim.runs import RunLayout
from sensor_sim.sensors.base import ALL_SENSORS, HISTORY_SENSORS, SENSOR_NAMES
from sensor_sim.sensors.measurements import condition_spec, release_sensors
from sensor_sim.sensors.policy_inputs import LAYOUT_VERSION
from sensor_sim.sensors.stream import ObsPacket, SensorSession, SensorStream
from sensor_sim.sim.base import PhysicsBackend
from sensor_sim.training.log import require_layout
from sensor_sim.utils.events import event_line
from sensor_sim.utils.files import write_json
from sensor_sim.utils.timeline import TimelineRecorder, set_timeline

if TYPE_CHECKING:
    from sensor_sim.policies.base import Policy


# Eval episode seeds start here, so eval start poses never repeat a collect seed
# (collect uses ``config.seed + attempt`` with attempt < ``collect.max_attempts``).
EVAL_SEED_OFFSET = 10_000
EVAL_MODES = ("stream", "sync")


def eval_seed(config: ExperimentConfig, episode: int) -> int:
    if config.task.sampler:
        from sensor_sim.sim.directional import split_seed

        return split_seed(
            "screen_dev" if config.task.development_starts else "eval",
            episode + (16 if config.task.development_starts else 0),
            config.task.sampler,
        )
    return int(config.seed) + EVAL_SEED_OFFSET + int(episode)


# The hand has arrived once the pinch is within this height of the T's origin.
ARRIVAL_HEIGHT_M = 0.03


def arrival(packet: dict, step: int) -> dict | None:
    """Where the pinch is relative to the T once it is down at the T's height, else ``None``.

    ``lateral_m`` is along the crossbar; a policy that ignores the T misses by the T's jitter.
    """
    from sensor_sim.tasks.place_t.expert import pinch_world

    pinch = pinch_world(packet["hand_pose"])
    offset = pinch - np.asarray(packet["t_position"], dtype=np.float64)
    if float(offset[2]) > ARRIVAL_HEIGHT_M:
        return None
    yaw = float(packet["t_yaw"])
    return {
        "step": int(step),
        "pinch_m": pinch.tolist(),
        "t_m": np.asarray(packet["t_position"], dtype=np.float64).tolist(),
        "lateral_m": float(offset[0] * np.cos(yaw) + offset[1] * np.sin(yaw)),
    }


def sensors_read(condition: str, session: SensorSession) -> tuple[str, ...]:
    """What a policy of this condition reads. RGB is always read: every policy has the wrist camera."""
    if getattr(session, "extra_sensors", None):
        return ALL_SENSORS  # a plugin sensor may read any of them
    images, use_imu = condition_spec(condition)
    return ("rgb", *images, *(("imu",) if use_imu else ()))


def sync_observation(session: SensorSession, packet: dict, version: str, sensors: tuple[str, ...]) -> ObsPacket:
    """Measure ``sensors`` of ``packet`` now, before physics advances, and wrap it like a stream result."""
    started = time.perf_counter()
    pair = session.measure_pair(packet, versions=(version,), sensors=sensors)
    ready = time.perf_counter()
    sensor_seconds = dict(pair.get("sensor_seconds") or {})
    return ObsPacket(
        packet=packet,
        pair=pair,
        snapshot_id=str(packet["snapshot_id"]),
        physics_step=int(packet["physics_step"]),
        time_s=float(packet["time_s"]),
        kick_wall_s=started,
        ready_wall_s=ready,
        produce_s=float(max(sensor_seconds.values())) if sensor_seconds else 0.0,
        sensor_seconds=sensor_seconds,
    )


def sensor_latency_map(sensor_seconds: dict) -> dict[str, dict[str, float]]:
    """Per-sensor render seconds for the approximate and physical stacks from one snapshot's render clocks.

    A sensor that reads another sensor's render is charged that render: physical
    iToF reads ``rgb``; approximate polarization and approximate iToF read ``approximate_rgb``. So
    the entries are standalone costs and do not sum to the stack. Runs recorded
    before the shared render have their own ``itof``, ``approximate_polarization`` and
    ``approximate_itof`` jobs, which are used when present.
    """

    def first(*names: str) -> float | None:
        for name in names:
            if sensor_seconds.get(name) is not None:
                return sensor_seconds[name]
        return None

    def pair(left: str, right: str) -> float | None:
        if sensor_seconds.get(left) is None or sensor_seconds.get(right) is None:
            return None
        return float(sensor_seconds[left]) + float(sensor_seconds[right])

    physical = {
        "rgb": sensor_seconds.get("rgb"),
        "polarization": sensor_seconds.get("polarization"),
        "stereo": pair("stereo_left", "stereo_right"),
        "itof": first("itof", "rgb"),
        "events": sensor_seconds.get("events"),
        "imu": sensor_seconds.get("imu"),
    }
    approximate = {
        "rgb": sensor_seconds.get("approximate_rgb"),
        "polarization": first("approximate_polarization", "approximate_rgb"),
        "stereo": pair("approximate_stereo_left", "approximate_stereo_right"),
        "itof": first("approximate_itof", "approximate_rgb"),
        "events": sensor_seconds.get("approximate_events"),
        "imu": sensor_seconds.get("approximate_imu", sensor_seconds.get("imu")),
    }
    return {
        "physical": {key: float(value) for key, value in physical.items() if value is not None},
        "approximate": {key: float(value) for key, value in approximate.items() if value is not None},
    }


def check_layout(checkpoint: Path) -> None:
    """Refuse a checkpoint trained on sensor tensors that mean something else than the live ones."""
    for metrics in (checkpoint / "metrics.json", checkpoint / "final" / "metrics.json"):
        if metrics.is_file():
            trained = int(json.loads(metrics.read_text(encoding="utf-8")).get("input_layout", 1))
            require_layout(trained, LAYOUT_VERSION, metrics)
            return


def evaluate(config: ExperimentConfig, run: RunLayout, scene: str) -> dict:
    """Evaluate the trained ``config.policy`` on ``scene``; write and return the eval record."""
    from sensor_sim.policies.factory import load_policy

    version = config.policy.version
    condition = config.policy.condition
    checkpoint = run.checkpoint(scene, version, condition, config.policy.type, config.checkpoint_key)
    from sensor_sim.scenes.provenance import require_provenance, scene_provenance

    check_layout(checkpoint)
    source = scene_provenance(config, scene)
    metrics = checkpoint / "final" / "metrics.json"
    stored = json.loads(metrics.read_text()) if metrics.is_file() else {}
    target_scene = config.eval.target_scene or scene
    require_provenance(
        source,
        stored.get("provenance"),
        metrics,
        required=(config.require_scene_provenance or bool(config.eval.target_scene)),
    )
    shown = config.evaluation_view()
    target = scene_provenance(shown, target_scene)
    if config.eval.target_scene and target["scene_sha256"] != config.eval.target_scene_sha256:
        raise ClosedLoopError(
            f"reason=eval_target_digest_mismatch scene={target_scene} actual={target['scene_sha256']}"
        )
    policy = (
        load_policy(checkpoint) if config.eval.device == "cpu" else load_policy(checkpoint, device=config.eval.device)
    )
    policy.set_missing(config.eval.drop_sensors)
    job = f"eval-{config.policy.type}-{condition}-{version}-seed{config.eval_key}"
    with (
        closing(make_env(config, target_scene)) as env,
        closing(make_sensor_session(shown, target_scene, run=run, job=job)) as session,
    ):
        return _evaluate(config, run, target_scene, policy, env, session, {"source": source, "target": target})


def chunk_deadline(previous_ready: float | None, ready: float, budget: float) -> dict:
    """Local 20 Hz cadence check. The first chunk has no predecessor to consume."""
    if previous_ready is None:
        return {"chunk_interval_s": None, "chunk_late_s": None, "chunk_deadline_missed": None}
    interval = ready - previous_ready
    late = max(0.0, ready - (previous_ready + budget))
    return {"chunk_interval_s": interval, "chunk_late_s": late, "chunk_deadline_missed": late > 0}


def _evaluate(
    config: ExperimentConfig,
    run: RunLayout,
    scene: str,
    policy: Policy,
    env: PhysicsBackend,
    session: SensorSession,
    provenance: dict | None = None,
) -> dict:
    trained = config.policy.version
    version = config.eval.version or trained  # the sensor stack that is measured
    condition = config.policy.condition
    kind = policy.name
    task = make_task(config)
    ta = action_steps_for_policy(kind)
    budget_chunk = chunk_budget_s(kind)
    budget_policy = policy_budget_s()
    mode = str(config.eval.mode)
    if mode not in EVAL_MODES:
        raise ValueError(f"eval.mode={mode!r} expected one of {EVAL_MODES}")
    sync = mode == "sync"
    reads = sensors_read(condition, session)
    every_step = tuple(name for name in reads if name in HISTORY_SENSORS)
    released_names = tuple(name for name in reads if name != "rgb") or ("rgb",)
    scores = []
    timeline = TimelineRecorder()
    trace = EvalTrace()
    set_timeline(timeline)
    for episode in range(int(config.eval.episodes)):
        seed = eval_seed(config, episode)
        initial = env.reset(seed)
        policy.reset(seed)
        session.begin_episode(seed)
        stream = SensorStream(session, versions=("approximate", "physical"))
        sync_snapshots: list[str] = []
        queue: deque[np.ndarray] = deque()
        sensor_seconds = []
        policy_seconds = []
        replan_rows = []
        view_matched = 1
        arrived = None
        previous_ready = None
        loop_start = time.perf_counter()
        for step_i in range(int(config.eval.steps)):
            with timeline.span("main_loop", f"step_{step_i}"):
                # The synchronous snapshot and its preprocessing block an empty queue too.
                t_need = time.perf_counter()
                live = env.packet()
                replanned = not queue
                arrived = arrived or arrival(live, step_i)
                current = None
                if sync:
                    # A plan reads the newest ``n_obs_steps`` steps. On the others only the sensors with a
                    # history are measured, so that events and IMU see every step, as in collect.
                    observed = len(queue) < policy.n_obs_steps
                    if observed or every_step:
                        current = sync_observation(session, live, version, reads if observed else every_step)
                    if observed and current is not None:
                        sync_snapshots.append(current.snapshot_id)
                        step_batch = policy.observation_batch(
                            current.packet, current.pair[version], allow_dark=version == "approximate"
                        )
                else:
                    stream.submit(live)
                    stream.pump(max_grabs=1)
                if not queue:
                    used_finish = 0
                    if sync:
                        assert current is not None  # an empty queue is always an observed step
                        obs = current
                    else:
                        obs = stream.latest_complete()
                        if obs is None:
                            obs = stream.finish_until_complete()
                            used_finish = 1
                    pair = obs.pair
                    measurements = pair[version]
                    released = release_sensors(
                        measurements,
                        t_start=obs.time_s - CONTROL_TICKS * PHYSICS_DT,
                        t_end=obs.time_s,
                        required=released_names if sync else SENSOR_NAMES,
                    )
                    if released["observation"] is None:
                        event_line(
                            "eval_isaac",
                            scene=scene,
                            episode=episode,
                            reason="sync_incomplete",
                            snapshot_id=obs.snapshot_id,
                        )
                        # A sensor fault is not a policy failure: stop instead of scoring the episode 0.
                        raise ClosedLoopError(f"reason=sync_incomplete episode={episode} step={step_i}")
                    if pair["view"]["snapshot_id"] != obs.snapshot_id:
                        view_matched = 0
                    # age_s: wall age of the frozen snapshot when it is consumed.
                    age_s = float(time.perf_counter() - obs.kick_wall_s)
                    produce_s = float(obs.produce_s)
                    policy_started = time.perf_counter()
                    if sync:
                        batch = step_batch
                    else:
                        batch = policy.observation_batch(obs.packet, measurements, allow_dark=version == "approximate")
                    chunk = policy.predict_action_chunk(batch)[0].detach().cpu().numpy()
                    policy_s = float(time.perf_counter() - policy_started)
                    timeline.add(
                        "policy", f"sample_chunk_{step_i}", policy_started, policy_started + policy_s, kind=kind
                    )
                    policy_seconds.append(policy_s)
                    chunk_start = time.perf_counter()
                    for action in chunk[:ta]:
                        queue.append(np.asarray(action, dtype=np.float32))
                    ready = time.perf_counter()
                    deadline = chunk_deadline(previous_ready, ready, budget_chunk)
                    previous_ready = ready
                    timeline.add(
                        "action_chunk",
                        f"enqueue_{step_i}",
                        chunk_start,
                        ready,
                        n_action_steps=ta,
                        free_sensor_s=free_sensor_s(kind, policy_s),
                    )
                    replan_stall_s = ready - t_need
                    mapped = sensor_latency_map(pair.get("sensor_seconds") or {})
                    rt_chunk = realtime_chunk_ok(age_s, kind)
                    rt_replan = realtime_replan_ok(replan_stall_s)
                    replan_rows.append(
                        {
                            "step": step_i,
                            "snapshot_id": obs.snapshot_id,
                            **deadline,
                            "simulation_age_s": float(live["time_s"]) - obs.time_s,
                            "age_at_enqueue_s": ready - obs.kick_wall_s,
                            "snapshot_service_s": obs.ready_wall_s - obs.kick_wall_s,
                            "obs_need_to_consume_s": replan_stall_s,
                            "replan_stall_s": replan_stall_s,
                            "age_s": age_s,
                            "capture_to_action_s": policy_started + policy_s - obs.kick_wall_s,
                            "produce_s": produce_s,
                            "used_finish_until_complete": used_finish,
                            "realtime_chunk": rt_chunk,
                            "realtime_replan": rt_replan,
                            "chunk_budget_s": budget_chunk,
                            "policy_budget_s": budget_policy,
                            "free_sensor_s": free_sensor_s(kind, policy_s),
                            "sensor_seconds": pair.get("sensor_seconds") or {},
                            "per_sensor": mapped,
                            "approximate_seconds": float(pair.get("approximate_seconds", 0.0)),
                            "physical_seconds": float(pair.get("physical_seconds", 0.0)),
                            "policy_seconds": policy_s,
                        }
                    )
                    sensor_seconds.append(
                        float(pair["physical_seconds"] if version == "physical" else pair["approximate_seconds"])
                    )
                    event_line(
                        "eval_replan",
                        scene=scene,
                        episode=episode,
                        step=step_i,
                        policy=kind,
                        n_action_steps=ta,
                        queue=len(queue),
                        snapshot_id=obs.snapshot_id,
                        age_s=age_s,
                        produce_s=produce_s,
                        replan_stall_s=replan_stall_s,
                        realtime_chunk=rt_chunk,
                        realtime_replan=rt_replan,
                        used_finish=used_finish,
                        free_sensor_s=free_sensor_s(kind, policy_s),
                    )
                action = queue.popleft()
                action_t0 = time.perf_counter()
                after = env.step(clip_policy_action(action))
                timeline.add("action_chunk", f"step_{step_i}", action_t0, time.perf_counter())
                # In stream mode the newest image belongs to an earlier step, so none is kept.
                seen = (current.pair[version].get("policy") or {}).get("images", {}).get("rgb") if current else None
                trace.step(step_i, live, action, after, image=seen, replan=replanned)
                if not sync:
                    stream.pump(max_grabs=1)
        loop_seconds = time.perf_counter() - loop_start
        # Exclude history-only sensor updates. Stream counts completions, including unused ones.
        complete = len(sync_snapshots) if sync else stream.completed
        pose = env.predicate_pose()
        success = task.success(pose)
        position_error = task.position_error_m(pose)
        ended = trace.finish(pose, seed)
        scores.append(
            {
                "episode": episode,
                **({"start": initial["episode_start"]} if config.task.sampler else {}),
                "seed": seed,
                "eval_mode": mode,
                "sync_snapshots": sync_snapshots,
                "success": int(success),
                "arrival": arrived,
                **ended,
                **task.metrics(pose),
                "position_error_m": position_error,
                "sensor_seconds": sensor_seconds,
                "policy_seconds": policy_seconds,
                "replans": replan_rows,
                "timing": {
                    "schema": 2,
                    "loop_seconds": loop_seconds,
                    "complete_observations": complete,
                    "observations_per_wall_second": complete / loop_seconds if loop_seconds else None,
                    "mean_observation_age_s": float(np.mean([r["age_s"] for r in replan_rows])),
                    "mean_queue_stall_s": float(np.mean([r["replan_stall_s"] for r in replan_rows])),
                    "chunk_deadlines": len(replan_rows) - 1,
                    "chunk_deadline_misses": sum(bool(r["chunk_deadline_missed"]) for r in replan_rows),
                },
                "n_action_steps": ta,
                "control_hz": CONTROL_HZ,
                "model_call_hz": model_call_hz(kind),
                "observation_budget_s": budget_chunk,
                "chunk_budget_s": budget_chunk,
                "policy_budget_s": budget_policy,
                "free_sensor_s_median": float(np.median([free_sensor_s(kind, s) for s in policy_seconds]))
                if policy_seconds
                else None,
                "net_forwards_per_chunk": net_forwards_per_chunk(kind),
                "view_matched": view_matched,
                "policy_in_clock": 0,
                "stream_completed": stream.completed,
                "stream_dropped_pending": stream.dropped_pending,
            }
        )
        event_line(
            "eval_isaac",
            scene=scene,
            episode=episode,
            success=int(success),
            outcome=ended["outcome"],
            coverage=scores[-1].get("coverage"),
            position_error_m=position_error,
            backend=config.sim.type,
            version=version,
            view_matched=view_matched,
            n_action_steps=ta,
            replans=len(replan_rows),
            stream_completed=stream.completed,
            stream_dropped_pending=stream.dropped_pending,
        )
    set_timeline(None)
    study = "" if config.eval_key == str(config.seed) else f"_seed{config.eval_key}"
    # Study readers group transfers with their source checkpoint. The key pins the target.
    source_scene = config.scenes[0] if config.eval.target_scene else scene
    timeline_path = run.timeline(source_scene, kind, trained, f"{condition}{study}")
    timeline.write(timeline_path)
    event_line("timeline_write", path=str(timeline_path), intervals=len(timeline.intervals))
    trace_path = trace.write(run.trace_file(source_scene, trained, condition, kind, config.eval_key))
    event_line("trace_write", path=str(trace_path), episodes=len(trace.episodes))
    from sensor_sim.training.jobs import evaluation_plan, weights_hash

    final = run.checkpoint(source_scene, trained, condition, kind, config.checkpoint_key) / "final"
    plan = None
    if kind == "act" and provenance and (final / "model.pt").is_file():
        plan = evaluation_plan(config, weights_hash(final), provenance["source"], provenance["target"])
    record = {
        "plan": plan,
        "episodes": scores,
        "device": config.eval.device,
        "provenance": provenance,
        "backend": config.sim.type,
        "version": trained,
        "sensor_version": version,
        "condition": condition,
        "policy": kind,
        "study": {
            "train_seed": config.train_seed,
            "demos": config.train.episodes
            or (
                json.loads((final / "metrics.json").read_text()).get("demos")
                if (final / "metrics.json").is_file()
                else None
            ),
            "modality_dropout": float(config.policy.options.get("modality_dropout", 0.0)),
            "dropped": sorted(config.eval.drop_sensors),
            "challenge": config.eval.challenge or config.sensors.challenge,
        },
        "n_action_steps": ta,
        "control_hz": CONTROL_HZ,
        "model_call_hz": model_call_hz(kind),
        "observation_budget_s": budget_chunk,
        "chunk_budget_s": budget_chunk,
        "policy_budget_s": budget_policy,
        "net_forwards_per_chunk": net_forwards_per_chunk(kind),
        "stream": "same_step_sync" if sync else "continuous_same_snapshot",
        "eval_mode": mode,
        "steps": int(config.eval.steps),
        "eval_seed_offset": eval_seed(config, 0) - int(config.seed),
    }
    destination = run.eval_file(source_scene, trained, condition, kind, config.eval_key)
    write_json(destination, record)
    return record
