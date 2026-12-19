"""Closed-loop procedures that step a physics backend: collect, smoke check and sensor check."""

from __future__ import annotations

import json
import shutil
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from sensor_sim.config import ExperimentConfig, to_dict
from sensor_sim.envs.capture import capture_plan, streams
from sensor_sim.envs.closed_loop import collect_episode
from sensor_sim.envs.factory import make_env, make_sensor_session, make_task
from sensor_sim.envs.timing import CONTROL_TICKS, chunk_budget_s, policy_budget_s, realtime_chunk_ok, realtime_replan_ok
from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval.stats import latency_summary
from sensor_sim.runs import RunLayout
from sensor_sim.sensors.base import STEREO_BASELINE_M
from sensor_sim.sensors.measurements import require_policy_rgb, sensor_report
from sensor_sim.sensors.methods import PHYSICAL
from sensor_sim.sensors.policy_inputs import LAYOUT_VERSION
from sensor_sim.sensors.stream import SensorSession, SensorStream
from sensor_sim.sim.base import PhysicsBackend
from sensor_sim.utils.events import event_line
from sensor_sim.utils.files import atomic_path, write_json

# The scripted push first touches the T after 46 to 65 control steps, depending on the room.
SMOKE_STEPS = 80
SMOKE_SPP = 1
# The T must be at rest after the settle ticks, and must not move more than
# 5 cm in a step that has no hand contact. A thrown T read 1.3 m/s and ~1 m
# per step. SMOKE_CONTACT_N is the sensor force threshold the backend logs at.
SMOKE_T_SETTLE_SPEED_M_S = 0.05
SMOKE_T_FREE_DELTA_M = 0.05
SMOKE_CONTACT_N = 1.0e-4


class CheckFailed(ClosedLoopError):
    """A smoke or sensor check ran but did not pass its gates."""


def timing_actor(config: ExperimentConfig):
    """An untrained policy that reads the first requested condition. Collect times it; the expert drives the arm."""
    from sensor_sim.policies.factory import make_policy

    version = "physical" if "physical" in config.collect.versions else "approximate"
    policy = make_policy(config.policy.type, condition=config.collect.conditions[0], **config.policy.options)
    policy.eval()

    def act(packet, pair):
        batch = policy.observation_batch(packet, pair[version], allow_dark=version == "approximate")
        return policy.select_action(batch)[0].detach().cpu().numpy()

    return act


def collect(config: ExperimentConfig, run: RunLayout, scene: str) -> None:
    """Record expert-labelled episodes with requested sensor stacks measured at every step."""
    with (
        closing(make_env(config, scene)) as env,
        closing(make_sensor_session(config, scene, run=run, job=f"collect-{config.collect.split}")) as session,
    ):
        _collect(config, run, scene, env, session)


def approach_shoves(config: ExperimentConfig, seed: int):
    """The collect disturbance for one episode, or ``None`` when ``collect.disturb_m`` is 0."""
    if config.collect.disturb_m <= 0.0:
        return None
    from sensor_sim.envs.disturb import ApproachShoves

    return ApproachShoves(
        seed,
        offset_m=config.collect.disturb_m,
        steps=config.collect.disturb_steps,
        count=config.collect.disturb_count,
    )


def completion_step(rows: list[dict], task, pose: dict) -> int | None:
    """First control step after which the task's success predicate holds (``None`` if never)."""
    for index, row in enumerate(rows):
        state = {**pose, "position": np.asarray(row["next_t_position"]), "yaw": float(row["next_t_yaw"])}
        if task.success(state):
            return index
    return None


class PartialDemos:
    """Finished attempts of a collect that has not ended, so a renderer crash costs one episode and not all of them.

    An episode depends only on its seed and the config: seeds 5 and 12 gave the same completion step and
    coverage in a fresh process as in a long collect. The folder name holds a hash of the settings, so
    attempts made with other settings are never reused.
    """

    def __init__(self, config: ExperimentConfig, folder: Path, provenance: dict | None = None) -> None:
        settings = to_dict(config)
        for key in ("name", "train", "eval"):
            settings.pop(key, None)
        for key in ("episodes", "max_attempts"):
            settings["collect"].pop(key)
        text = json.dumps([LAYOUT_VERSION, settings, provenance], sort_keys=True, default=str)
        self.folder = folder / sha256(text.encode()).hexdigest()[:16]

    def load(self, attempt: int) -> tuple[dict, list[dict], dict | None] | None:
        """The summary entry, rows and images (``None`` for a dropped episode), or ``None`` if not finished."""
        record = self.folder / f"{attempt:04d}.json"
        if not record.is_file():
            return None
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["entry"]["episode"] is None:
            return saved["entry"], [], None
        with np.load(record.with_suffix(".npz")) as arrays:
            return saved["entry"], saved["rows"], {key: arrays[key] for key in arrays.files}

    def save(self, attempt: int, entry: dict, rows: list[dict], images: dict) -> None:
        record = self.folder / f"{attempt:04d}.json"
        kept = entry["episode"] is not None
        if kept:
            with atomic_path(record.with_suffix(".npz")) as partial:
                np.savez(partial, **images)
        # Written last: the record marks the attempt as complete.
        write_json(record, {"entry": entry, "rows": rows if kept else []})

    def clear(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)


def _collect(
    config: ExperimentConfig,
    run: RunLayout,
    scene: str,
    env: PhysicsBackend,
    session: SensorSession,
    *,
    frozen_seeds: tuple[int, ...] | None = None,
) -> None:
    """Collect until ``collect.episodes`` episodes are kept; with ``require_success`` failures are dropped."""
    folder = {"train": run.episodes, "heldout": run.heldout, "probe_validation": run.probe_validation}[
        config.collect.split
    ](scene)
    from sensor_sim.scenes.provenance import require_provenance, scene_provenance

    provenance = scene_provenance(config, scene)
    folder.mkdir(parents=True, exist_ok=True)
    plan = capture_plan(config)
    previous = folder / "collect_summary.json"
    if previous.is_file():
        record = json.loads(previous.read_text())
        old = record.get("capture")
        if (old and any(old.get(k) != v for k, v in plan.items())) or (
            not old
            and (config.collect.versions != ("approximate", "physical") or config.collect.conditions != ("all",))
        ):
            raise ClosedLoopError("reason=capture_mismatch")
        require_provenance(provenance, record.get("provenance"), previous, required=config.require_scene_provenance)
    actor = timing_actor(config)
    task = make_task(config)
    wanted = int(config.collect.episodes)
    require = bool(config.collect.require_success)
    attempts = int(config.collect.max_attempts) or 3 * wanted
    partial_demos = PartialDemos(config, run.root / "collect_partial" / folder.parent.name / scene, provenance)
    if frozen_seeds is not None:
        from sensor_sim.sim.directional import splits

        key = {"train": "train_pool", "heldout": "probe_test", "probe_validation": "probe_validation"}[
            config.collect.split
        ]
        lo, hi = splits(config.task.sampler)["screen_dev" if config.task.development_starts else key]
        if (
            not config.task.sampler
            or len(frozen_seeds) != wanted
            or len(set(frozen_seeds)) != wanted
            or any(not lo <= i <= hi for i in frozen_seeds)
        ):
            raise ValueError("invalid frozen split")
        attempts = wanted
        partial_demos.folder /= sha256(json.dumps(frozen_seeds).encode()).hexdigest()[:16]
    all_rows: list[dict] = []
    kept_images: list[dict] = []
    summary = []
    for attempt in range(attempts if require else wanted):
        if len(kept_images) == wanted:
            break
        seed = config.seed + attempt
        if config.task.sampler:
            from sensor_sim.sim.directional import split_seed

            split = {"train": "train_pool", "heldout": "probe_test", "probe_validation": "probe_validation"}
            seed = split_seed(
                "screen_dev" if config.task.development_starts else split[config.collect.split],
                attempt,
                config.task.sampler,
            )
        if frozen_seeds is not None:
            seed = frozen_seeds[attempt]
        saved = partial_demos.load(attempt)
        if saved is not None:
            entry, rows, images = saved
            if entry["seed"] != seed:
                raise ClosedLoopError("reason=partial_seed_mismatch")
            summary.append(entry)
            if images is not None:
                all_rows.extend(dict(row, episode=entry["episode"], seed=seed) for row in rows)
                kept_images.append(images)
            event_line("collect_resumed", scene=scene, attempt=attempt, seed=seed, kept=int(images is not None))
            continue
        session.begin_episode(seed)
        rows, images = collect_episode(
            env,
            version="physical",
            steps=int(config.collect.steps),
            seed=seed,
            session=session,
            policy=actor,
            versions=config.collect.versions,
            sensors=streams(config.collect.conditions),
            expert=task.expert_action,
            disturb=approach_shoves(config, seed),
        )
        pose = env.predicate_pose()
        success = bool(task.success(pose))
        metrics = task.metrics(pose)
        done_at = completion_step(rows, task, pose)
        keep = success or not require
        episode = len(kept_images) if keep else None
        summary.append(
            {
                **({"start": env.episode_start} if config.task.sampler else {}),
                "attempt": attempt,
                "seed": seed,
                "episode": episode,
                "success": int(success),
                "completion_step": done_at,
                "t_start_m": rows[0]["t_position"],
                "t_start_yaw_rad": rows[0]["t_yaw"],
                **metrics,
            }
        )
        event_line(
            "collect_episode",
            scene=scene,
            attempt=attempt,
            seed=seed,
            episode=-1 if episode is None else episode,
            steps=len(rows),
            success=int(success),
            completion_step=-1 if done_at is None else done_at,
            coverage=metrics.get("coverage"),
            backend=config.sim.type,
            view_matched=1,
        )
        if keep:
            all_rows.extend(dict(row, episode=episode, seed=seed) for row in rows)
            kept_images.append(images)
        partial_demos.save(attempt, summary[-1], rows, images)
    successes = sum(item["success"] for item in summary)
    completions = [item["completion_step"] for item in summary if item["completion_step"] is not None]
    report = {
        "scene": scene,
        "input_layout": LAYOUT_VERSION,
        "provenance": provenance,
        "require_success": int(require),
        "steps": int(config.collect.steps),
        "wanted": wanted,
        "kept": len(kept_images),
        "attempts": len(summary),
        "success_rate": successes / max(len(summary), 1),
        "completion_step_max": max(completions, default=None),
        "completion_step_median": float(np.median(completions)) if completions else None,
        "episodes": summary,
    }
    summary_file = folder / "collect_summary.json"
    if len(kept_images) < wanted:
        write_json(summary_file, report, indent=2)
        event_line("collect_short", scene=scene, kept=len(kept_images), wanted=wanted, attempts=len(summary))
        raise CheckFailed(f"reason=collect_success kept={len(kept_images)} wanted={wanted} attempts={len(summary)}")
    stored = {key: np.concatenate([images[key] for images in kept_images]) for key in kept_images[0]}
    report["capture"] = {**plan, "present": sorted(stored)}
    for label in config.collect.versions:
        require_policy_rgb(stored[f"{label}_rgb"])
    if any(int(row["view_matched"]) != 1 for row in all_rows):
        raise ClosedLoopError("reason=view_mismatch")
    destination = folder / "transitions.json"
    arrays = folder / "observations.npz"
    # The summary is written last: the grid and the report read it as "the demos are complete".
    require_provenance(provenance, scene_provenance(config, scene), summary_file, required=True)
    summary_file.unlink(missing_ok=True)
    serial_start = time.perf_counter()
    write_json(destination, all_rows)
    with atomic_path(arrays) as partial:
        np.savez_compressed(partial, **stored)
    from sensor_sim.training.log import dataset_identity

    event_line("collect_serialized", seconds=time.perf_counter() - serial_start)
    report["dataset_sha256"] = dataset_identity(folder)["sha256"]
    write_json(summary_file, report, indent=2)
    partial_demos.clear()
    event_line(
        "collect_done",
        path=str(destination),
        observations=str(arrays),
        rows=len(all_rows),
        backend=config.sim.type,
        success_rate=report["success_rate"],
        **{f"rgb_{v}": float(np.max(stored[f"{v}_rgb"])) for v in config.collect.versions},
    )


def smoke(config: ExperimentConfig, run: RunLayout, scene: str) -> dict:
    """Eighty scripted steps at 1 sample per pixel, then one streamed snapshot. Raises ``CheckFailed`` on a gate."""
    with (
        closing(make_env(config, scene)) as env,
        closing(make_sensor_session(config, scene, spp=SMOKE_SPP, run=run)) as session,
    ):
        return _smoke(config, run, scene, env, session)


def _smoke(config: ExperimentConfig, run: RunLayout, scene: str, env: PhysicsBackend, session: SensorSession) -> dict:
    task = make_task(config)

    def scripted_actor(packet, pair):
        del pair
        return task.expert_action(packet)

    rows, images = collect_episode(
        env, version="physical", steps=SMOKE_STEPS, seed=config.seed, session=session, policy=scripted_actor
    )
    origin = rows[0]["view"]["camera_origin_m"]
    report = {
        "scene": scene,
        "steps": len(rows),
        "spp": SMOKE_SPP,
        "view_matched": int(all(int(row["view_matched"]) == 1 for row in rows)),
        "camera_origin_m": origin,
        "snapshot_id": rows[0]["view"]["snapshot_id"],
        "physics_step": rows[0]["physics_step"],
        "next_physics_step": rows[0]["next_physics_step"],
        "physics_ticks": [int(row["next_physics_step"]) - int(row["physics_step"]) for row in rows],
        "rgb_approximate_max": float(np.max(images["approximate_rgb"])),
        "rgb_physical_max": float(np.max(images["physical_rgb"])),
        "polarization_abs_max": float(
            np.max(np.abs(images["approximate_polarization"] - images["physical_polarization"]))
        ),
        "hand_delta_m": [float(row["hand_delta_m"]) for row in rows],
        "t_delta_m": [float(row["t_delta_m"]) for row in rows],
        # rows[0] is observed right after reset, so its speed is the settle speed.
        "t_settle_speed_m_s": float(rows[0]["t_speed_m_s"]),
        "hand_contact_n": [float(row["hand_contact_n"]) for row in rows],
        "joint_names": list(env.packet()["state_names"]),
        "itof_shape": list(images["physical_itof"].shape),
        "event_packet_shape": list(images["physical_events_packet"].shape),
        "imu_max_abs": float(np.max(np.abs(images["physical_imu"]))),
        "stereo_baseline_m": rows[0]["view"].get("stereo_baseline_m"),
        "camera_origins_m": [row["view"]["camera_origin_m"] for row in rows],
        "approximate_seconds": [row["approximate_seconds"] for row in rows],
        "physical_seconds": [row["physical_seconds"] for row in rows],
        "render_seconds": [row["render_seconds"] for row in rows],
        "policy_in_clock": 0,
        "definitions": rows[0]["definitions"],
        "latency_approximate": latency_summary([row["approximate_seconds"] for row in rows]),
        "latency_physical": latency_summary([row["physical_seconds"] for row in rows]),
    }
    physical_defs = rows[0]["definitions"]["physical"]
    # Continuous same-snapshot stream: finish one packet and record both real-time gates.
    stream = SensorStream(session, versions=("approximate", "physical"))
    stream.submit(env.packet())
    t_need = time.perf_counter()
    obs = stream.finish_until_complete()
    age_s = float(time.perf_counter() - obs.kick_wall_s)
    replan_stall_s = float(time.perf_counter() - t_need)
    stream_report = {
        "snapshot_id": obs.snapshot_id,
        "produce_s": float(obs.produce_s),
        "age_s": age_s,
        "replan_stall_s": replan_stall_s,
        "chunk_budget_s": chunk_budget_s("act"),
        "policy_budget_s": policy_budget_s(),
        "realtime_chunk": realtime_chunk_ok(age_s, "act"),
        "realtime_replan": realtime_replan_ok(replan_stall_s),
        "same_snapshot": int(obs.pair["view"]["snapshot_id"] == obs.snapshot_id),
        "stream": "continuous_same_snapshot",
    }
    report["stream"] = stream_report
    event_line(
        "smoke_stream",
        scene=scene,
        snapshot_id=obs.snapshot_id,
        produce_s=obs.produce_s,
        age_s=age_s,
        replan_stall_s=replan_stall_s,
        realtime_chunk=stream_report["realtime_chunk"],
        realtime_replan=stream_report["realtime_replan"],
    )
    free_deltas = [
        delta
        for delta, force in zip(report["t_delta_m"], report["hand_contact_n"], strict=True)
        if force < SMOKE_CONTACT_N
    ]
    event_line(
        "smoke_t_rest",
        scene=scene,
        settle_speed_m_s=report["t_settle_speed_m_s"],
        settle_limit_m_s=SMOKE_T_SETTLE_SPEED_M_S,
        free_steps=len(free_deltas),
        free_delta_max_m=max(free_deltas, default=0.0),
        free_limit_m=SMOKE_T_FREE_DELTA_M,
    )
    free_steps_rest = all(delta < SMOKE_T_FREE_DELTA_M for delta in free_deltas)
    gates = {
        "view_matched": report["view_matched"] == 1,
        "physics_ticks": set(report["physics_ticks"]) == {CONTROL_TICKS},
        "rgb_approximate_lit": report["rgb_approximate_max"] > 1e-8,
        "rgb_physical_lit": report["rgb_physical_max"] > 1e-8,
        "policy_not_in_clock": report["policy_in_clock"] == 0,
        "hand_step": max(report["hand_delta_m"]) <= 1.2,
        "t_moves": max(report["t_delta_m"]) > 0.0,
        "t_settles": report["t_settle_speed_m_s"] < SMOKE_T_SETTLE_SPEED_M_S,
        "t_rests_untouched": free_steps_rest,
        "joint_names": tuple(report["joint_names"])[:7] == tuple(f"panda_joint{index}" for index in range(1, 8)),
        "definitions": physical_defs == {name: PHYSICAL[name] for name in physical_defs},
        "itof_channels": int(images["physical_itof"].shape[1]) == 3,  # sensors/policy_inputs.py
        "event_columns": int(images["physical_events_packet"].shape[-1]) == 4,
        "stereo_baseline": abs(float(report["stereo_baseline_m"]) - STEREO_BASELINE_M) < 1e-6,
        "imu_nonzero": report["imu_max_abs"] > 0.0,
        "stream_same_snapshot": stream_report["same_snapshot"] == 1,
    }
    failed = [name for name, passed in gates.items() if not passed]
    ready = not failed
    report["failed_gates"] = failed
    report["checks_passed"] = int(ready)
    destination = run.checks(scene) / "smoke.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    event_line("smoke_done", path=str(destination), ready=int(ready), view_matched=report["view_matched"])
    if not ready:
        raise CheckFailed(f"reason=smoke_failed gates={','.join(failed)}")
    return report


def sensor_check(config: ExperimentConfig, run: RunLayout, scene: str) -> dict:
    """One wrist film at 1 sample per pixel from the kinematic backend; reports every sensor."""
    from sensor_sim.sensors.methods import APPROXIMATE

    with (
        closing(make_env(config, scene, backend="fake")) as env,
        closing(make_sensor_session(config, scene, spp=SMOKE_SPP, run=run)) as session,
    ):
        pair = session.measure_pair(env.packet())
    reports = {label: sensor_report(pair[label]) for label in ("approximate", "physical")}
    expected = {"approximate": APPROXIMATE, "physical": PHYSICAL}
    mismatches = []
    for label, table in expected.items():
        for name, definition in table.items():
            got = reports[label][name]["definition"]
            if got != definition or not reports[label][name]["finite"]:
                mismatches.append(f"{label}.{name}:{got}")
    ready = (
        not mismatches
        and reports["physical"]["polarization"]["max_abs"] > 0.0
        and reports["physical"]["stereo"]["max_abs"] > 0.0
        and reports["physical"]["itof"]["max_abs"] > 0.0
    )
    payload = {
        "closed_loop": 0,
        "scene": scene,
        "view": pair["view"],
        "view_matched": 1,
        "reports": reports,
        "definition_mismatch": mismatches,
        "sensors_ready": int(ready),
        "note": "events and imu may be zero on this single static pose. stereo, itof, and polarization must be finite.",
    }
    destination = run.checks(scene) / "sensors.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    event_line("sensors_ready", path=str(destination), ready=int(ready), mismatch=",".join(mismatches))
    if not ready:
        raise CheckFailed("reason=sensor_not_ready")
    return payload
