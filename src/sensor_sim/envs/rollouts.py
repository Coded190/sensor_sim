"""Closed-loop procedures that step a physics backend: collect, smoke check and sensor check."""

from __future__ import annotations

import json
import time
from contextlib import closing

import numpy as np

from sensor_sim.config import ExperimentConfig
from sensor_sim.envs.closed_loop import collect_episode
from sensor_sim.envs.factory import make_env, make_sensor_session, make_task
from sensor_sim.envs.timing import CONTROL_TICKS, chunk_budget_s, policy_budget_s, realtime_chunk_ok, realtime_replan_ok
from sensor_sim.errors import ClosedLoopError
from sensor_sim.eval.stats import latency_summary
from sensor_sim.runs import RunLayout
from sensor_sim.sensors.measurements import require_policy_rgb, sensor_report
from sensor_sim.sensors.stream import SensorSession, SensorStream
from sensor_sim.sim.base import PhysicsBackend
from sensor_sim.utils.events import event_line

SMOKE_STEPS = 8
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
    """An untrained policy that reads every sensor. Collect times it; the expert drives the arm."""
    from sensor_sim.policies.factory import make_policy

    policy = make_policy(config.policy.type, condition="all", **config.policy.options)
    policy.eval()

    def act(packet, pair):
        batch = policy.observation_batch(packet, pair["physical"])
        return policy.select_action(batch)[0].detach().cpu().numpy()

    return act


def collect(config: ExperimentConfig, run: RunLayout, scene: str) -> None:
    """Record expert-labelled episodes with both sensor stacks measured at every step."""
    with closing(make_env(config, scene)) as env, closing(make_sensor_session(config, scene, run=run)) as session:
        _collect(config, run, scene, env, session)


def _collect(config: ExperimentConfig, run: RunLayout, scene: str, env: PhysicsBackend, session: SensorSession) -> None:
    folder = run.episodes(scene)
    folder.mkdir(parents=True, exist_ok=True)
    actor = timing_actor(config)
    expert = make_task(config).expert_action
    all_rows = []
    stored = None
    for episode in range(int(config.collect.episodes)):
        if episode:
            session.begin_episode()
        rows, images = collect_episode(
            env,
            version="physical",
            steps=int(config.collect.steps),
            seed=config.seed + episode,
            session=session,
            policy=actor,
            expert=expert,
        )
        all_rows.extend(dict(row, episode=episode) for row in rows)
        stored = (
            images if stored is None else {key: np.concatenate([stored[key], value]) for key, value in images.items()}
        )
        event_line(
            "collect_episode", scene=scene, episode=episode, steps=len(rows), backend=config.sim.type, view_matched=1
        )
    assert stored is not None
    for label in ("fast", "physical"):
        require_policy_rgb(stored[f"{label}_rgb"])
    if any(int(row["view_matched"]) != 1 for row in all_rows):
        raise ClosedLoopError("reason=view_mismatch")
    destination = folder / "transitions.json"
    arrays = folder / "observations.npz"
    destination.write_text(json.dumps(all_rows) + "\n", encoding="utf-8")
    np.savez_compressed(arrays, **stored)
    event_line(
        "collect_done",
        path=str(destination),
        observations=str(arrays),
        rows=len(all_rows),
        backend=config.sim.type,
        rgb_fast=float(np.max(stored["fast_rgb"])),
        rgb_physical=float(np.max(stored["physical_rgb"])),
    )


def smoke(config: ExperimentConfig, run: RunLayout, scene: str) -> dict:
    """Eight scripted steps at 1 sample per pixel, then one streamed snapshot. Raises ``CheckFailed`` on a gate."""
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
        "physics_ticks": int(rows[0]["next_physics_step"]) - int(rows[0]["physics_step"]),
        "rgb_fast_max": float(np.max(images["fast_rgb"])),
        "rgb_physical_max": float(np.max(images["physical_rgb"])),
        "polarization_abs_max": float(np.max(np.abs(images["fast_polarization"] - images["physical_polarization"]))),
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
        "fast_seconds": [row["fast_seconds"] for row in rows],
        "physical_seconds": [row["physical_seconds"] for row in rows],
        "render_seconds": [row["render_seconds"] for row in rows],
        "policy_in_clock": 0,
        "definitions": rows[0]["definitions"],
        "latency_fast": latency_summary([row["fast_seconds"] for row in rows]),
        "latency_physical": latency_summary([row["physical_seconds"] for row in rows]),
    }
    physical_defs = rows[0]["definitions"]["physical"]
    # Continuous same-snapshot stream: finish one packet and record both real-time gates.
    stream = SensorStream(session, versions=("fast", "physical"))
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
    # One closed-loop step may cover several 5 cm track slices, so physics_ticks
    # is a positive multiple of CONTROL_TICKS, not always exactly one slice.
    ready = (
        report["view_matched"] == 1
        and report["physics_ticks"] >= CONTROL_TICKS
        and report["physics_ticks"] % CONTROL_TICKS == 0
        and report["rgb_fast_max"] > 1e-8
        and report["rgb_physical_max"] > 1e-8
        and report["policy_in_clock"] == 0
        and max(report["hand_delta_m"]) <= 1.2
        and max(report["t_delta_m"]) > 0.0
        and report["t_settle_speed_m_s"] < SMOKE_T_SETTLE_SPEED_M_S
        and all(
            delta < SMOKE_T_FREE_DELTA_M
            for delta, force in zip(report["t_delta_m"], report["hand_contact_n"], strict=True)
            if force < SMOKE_CONTACT_N
        )
        and tuple(report["joint_names"])[:7]
        == (
            "panda_joint1",
            "panda_joint2",
            "panda_joint3",
            "panda_joint4",
            "panda_joint5",
            "panda_joint6",
            "panda_joint7",
        )
        and physical_defs["imu"] == "visionsim_emulate_imu"
        and physical_defs["itof"] == "visionsim_simulate_measurements"
        and physical_defs["events"] == "visionsim_generate_events"
        and physical_defs["stereo"] == "mitsuba_stereo_pair"
        and int(images["physical_itof"].shape[1]) == 4
        and int(images["physical_events_packet"].shape[-1]) == 4
        and abs(float(report["stereo_baseline_m"]) - 0.065) < 1e-6
        and report["imu_max_abs"] > 0.0
        and stream_report["same_snapshot"] == 1
    )
    report["checks_passed"] = int(ready)
    destination = run.checks(scene) / "smoke.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    event_line("smoke_done", path=str(destination), ready=int(ready), view_matched=report["view_matched"])
    if not ready:
        raise CheckFailed("reason=smoke_failed")
    return report


def sensor_check(config: ExperimentConfig, run: RunLayout, scene: str) -> dict:
    """One wrist film at 1 sample per pixel from the kinematic backend; reports every sensor."""
    from sensor_sim.sensors.methods import FAST, PHYSICAL

    with (
        closing(make_env(config, scene, backend="fake")) as env,
        closing(make_sensor_session(config, scene, spp=SMOKE_SPP, run=run)) as session,
    ):
        pair = session.measure_pair(env.packet())
    reports = {label: sensor_report(pair[label]) for label in ("fast", "physical")}
    expected = {"fast": FAST, "physical": PHYSICAL}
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
