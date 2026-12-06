"""Twenty-four-hour slice: measure, benchmark, then the ACT card.

Kitchen1 and diningroom stay missing until a blend exists. A scene trains
only after its goal is written. RQ2 and RQ3 stay stopped until the kitchen1
goal is written.

    PYTHONPATH=src python scripts/policy/run_rss_slice.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.franka_placement import (  # noqa: E402
    PANDA_URDF,
    ROOMS,
    fingertip_z,
    load_panda,
    measure_surfaces,
    save_topdown,
    surfaces_from_bins,
    wrist_offset,
    write_placement,
)
from sensor_sim.policy.gpu_wait import wait_for_gpu  # noqa: E402
from sensor_sim.policy.place_t_log import event_line  # noqa: E402
from sensor_sim.policy.rss_train import CARD_STEPS, expert_chunk, train_act  # noqa: E402
from sensor_sim.policy.sensor_questions import (  # noqa: E402
    CARD_ROOMS,
    CARD_SEEDS,
    EXTRA_SENSORS,
    goal_is_measured,
    rq_blocked,
    scene_sensor_table,
)

NEED_MIB = 24576


def blends_present() -> dict[str, Path]:
    found = {}
    for name, relative in ROOMS.items():
        path = ROOT / relative
        if path.is_file():
            found[name] = path
        else:
            event_line("measure_place_t", reason="scene_missing", scene=name, path=str(path))
    return found


def measure_ready(names: dict[str, Path]) -> dict:
    model = load_panda()
    wrist = wrist_offset(fingertip_z(model, PANDA_URDF))
    wrist["status"] = "starting_pitch"
    event_line(
        "wrist_offset",
        parent=wrist["parent"],
        translation_m=wrist["translation_m"],
        pitch_deg=wrist["pitch_deg"],
        fingertip_z_m=wrist["fingertip_z_m"],
        wrist_status="starting_pitch",
    )
    rooms = {}
    for name in CARD_ROOMS:
        bins_path = ROOT / "reports/rss_place_t" / name / "upward_bins.json"
        if name not in names or not bins_path.is_file():
            event_line("placement", reason="scene_missing", scene=name)
            continue
        bins = json.loads(bins_path.read_text(encoding="utf-8"))["bins"]
        try:
            surfaces = surfaces_from_bins(bins)
        except ValueError as exc:
            event_line("placement", reason=str(exc).replace("reason=", ""), scene=name)
            rooms[name] = {"status": "unset", "reason": str(exc).replace("reason=", "")}
            continue
        measured = measure_surfaces(model, surfaces)
        rooms[name] = measured
        if measured.get("reason") != "unreachable":
            save_topdown(
                ROOT / "reports/rss_place_t" / name / "topdown.png",
                surfaces["support"]["centroids"],
                measured["base_position_m"][:2],
                measured["goal_position_m"][:2],
            )
    write_placement(ROOT / "reports/rss_place_t/placement.json", rooms, wrist)
    return rooms


def main() -> None:
    present = blends_present()
    rooms = measure_ready(present)
    kitchen1 = rooms.get("kitchen1")
    if rq_blocked(kitchen1):
        event_line("policy_rq", reason="goal_unset", scene="kitchen1", rq="rq2,rq3")
    trainable = [name for name in CARD_ROOMS if goal_is_measured(rooms.get(name))]
    # 24 GiB is the Mitsuba still budget. That still is not wired, and neither
    # GPU had 24 GiB free. The ACT batch fits in 8 GiB, which is what this wait uses.
    chosen = wait_for_gpu(8192)
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(chosen["index"])
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    event_line("gpu_wait", status="ready", gpu=chosen["index"], device=str(device))
    scene_name = trainable[0] if trainable else "ultramodern"
    calibration = train_act(scene=scene_name, condition="s0_rgb", seed=0, steps=50, device=device)
    step_seconds = calibration["step_seconds"]
    metrics_path = ROOT / "reports/rss_place_t/benchmarks/ultramodern/metrics.json"
    if metrics_path.is_file():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        arrivals = [
            float(row["arrival_s"])
            for row in payload.get("records", [])
            if row.get("version") == "physical" and isinstance(row.get("arrival_s"), (int, float))
        ]
        forward_s = step_seconds
        if arrivals and forward_s < min(arrivals):
            event_line(
                "policy_select",
                policy="smolvla",
                reason="act_faster_than_sensors",
                act_s=forward_s,
                sensor_s=min(arrivals),
            )
            lerobot = Path("/home/cmoore/moore/lerobot/.venv/bin/python")
            if not lerobot.is_file():
                event_line("policy_forward", policy="smolvla", reason="lerobot_missing")
    conditions = ["s0_rgb", "stokes", *EXTRA_SENSORS]
    n_trains = len(trainable) * len(CARD_SEEDS) * len(conditions)
    train_hours = n_trains * CARD_STEPS * step_seconds / 3600.0
    seeds = CARD_SEEDS
    if train_hours > 24.0:
        seeds = (0, 1)
        event_line("train_plan", reason="drop_seed_2", train_hours=train_hours, seeds="0,1")
    event_line("train_plan", n_trains=len(trainable) * len(seeds) * len(conditions), step_seconds=step_seconds, train_hours=train_hours)
    if not trainable:
        event_line(
            "train",
            reason="no_measured_goal",
            task_id="place_t",
            kitchen1="scene_missing",
            diningroom="scene_missing",
            ultramodern=rooms.get("ultramodern", {}).get("reason", "missing"),
        )
        return
    rows = []
    rgb_states: dict[tuple[str, int], dict] = {}
    for scene in trainable:
        record = rooms[scene]
        expert = expert_chunk(record["goal_position_m"], record["base_position_m"], record["goal_yaw_rad"])
        for seed in seeds:
            rgb_run = train_act(
                scene=scene, condition="s0_rgb", seed=seed, steps=CARD_STEPS, device=device, expert=expert
            )
            rgb_states[(scene, seed)] = rgb_run.pop("state")
            rows.append(rgb_run)
            for condition in conditions[1:]:
                run = train_act(
                    scene=scene,
                    condition=condition,
                    seed=seed,
                    steps=CARD_STEPS,
                    device=device,
                    rgb_state=rgb_states[(scene, seed)],
                    expert=expert,
                )
                run.pop("state", None)
                rows.append(run)
    table = scene_sensor_table(rows)
    destination = ROOT / "reports/rss_place_t/scores.json"
    destination.write_text(json.dumps({"rows": rows, "table": table}, indent=2) + "\n", encoding="utf-8")
    event_line(
        "scores",
        path=str(destination),
        headline=table["headline_stokes_minus_s0"],
        scenes_in_headline=table["scenes_in_headline"],
        predicate="integrated_chunk",
    )


if __name__ == "__main__":
    main()
