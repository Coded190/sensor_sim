"""Check the RSS card and refuse a finished pair that the files do not support.

GPU 0 is the only device this driver will use. A Stokes render starts only
when that GPU has 24 GiB free and a Mitsuba scene exists. The 2,000-step
grid is not a finished pair.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/policy/run_rss_card.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.gpu_wait import query_gpus  # noqa: E402
from sensor_sim.policy.place_t_log import event_line  # noqa: E402

NEED_MIB = 24576
CARD_STEPS = 12500
OUT = ROOT / "reports/rss_place_t/deliverables/card_status.json"
MITSUBA_BUILD = Path("/home/cmoore/src/mitsuba3/build/cp312-cp312-linux_x86_64/python")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle/room_scene_manifest.json"


def main() -> None:
    pinned = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    rows = query_gpus()
    chosen = next((row for row in rows if str(row["index"]) == pinned), None)
    free = int(chosen["free_mib"]) if chosen else 0
    ready = chosen is not None and free >= NEED_MIB
    event_line(
        "gpu_wait",
        gpu=pinned,
        free_mib=free,
        need_mib=NEED_MIB,
        status="ready" if ready else "waiting",
    )
    placement = json.loads((ROOT / "reports/rss_place_t/placement.json").read_text(encoding="utf-8"))
    wrist = placement.get("wrist") or {}
    goals = {
        name: record.get("status")
        for name, record in placement.get("rooms", {}).items()
    }
    status = {
        "task_id": "place_t",
        "headline": "unweighted mean over rooms of stokes success minus s0_rgb success",
        "finished_pair_steps": CARD_STEPS,
        "finished_pairs": 0,
        "reason": None if ready and BUNDLE.is_file() else "blocked",
        "gpu0_free_mib": free,
        "gpu0_need_mib": NEED_MIB,
        "mitsuba_python": str(MITSUBA_BUILD),
        "mitsuba_python_present": MITSUBA_BUILD.is_dir(),
        "kitchen_bundle_present": BUNDLE.is_file(),
        "goals": goals,
        "wrist_status": wrist.get("status", "unset"),
        "wrist_pitch_deg": wrist.get("pitch_deg"),
        "items": [
            {"piece": "wrist_still", "status": wrist.get("status", "unset"), "path": "reports/rss_place_t/deliverables/kitchen1_wrist_still.png"},
            {"piece": "stokes_replay_median", "status": "blocked", "reason": "gpu0_below_24gib" if not ready else "bundle_missing"},
            {"piece": "quality_pair", "status": "blocked", "reason": "stokes_frames_missing"},
            {"piece": "interactive_episode", "status": "blocked", "reason": "stokes_scene_missing"},
            {"piece": "dataset_renders", "status": "blocked", "reason": "stokes_scene_missing"},
            {"piece": "act_trains_12500", "status": "not_a_finished_pair", "reason": "smoke_grid_is_2000_steps_on_one_chunk"},
            {"piece": "diffusion_pair", "status": "not_started", "reason": "same_block_as_act"},
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    event_line("card_status", path=str(OUT), wrist=wrist.get("status", "unset"), gpu_status=status["items"][1]["reason"])
    if not ready or not BUNDLE.is_file():
        raise SystemExit("reason=card_blocked")


if __name__ == "__main__":
    main()
