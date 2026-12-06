"""Lock the kitchen1 wrist pitch, then write it for every room.

The pitch starts at the aim in ``wrist_offset`` and steps by 5 degrees until
the mark is inside the central 60 percent of the 512 film. The still is a
Workbench render so it does not take GPU 0.

    PYTHONPATH=src python scripts/policy/lock_wrist_pitch.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.franka_placement import (  # noqa: E402
    PANDA_JOINTS,
    PANDA_URDF,
    base_matrix,
    fingertip_z,
    load_panda,
    lock_wrist_pitch,
    wrist_offset,
)
from sensor_sim.policy.place_t_log import event_line  # noqa: E402
from sensor_sim.policy.pose_snapshot import WRIST_FOV_DEG  # noqa: E402

BLENDER = ROOT / "tools/blender-5.0.1-linux-x64/blender"
PLACEMENT = ROOT / "reports/rss_place_t/placement.json"
STILL = ROOT / "reports/rss_place_t/deliverables/kitchen1_wrist_still.png"


def main() -> None:
    payload = json.loads(PLACEMENT.read_text(encoding="utf-8"))
    rooms = payload["rooms"]
    kitchen = rooms["kitchen1"]
    model = load_panda()
    tip = fingertip_z(model, PANDA_URDF)
    start = wrist_offset(tip)
    positions = {name: float(value) for name, value in zip(PANDA_JOINTS, kitchen["joints_rad"], strict=True)}
    base = base_matrix(kitchen["base_position_m"], kitchen["base_yaw_rad"])
    hand = model.link_transforms(positions, base)["panda_hand"]
    locked = lock_wrist_pitch(
        hand,
        np_translation(start["translation_m"]),
        float(start["pitch_rad"]),
        np_translation(kitchen["goal_position_m"]),
        fov_deg=WRIST_FOV_DEG,
    )
    event_line(
        "wrist_lock",
        status=locked["status"],
        pitch_deg=locked.get("pitch_deg"),
        pixel=locked.get("pixel"),
        fov_deg=WRIST_FOV_DEG,
    )
    if locked["status"] != "locked":
        raise SystemExit(f"reason={locked.get('reason', 'pitch_unset')}")
    wrist = {
        **start,
        "pitch_rad": locked["pitch_rad"],
        "pitch_deg": locked["pitch_deg"],
        "pixel": locked["pixel"],
        "fov_deg": WRIST_FOV_DEG,
        "film": [512, 512],
        "status": "locked",
        "source": "kitchen1_central_60",
    }
    payload["wrist"] = wrist
    PLACEMENT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    camera = locked["camera"]
    manifest = {
        "blend": str(ROOT / "reports/multimodal_frames/kitchen1/props/scene.blend"),
        "out": str(STILL),
        "origin": camera["origin_m"],
        "target": (np_translation(camera["origin_m"]) + np_translation(camera["look"])).tolist(),
        "up": camera["up"],
        "fov_deg": WRIST_FOV_DEG,
    }
    manifest_path = STILL.with_suffix(".json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(
        [str(BLENDER), "-b", manifest["blend"], "--python", str(ROOT / "scripts/policy/blender_wrist_still.py"), "--", str(manifest_path)],
        check=True,
        env=env,
    )
    event_line("wrist_still", path=str(STILL), pitch_deg=wrist["pitch_deg"])


def np_translation(values) -> "object":
    import numpy as np

    return np.asarray(values, dtype=np.float64)


if __name__ == "__main__":
    main()
