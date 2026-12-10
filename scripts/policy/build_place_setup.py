"""Write one editable blend per room. The original room blend is not changed.

Open the file, move the empties, save, then run ``read_place_setup.py``.

    PYTHONPATH=src python scripts/policy/build_place_setup.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.paths import blender_bin  # noqa: E402
from sensor_sim.robots.franka.placement import ROOMS, base_matrix  # noqa: E402
from sensor_sim.robots.franka.spec import PANDA_URDF, load_panda  # noqa: E402
from sensor_sim.scenes.preview_geometry import arm_triangles, t_triangles, write_obj  # noqa: E402
from sensor_sim.utils.events import event_line  # noqa: E402

BLENDER = blender_bin()
SETUP = ROOT / "reports/rss_place_t/setup"


def main() -> None:
    payload = json.loads((ROOT / "reports/rss_place_t/placement.json").read_text(encoding="utf-8"))
    model = load_panda(PANDA_URDF)
    for scene, relative in ROOMS.items():
        record = payload["rooms"][scene]
        blend = ROOT / relative
        if not blend.is_file():
            event_line("place_setup", reason="scene_missing", scene=scene, path=str(blend))
            continue
        mesh_dir = SETUP / "_mesh" / scene
        base = base_matrix(record["base_position_m"], record["base_yaw_rad"])
        joints = np.asarray(record["joints_rad"], dtype=np.float64)
        arm = mesh_dir / "arm.obj"
        tee = mesh_dir / "tee.obj"
        goal = np.asarray(record["goal_position_m"], dtype=np.float64)
        write_obj(arm, arm_triangles(model, joints, base, 0.04, scale=float(record.get("arm_scale", 1.0))))
        write_obj(
            tee,
            t_triangles(
                goal + np.array([0.0, 0.0, 0.01]),
                float(record["goal_yaw_rad"]),
                scale=float(record.get("t_scale", 1.0)),
            ),
        )
        manifest = {
            "base": record["base_position_m"],
            "base_yaw": record["base_yaw_rad"],
            "goal": record["goal_position_m"],
            "goal_yaw": record["goal_yaw_rad"],
            "tee": (goal + np.array([0.0, 0.0, 0.01])).tolist(),
            "arm_scale": float(record.get("arm_scale", 1.0)),
            "t_scale": float(record.get("t_scale", 1.0)),
            "arm_obj": str(arm),
            "tee_obj": str(tee),
            "out": str(SETUP / f"{scene}.blend"),
        }
        manifest_path = mesh_dir / "manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        subprocess.run(
            [
                str(BLENDER),
                "-b",
                str(blend),
                "--python",
                str(ROOT / "scripts/policy/blender_place_setup.py"),
                "--",
                str(manifest_path),
            ],
            check=True,
        )
        event_line("place_setup", scene=scene, path=manifest["out"])


if __name__ == "__main__":
    main()
