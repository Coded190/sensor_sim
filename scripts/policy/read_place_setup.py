"""Read place_t empties from the setup blends and update placement.json.

Save the blend in Blender first. This does not move the empties. A base
more than 0.80 m from the goal is stored as ``reason=unreachable``.

    PYTHONPATH=src python scripts/policy/read_place_setup.py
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
from sensor_sim.robots.franka.placement import REACH_M, ROOMS, base_matrix, fit_arm_to_cloud  # noqa: E402
from sensor_sim.robots.franka.spec import PANDA_URDF, load_panda  # noqa: E402
from sensor_sim.utils.events import event_line  # noqa: E402

BLENDER = blender_bin()
SETUP = ROOT / "reports/rss_place_t/setup"
PLACEMENT = ROOT / "reports/rss_place_t/placement.json"
READER = r"""
import json, sys
from pathlib import Path
import bpy
import numpy as np
names = ("place_t_base", "place_t_goal", "place_t_t", "place_t_goal_pose")
out = {}
for name in names:
    obj = bpy.data.objects.get(name)
    if obj is None:
        if name == "place_t_goal_pose":
            continue
        raise SystemExit(f"reason=empty_missing name={name}")
    loc, rot, scale = obj.matrix_world.decompose()
    out[name] = {
        "location": [loc.x, loc.y, loc.z],
        "yaw": rot.to_euler("XYZ").z,
        "scale": [scale.x, scale.y, scale.z],
    }
destination = Path(sys.argv[sys.argv.index("--") + 1])
arm = bpy.data.objects["place_t_base"]
counted = arm.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
vertices = np.array([arm.matrix_world @ vertex.co for vertex in counted.vertices], dtype=np.float64)
arm.to_mesh_clear()
np.savez_compressed(destination.with_suffix(".npz"), vertices=vertices)
destination.write_text(json.dumps(out), encoding="utf-8")
print("event=place_setup_read", flush=True)
"""


def main() -> None:
    payload = json.loads(PLACEMENT.read_text(encoding="utf-8"))
    model = load_panda(PANDA_URDF)
    for scene in ROOMS:
        blend = SETUP / f"{scene}.blend"
        if not blend.is_file():
            event_line("place_setup_read", reason="setup_missing", scene=scene, path=str(blend))
            continue
        dumped = SETUP / "_mesh" / scene / "empties.json"
        dumped.parent.mkdir(parents=True, exist_ok=True)
        script = SETUP / "_mesh" / "read_empties.py"
        script.write_text(READER, encoding="utf-8")
        subprocess.run([str(BLENDER), "-b", str(blend), "--python", str(script), "--", str(dumped)], check=True)
        empties = json.loads(dumped.read_text(encoding="utf-8"))
        cloud = np.load(dumped.with_suffix(".npz"))["vertices"]
        record = payload["rooms"][scene]
        _apply(record, empties, model, cloud)
        gate = ROOT / "reports/rss_place_t/closed_loop/arm_fit" / f"{scene}.json"
        gate.parent.mkdir(parents=True, exist_ok=True)
        gate.write_text(
            json.dumps(
                {
                    "scene": scene,
                    "gripper_fit_m": record.get("gripper_fit_m"),
                    "arm_fit_median_m": record.get("arm_fit_median_m"),
                    "passed": int(float(record.get("gripper_fit_m", 1.0)) <= 0.02),
                    "joints_source": record.get("joints_source"),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        event_line(
            "place_setup_apply",
            scene=scene,
            base=record["base_position_m"],
            goal=record["goal_position_m"],
            arm_scale=record["arm_scale"],
            t_scale=record["t_scale"],
            status=record["status"],
            reason=record.get("reason", ""),
        )
    PLACEMENT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    event_line("placement_json", path=str(PLACEMENT), source="setup_blend")


def _apply(record: dict, empties: dict, model, cloud: np.ndarray) -> None:
    """Base and markers come from the blend. Joints are fit to ``place_t_base``, not to the goal."""
    base = empties["place_t_base"]
    goal = empties["place_t_goal"]
    tee = empties["place_t_t"]
    record["base_position_m"] = base["location"]
    record["base_yaw_rad"] = float(base["yaw"])
    record["goal_position_m"] = goal["location"]
    record["goal_yaw_rad"] = float(goal["yaw"])
    record["arm_scale"] = float(base["scale"][0])
    record["t_scale"] = float(tee["scale"][0])
    record["t_position_m"] = tee["location"]
    distance = float(np.linalg.norm(np.asarray(goal["location"][:2]) - np.asarray(base["location"][:2])))
    record["distance_m"] = distance
    pose = base_matrix(base["location"], float(base["yaw"]))
    fitted = fit_arm_to_cloud(model, cloud, pose)
    record["joints_rad"] = fitted["joints"].tolist()
    record["gripper_m"] = fitted["finger_m"]
    record["joints_source"] = "fit_place_t_base"
    record["arm_fit_median_m"] = fitted["median_m"]
    record["gripper_fit_m"] = fitted["gripper_m"]
    if distance > REACH_M:
        record["status"] = "unset"
        record["reason"] = "unreachable"
        return
    if fitted["gripper_m"] > 0.02 or fitted["median_m"] > 0.02:
        record["status"] = "unset"
        record["reason"] = "arm_fit_rejected"
        return
    record["status"] = "measured_from_setup_blend"
    record["reason"] = ""


if __name__ == "__main__":
    main()
