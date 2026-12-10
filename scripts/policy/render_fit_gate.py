"""Picture of the fitted URDF in the setup kitchen, from the from_neg_x view.

Entry: PYTHONPATH=src .venv/bin/python scripts/policy/render_fit_gate.py
Call chain: placement.json joints
  -> rollout_scene.arm_triangles
  -> Blender workbench render of kitchen1.blend with place_t_base hidden

The blend file is not saved. Collect and eval are not started here.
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
from sensor_sim.robots.franka.control import panda_model
from sensor_sim.robots.franka.placement import base_matrix
from sensor_sim.scenes.preview_geometry import arm_triangles

BLENDER = blender_bin()
OUT = ROOT / "reports/rss_place_t/closed_loop/debug_view/setup_kitchen1"
OBJ = OUT / "fitted_arm.obj"


def _write_obj(path: Path, triangles: np.ndarray) -> None:
    lines = []
    for point in triangles:
        lines.append(f"v {point[0]:.6f} {point[1]:.6f} {point[2]:.6f}")
    for index in range(0, len(triangles), 3):
        lines.append(f"f {index + 1} {index + 2} {index + 3}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    room = json.loads((ROOT / "reports/rss_place_t/placement.json").read_text())["rooms"]["kitchen1"]
    base = base_matrix(room["base_position_m"], float(room["base_yaw_rad"]))
    joints = np.asarray(room["joints_rad"], dtype=np.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    _write_obj(OBJ, arm_triangles(panda_model(), joints, base, float(room.get("gripper_m", 0.0))))
    script = OUT / "_render_fit.py"
    script.write_text(
        f"""
import bpy
from mathutils import Vector
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "OBJECT"
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = {str(OUT / "fitted_from_neg_x")!r}
bpy.data.objects["place_t_base"].hide_render = True
bpy.data.objects["place_t_t"].color = (0.72, 0.40, 0.12, 1.0)
if bpy.data.objects.get("place_t_goal") is not None:
    bpy.data.objects["place_t_goal"].color = (0.15, 0.55, 0.28, 1.0)
before = set(bpy.data.objects)
bpy.ops.wm.obj_import(filepath={str(OBJ)!r}, forward_axis="Y", up_axis="Z")
for obj in set(bpy.data.objects) - before:
    if obj.type == "MESH":
        obj.color = (0.62, 0.68, 0.74, 1.0)
camera_data = bpy.data.cameras.new("fit_gate")
camera_data.lens = 32
camera = bpy.data.objects.new("fit_gate", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
eye = Vector((-3.8, -0.16, 1.15))
target = Vector((-2.33, -0.16, 0.35))
camera.location = eye
camera.rotation_euler = (target - eye).to_track_quat("-Z", "Y").to_euler()
bpy.ops.render.render(write_still=True)
print("event=fit_gate_render", flush=True)
""",
        encoding="utf-8",
    )
    subprocess.run(
        [str(BLENDER), "-b", str(ROOT / "reports/rss_place_t/setup/kitchen1.blend"), "--python", str(script)],
        check=True,
    )
    print(
        f"event=fit_gate_png path={OUT / 'fitted_from_neg_x.png'} gripper_fit_m={room.get('gripper_fit_m')}", flush=True
    )


if __name__ == "__main__":
    main()
