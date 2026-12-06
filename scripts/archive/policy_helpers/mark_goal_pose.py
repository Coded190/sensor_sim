"""Add a green T at the goal pose in each setup blend.

The green T is a copy of place_t_t, moved to the goal location and the goal
yaw. place_t_base, place_t_t, and place_t_goal are not moved.
"""

from __future__ import annotations

import bpy
from mathutils import Euler, Matrix, Vector


def main() -> None:
    goal = bpy.data.objects["place_t_goal"]
    tee = bpy.data.objects["place_t_t"]
    before = {name: tuple(bpy.data.objects[name].matrix_world.translation) for name in ("place_t_base", "place_t_t", "place_t_goal")}
    existing = bpy.data.objects.get("place_t_goal_pose")
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)
    ghost = tee.copy()
    ghost.data = tee.data.copy()
    ghost.name = "place_t_goal_pose"
    bpy.context.scene.collection.objects.link(ghost)
    lift = tee.matrix_world.translation.z - goal.matrix_world.translation.z
    if lift < 0.0:
        lift = 0.012
    location = Vector(goal.matrix_world.translation)
    location.z += lift
    yaw = goal.matrix_world.to_euler("XYZ").z
    ghost.matrix_world = Matrix.LocRotScale(location, Euler((0.0, 0.0, yaw), "XYZ"), tee.matrix_world.to_scale())
    ghost.color = (0.15, 0.8, 0.25, 1.0)
    material = bpy.data.materials.get("place_t_goal_pose") or bpy.data.materials.new("place_t_goal_pose")
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = (0.15, 0.8, 0.25, 1.0)
        if "Emission Color" in principled.inputs:
            principled.inputs["Emission Color"].default_value = (0.15, 0.85, 0.3, 1.0)
        if "Emission Strength" in principled.inputs:
            principled.inputs["Emission Strength"].default_value = 1.5
    ghost.data.materials.clear()
    ghost.data.materials.append(material)
    bpy.ops.wm.save_mainfile()
    for name, location_before in before.items():
        now = tuple(bpy.data.objects[name].matrix_world.translation)
        if any(abs(left - right) > 1e-5 for left, right in zip(location_before, now)):
            raise SystemExit(f"reason=goal_marker_moved name={name}")
    print(f"event=goal_pose location={[round(value, 4) for value in location]} yaw={yaw:.4f}", flush=True)


if __name__ == "__main__":
    main()
