"""Turn on scene gravity and keep the placed meshes kinematic.

The Franka, the T, and the goal stay where they are. A dynamic bake is not run.
"""

from __future__ import annotations

import bpy


def main() -> None:
    scene = bpy.context.scene
    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    scene.gravity = (0.0, 0.0, -9.81)
    scene.use_gravity = True
    if scene.rigidbody_world is not None:
        scene.rigidbody_world.enabled = True
        scene.rigidbody_world.effector_weights.gravity = 1.0
    for name in ("place_t_base", "place_t_t", "place_t_goal"):
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH":
            raise SystemExit(f"reason=marker_missing name={name}")
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        if obj.rigid_body is None:
            bpy.ops.rigidbody.object_add()
        obj.rigid_body.kinematic = True
        obj.rigid_body.collision_shape = "CONVEX_HULL"
    before = {name: tuple(bpy.data.objects[name].matrix_world.translation) for name in ("place_t_base", "place_t_t", "place_t_goal")}
    bpy.ops.wm.save_mainfile()
    after = {name: tuple(bpy.data.objects[name].matrix_world.translation) for name in before}
    for name, location in before.items():
        if any(abs(left - right) > 1e-5 for left, right in zip(location, after[name])):
            raise SystemExit(f"reason=gravity_moved name={name}")
    print(
        f"event=gravity_on gravity={[round(v, 5) for v in scene.gravity]} kinematic=1",
        flush=True,
    )


if __name__ == "__main__":
    main()
