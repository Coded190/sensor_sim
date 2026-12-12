# Scene setup for place_t

kitchen1 was placed by hand in its setup blend and is the template for the other rooms. `sensor-sim scenes check` measures a room against it and writes `scene_checks/scenes.json` under the output root. `sensor-sim scenes snap` rests the T and the goal on the room surface under them; `scenes read` does the same after it reads the blend markers.

## Template: kitchen1

These values were measured from `data/scenes/kitchen1/placement.json` and the bundle meshes, after the snap.

| Quantity | Value |
|---|---|
| Robot base | On the counter top (mesh_27, z = 2.3 mm); robot forward is world +y |
| T start | 0.512 m in front of the base and 5.1 cm to its left |
| Goal | 0.175 m beyond the T; the push runs 8.6° off the robot's forward axis |
| T orientation | The crossbar faces the robot and the stem points at the goal, 3.2° off the push line |
| T yaw | Equal to the goal yaw |
| T and goal height | The T's bottom face rests on the counter; the goal centre is at the same resting height (8.3 mm) |
| Goal outline | Drawn on the counter (`goal_outline_surface_z_m` = 2.3 mm) |

Before the snap, the T's bottom was 18.0 mm above the counter. It rested on the invisible support box, because Isaac builds that box with its top at the T's authored bottom face (room colliders are off). The goal centre was 7.1 mm up while the T centre rested at 26 mm, so a 3D goal distance could never pass. Success is now goal-outline coverage in the support plane (`tasks/place_t/task.py`).

## Rules

`scenes check` fails a room on one hard rule:

- The crossbar faces the robot and the stem points along the push toward the goal, within 10°. The T starts at the goal yaw, within 1°.

It warns on everything else. A warning does not fail the check, but it means the room is not set up like the template:

- The base, T or goal is more than 2 mm off the surface under it, or there is no surface under it.
- A room mesh is in the robot base (0.10 m radius, up to 1 m high), in the push corridor (±30 mm, up to 0.15 m high) or on the goal.
- A mesh has the size of the T: a T was baked into the room.
- A box mesh (24 vertices or fewer) encloses the base, T and goal.
- The room has no `goal_outline_surface_z_m`, so no outline is drawn.

## Fixes needed (not yet made)

Measured on 2026-12-11. Both rooms need their markers moved in the setup blend, then `scenes read` and `scenes export`.

### diningroom

- **No surface under the base, the T or the goal.** No ray hits any room mesh there, so the whole setup floats. The objects on the table (place settings at z ≈ 0.78 m) lie at y = −0.9 to −0.1, but the setup is at y ≈ −1.14, past the table edge.
- **The base is inside a 1.07 m-tall object** (mesh_27, x −0.81 to −0.44, y −1.27 to −1.01).
- **The T is rotated 67°** from the template, so the robot would not push the back of the crossbar.
- No goal outline.

### ultramodern

- **A 2 m default cube** (mesh_35, centred at the origin) encloses the setup and the robot base.
- **T copies are baked into the room** at the start (mesh_34) and at the goal (mesh_33). They render as static Ts, and the snap would rest the T on top of them.
- **An object 12 × 12 × 16.5 cm stands on the goal** (mesh_30).
- **The T is turned 172°**, so the robot would push the tip of the stem.
- No goal outline, and no `setup.blend` in `data/scenes/ultramodern/`.
