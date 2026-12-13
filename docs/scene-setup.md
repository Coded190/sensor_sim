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

## Room export

`sensor-sim scenes export --scenes <room>` writes the bundle from `setup.blend`, or from `room.blend` without one. Then run `scenes snap`, `scenes light` and `scenes check` for the room.

The exporter was rewritten on 2026-12-12. Every room exported before that has these faults:

- Every vertex normal was a placeholder, straight up. Ceilings rendered black, and walls were shaded like floors.
- Only the 40 objects with the most triangles were kept, so the diningroom lost its walls and its table top.
- Large objects kept 2000 triangles and lost the others, which left holes.
- Hidden objects were exported, such as the 2 m default cube in the ultramodern room.

The exporter now writes Blender's own shading normals, skips hidden objects and `place_t_` markers, joins small objects into one mesh, and simplifies large ones only as far as their surface area (3 %) and normals survive. Room surfaces are two-sided. `tests/test_room_export.py` checks this.

kitchen1 still has the old bundle, because a grid was running on it. `room_face_normals` in its `materials.json` corrects the normals. In the robot camera's view, the old bundle and a complete export differ by a tenth of the render noise (21 poses). Export it again after that grid, and then set `room_face_normals` to false.

## Other rooms

Both rooms were exported again, snapped and lit on 2026-12-12. Their surfaces, T height, goal outline and lights are now right. Neither room has run in Isaac since.

### diningroom

- **Open: the T is rotated 67°** from the template, so `scenes check` fails. The robot would not push the back of the crossbar.

### ultramodern

- **Open: the T is turned 172°**, so `scenes check` fails. The robot would push the tip of the stem.
- **Open: the ball and the dragon on the table stand next to the push path.** The nearest is 30 mm from the push line, and the hand is about 200 mm wide, so it would pass through them.
- The room is nearly closed, so little of the environment light enters and renders are noisier than in the other rooms.
