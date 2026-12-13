# Scene setup for place_t

kitchen1 was placed by hand in its setup blend and is the template for the other rooms. `sensor-sim scenes check` measures a room against it and writes `scene_checks/scenes.json` under the output root. `sensor-sim scenes snap` rests the T and the goal on the room surface under them; `scenes read` does the same after it reads the blend markers, and `scenes export` after it writes the bundle.

## Template: kitchen1

These values were measured from `data/scenes/kitchen1/placement.json` and the bundle meshes, after the snap.

| Quantity | Value |
|---|---|
| Robot base | On the counter top (mesh_25, z = 2.3 mm); robot forward is world +y |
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
- A room mesh is in the hand's path (`mesh_in_hand_path`): ±0.12 m around the push line, 0.09 to 0.60 m above the support, from 0.15 m behind the T to 0.05 m past the goal. The hand is about 0.2 m wide.
- A mesh has the size of the T: a T was baked into the room.
- A box mesh (24 vertices or fewer) encloses the base, T and goal.
- The room has no `goal_outline_surface_z_m`, so no outline is drawn.

The obstacle checks also look inside the mesh that holds the support surface, because the export joins small objects into one mesh.

## Room export

`sensor-sim scenes export --scenes <room>` writes the bundle from `setup.blend`, or from `room.blend` without one, and rests the T and goal on the new meshes. Then run `scenes light` and `scenes check` for the room. Mesh ids can change with every export, so check the ids in `materials.json`. Calibrate the lights for both the gray and the colored room.

The exporter was rewritten on 2026-12-12. Every room exported before that had these faults:

- Every vertex normal was a placeholder, straight up. Ceilings rendered black, and walls were shaded like floors.
- Only the 40 objects with the most triangles were kept, so the diningroom lost its walls and its table top.
- Large objects kept 2000 triangles and lost the others, which left holes.
- Hidden objects were exported, such as the 2 m default cube in the ultramodern room.

The exporter now writes Blender's own shading normals, skips hidden objects, the `place_t_` markers and the arm and T previews under them, joins small objects into one mesh, and simplifies large ones only as far as their surface area (3 %) and normals survive. Room surfaces are two-sided. Room surfaces are matte. `tests/test_room_export.py` checks the exporter and the three tracked rooms.

## Room colors

By default the room renders in its Blender colors, matte, with see-through glass. `sensors.room_colors: false` makes every surface gray (albedo 0.6) and opaque, as in every run before 2026-12-13.

- **Export.** `scenes export` bakes the color of each object with Cycles (`bpy/bake_colors.py`): the diffuse, glossy and transmission colors added up, at most 0.9. An object of one color is stored as that color, the others as a texture of 4 mm per texel and at most 1024 pixels. Both go into `bundle/colors.json` and `bundle/textures/` (4 MB for the three rooms).
- **Glass.** Faces with a see-through material become meshes of their own, marked `glass` in `colors.json`. A material is glass when its baked transmission is at least 0.3 and twice its diffuse color, or when it bakes black and has a Transparent shader (kitchen1). The tint is the transmission color, and the index of refraction comes from the Blender shader (1.5 without one). To change glass in Blender, set **Transmission Weight**, **IOR** and **Base Color** on the Principled BSDF and export again. A closed body renders as `dielectric` and refracts; an open sheet renders as `thindielectric`. Roughness is ignored. Glass polarizes what it reflects and transmits. iToF gets the depth of the glass surface and no return from it, because glass has no albedo.
- **Lights.** `sensor-sim scenes light` calibrates the colored room and writes `lighting_colors.json`. With `--set sensors.room_colors=false` it writes `lighting.json` for the gray room.
- **Do not mix.** Gray and colored demos, checkpoints and evals must stay in separate run folders. Runs from before 2026-12-13 are refused, because their `input_layout` is older than 4. Nothing refuses a new gray run next to a colored one; `run.json` records the setting.
- **Limits.** Leaves and curtains keep their full card shape (Alpha is ignored). Light that reaches a surface through glass is noisier at 32 spp. `camouflage` gives the T the mean color of the counter around it, and refuses a glass support, so it does not run in the diningroom.
- **kitchen1 changes little.** The counter is gray brushed metal in Blender too. Over five poses the wrist image and the polarization of the T stay nearly the same. The diningroom and the ultramodern room change more.

## Rooms

All three rooms were exported with the new exporter, snapped and lit by 2026-12-13, and pass `scenes check` without warnings. In each one the scripted expert pushed the T to the goal in Isaac Sim from two seeded starts (2 of 2 each, coverage 0.905 to 0.912 at the end).

- **kitchen1.** The placement did not change. The old bundle with `room_face_normals` and the new one are interchangeable: the episodes end with the same coverage and length, and over two held-out demos (250 frames) the mean of 16 × 16 pixel blocks differs by less than 0.001 in RGB, stereo, polarization and iToF. Event inputs differ by less than 0.01, and IMU is identical. `room_face_normals` is off now, because the normals are right.
- **diningroom.** The T and the goal were turned by 67.3°, so the crossbar faces the robot. The arm in the blend has a twisted wrist that cannot reach the start pose, so the start pose is solved from an untwisted arm (`sim/start_pose.py`).
- **ultramodern.** The T and the goal were turned by 171.8°. The ball (0.53 m) and the dragon (0.17 m) were moved along the table, out of the hand's path. The T starts only 0.41 m from the base, so the start pose has joint 4 at its limit. The room is nearly closed, so little of the environment light enters and renders are noisier than in the other rooms.

The changes to the diningroom and ultramodern rooms are in their `setup.blend`. The `.blend` files are not in git.
