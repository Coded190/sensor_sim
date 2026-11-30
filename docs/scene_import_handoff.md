# Handoff: configured Infinigen rooms do not import into Isaac or Mitsuba

The three rooms already exist as Blender files and as Cycles frames. Isaac and Mitsuba do not load those blends. A snapshot exporter was written to bridge them. That bridge copies mesh and camera, and it drops the shaders and the lights that make the Cycles image. Kitchen and Bathroom finished without a memory error and still look flat. Memory is a second problem, and only on Bedroom.

## Goal

Make these three rooms recognizable in Isaac and in Mitsuba next to their existing Cycles frames:

| Room | Blend | Cycles frame |
| --- | --- | --- |
| Bathroom | `dataset/qualification/asset_realism/source_runs/Bathroom_full_63/scene.blend` | `.../frames/Image/camera_0/Image_0_0_0001_0.png` |
| Bedroom | `dataset/qualification/asset_realism/source_runs/Bedroom_full_43/scene.blend` | same relative path |
| Kitchen | `dataset/qualification/asset_realism/source_runs/Kitchen_full_33/scene.blend` | same relative path |

Copies of those Cycles frames are in `dataset/qualification/pipeline_section_snapshots/blender/`. Compare any new render to the Cycles frame of the same room and the same camera. Do not substitute another seed when an export fails.

Success means a person can name the room from the Isaac image and from the Mitsuba RGB: the same openings, the same large furniture, and color that comes from the blend materials. Stokes panels stay a Mitsuba product. Isaac does not produce Stokes.

## What is already implemented

Two scene contracts work when their inputs already contain image maps:

- Task assets use `scene_manifest_v1`. `src/sensor_sim/scene_gen/task_scene_connector.py` resolves that JSON for Mitsuba. Isaac grasp scripts do not read it. They spawn USD at a content-addressed path and set a hardcoded pose. The only catalog assets are `can` and `table_dining`. Do not use those for this room problem.
- The qualified LivingRoom package is `infinigen_mitsuba_scene_v1` at `dataset/qualification/asset_realism/exported/LivingRoom/21/mitsuba/`. `build_scene` in `src/sensor_sim/scene_gen/mitsuba_scene_package.py` loads it. Its furniture OBJs sit beside `*_DIFFUSE.png`, `*_ROUGHNESS.png`, and `*_NORMAL.png`. That is why the LivingRoom asset grid has color and the three rooms do not.

`src/sensor_sim/scene_gen/infinigen_package.py` `build_package` attaches a texture only when the MTL already has `map_Kd`, `map_Pr`, or `map_Bump` / `map_Kn`. It does not read a Blender node tree. No script in this repo writes the LivingRoom `*_DIFFUSE.png` tree. Treat that package as a working example of the file layout, not as a command you can rerun.

## What the snapshot bridge actually does

`scripts/qualification/export_room_for_snapshots.py` is the only writer from these three blends to the files Isaac and Mitsuba loaded.

- It bakes rotation into the mesh, leaves translation on the matrix, and stores official Infinigen Y-up vertices `(blender_x, blender_z, -blender_y)`. That part matches `build_package`.
- It writes USD to `dataset/qualification/pipeline_section_snapshots/exports/<room>/room_z_up.usd` with `export_textures=True` and `generate_preview_surface=True`.
- For Mitsuba it writes one OBJ per object plus an MTL. The only images it saves are `TEX_IMAGE` nodes linked directly to Principled Base Color, Roughness, or Normal (Normal may pass through a `NORMAL_MAP` node). Anything else becomes a flat `Kd` sampled from the Principled default color, or gray `[0.6, 0.6, 0.6]` when there is no Principled node.

Infinigen walls, floors, and doors are procedural node graphs. They do not have a `TEX_IMAGE` on those sockets. The Kitchen export report records `texture_maps: 23` across 202 objects. Those 23 maps are small props. The shell that fills the camera is untextured. `export_textures=True` does not bake a procedural shader, so the USD preview surface is the same flat color. Isaac’s pasty look is that preview surface plus one invented distant light (`scripts/qualification/render_room_isaac.py`, intensity 1500). It is not the sun in the blend.

Measured export results:

| Room | Texture maps | USD bytes |
| --- | ---: | ---: |
| Kitchen_full_33 | 23 | 281,406,425 |
| Bathroom_full_63 | 54 | 909,405,097 |
| Bedroom_full_43 | 32 | 1,907,268,478 |

Kitchen’s USD is 24 bytes larger than the earlier export that did not ask for textures. The texture flag did not add images for the architecture.

## Lights are dropped on purpose by current code

`src/sensor_sim/scene_gen/light_units.py` sets `included: false` and `reason: light_transform_at_origin` when an emitter’s position is within `1e-4` of the origin. Infinigen area lights in these blends evaluate there, so `build_package` omits them. The Kitchen package kept 2 point lights and omitted the area lights. The world shader is not converted. The package environment radiance stays `0.35` with reason `world_node_tree_not_converted`.

`scripts/qualification/render_room_mitsuba.py` raises that environment to `1.2` only when the mean of the first three channels is below `0.02`. Kitchen’s mean RGB was `0.1034`, so the replacement did not run. The room is a gray shell under a dim constant environment. Bathroom’s mean was `1.43` because a few emitters and the environment blew out an untextured interior. Neither number means the shaders were converted.

## The camera is not the bug

`scripts/qualification/room_camera_floor.py` records `camera_0_0`. For Kitchen the evaluated matrix equals the raw matrix. Origin is `[14.180, 5.290, 0.774]` m, forward is about `[-0.008, 0.983, -0.183]`, lens 15 mm, sensor 32×18 mm, resolution 1280×720. Mitsuba is built from that matrix with the camera’s forward axis negated, because Blender looks down local −Z and Mitsuba looks down local +Z. The Kitchen Mitsuba image is a close untextured wall because the camera sits just outside the shell and the door geometry that Cycles shows was exported as a placeholder, not because the matrix was applied twice.

## Memory, separately

- Bedroom Mitsuba, full package: `jit_malloc(): out of memory! Could not allocate 4294967296 bytes (backend=CUDA)`. A retry aborted with `CUDA_ERROR_LAUNCH_FAILED`. The file on disk is the fallback `instances_within_8m_and_mesh_under_20MB_after_full_scene_cuda_oom`: 152 instances, 64 samples, mean RGB `0.767`. Meshes over 20 MB include NatureShelfTrinkets and LargePlantContainer, up to about 246 MB.
- Bedroom Isaac: Vulkan `ERROR_OUT_OF_DEVICE_MEMORY` while building acceleration structures on an RTX 5080 (16 GB). The PNG was still written and contains colored specks. The SO-ARM101 is in that frame.
- Kitchen and Bathroom Mitsuba and Isaac completed. Their flat color is the missing shader conversion.

Do not load the 1.9 GB Bedroom USD or the full Bedroom Mitsuba package in one GPU pass.

## Files the next agent should read first

1. `scripts/qualification/export_room_for_snapshots.py` — `_linked_image` and `_material_maps`. This is the broken connection.
2. `src/sensor_sim/scene_gen/infinigen_package.py` — `build_package`, `parse_mtl`. It will only ingest maps the exporter already wrote.
3. `src/sensor_sim/scene_gen/light_units.py` — `classify_area_emitter`, origin rejection.
4. `src/sensor_sim/scene_gen/mitsuba_scene_package.py` — `build_scene`. Shape keys cannot contain `.`. OBJ lines longer than about 1000 characters fail. Invalid vertex normals fail. `scripts/qualification/render_room_mitsuba.py` already triangulates, replaces `.` with `_`, and strips `vn`.
5. `scripts/qualification/render_room_isaac.py` — USD spawn, distant light, SO-ARM101 placement.
6. One LivingRoom furniture folder under `dataset/qualification/asset_realism/exported/LivingRoom/21/mitsuba/individual_obj/export_scene.blend/` — the texture layout that does render.

Current snapshot outputs, so you can see the failure:

- `dataset/qualification/pipeline_section_snapshots/mitsuba/<room>/rgb.png`
- `dataset/qualification/pipeline_section_snapshots/isaac/<room>.png`
- `dataset/qualification/pipeline_section_snapshots/exports/<room>/export_report.json`

## Instructions

1. In Blender, open Kitchen `scene.blend` and print the node tree of one wall, one floor, and one door material. Record whether Base Color is a `TEX_IMAGE` or a procedural graph. Do the same for one object that did export a map (the export report’s count of 23 is the clue). Do not save the blend.
2. Bake or evaluate those procedural shaders to PNG images before export. Write them beside the OBJ and reference them from the MTL as `map_Kd`, `map_Pr`, and `map_Kn` or `map_Bump`. Match the LivingRoom layout: one folder per object, image files next to the OBJ. For Isaac, the USD preview surface has to reference those same images. `export_textures=True` on a procedural material will not do this.
3. Convert emitters from the blend, including area lights whose object transform is the identity. Use the light’s evaluated world matrix, not the unapplied object location. If a light still has no world position, record it as omitted with a reason. Do not hide that omission behind environment radiance `0.35`.
4. Delete `dataset/qualification/pipeline_section_snapshots/mitsuba/<room>/package` before a rerender. `render_room_mitsuba.py` reuses `scene_manifest.json` if it is already there and will ignore a new OBJ export.
5. Rerender Kitchen first at the Cycles camera, 64 samples, and compare `rgb.png` to `blender/Kitchen_full_33.png`. Then Bathroom. For Bedroom, keep the mesh-size filter until a single CUDA allocation stays under 4 GB, and do not load `room_z_up.usd` as one Isaac render.
6. Keep the SO-ARM101 in the Isaac frame. The current script searches 0.7, 1.1, and 1.6 m along the camera’s horizontal forward. Prefer a pose whose base is on the floor when the arm is already visible. The Bathroom snapshot raised the base to about z = 1.43 m because that pose scored more yellow pixels. That pose is valid as a visibility search and wrong as a placement.
7. Leave Stokes definitions alone. DoLP is `sqrt(S1^2 + S2^2) / S0` when S0 > 1e-4, else 0. AoLP is `0.5 * atan2(S2, S1)`, stored as 0 where DoLP < 0.05 or S0 ≤ 1e-4. S3 sign is the project convention in `src/sensor_sim/scene_gen/convention.py`. Do not remeasure it as part of this fix.

## Checks that should pass

- Export report: wall and floor objects have a non-zero texture count, or an explicit bake path, not only `Kd`.
- Mitsuba MTL for those objects contains `map_Kd`.
- Isaac USD references the same image files. A flat green preview on the Bathroom walls means this check failed.
- Kitchen `rgb.png` shows the louvered opening that is in the Cycles frame, under a light that corresponds to a blend emitter.
- Bedroom does not abort the process. A reduced instance set is acceptable if the report names the filter.
- No new image is labeled as Cycles unless it came from the blend render.

## Interpreters

- Blender: `/home/cmoore/sensor_sim/tools/blender-4.5.9-linux-x64/blender`
- sensor_sim: `/home/cmoore/sensor_sim/.venv/bin/python`
- Isaac: `/home/cmoore/.local/share/uv/python/cpython-3.11.16-linux-x86_64-gnu/bin/python3.11` with `PYTHONPATH=/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages:/home/cmoore/moore/isaac_so_arm101/src:/home/cmoore/sensor_sim/src`
- Robot: `SO_ARM101_CFG` in `/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/so_arm101.py`

Unset that `PYTHONPATH` before running sensor_sim’s own Python. Isaac’s PIL breaks the sensor_sim process. `app.close()` after an Isaac snapshot hangs. The PNG and JSON are already written. Kill that process by PID.
