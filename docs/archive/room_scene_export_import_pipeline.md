# Room scene export and import

The three configured rooms stay in their original `.blend` files. Isaac and Mitsuba do not open those files. One official Infinigen USDC export produces the scene both renderers share. The wrapper around that exporter saves the Cycles bakes as PNG files in `bundle/textures/`. `room_scene_manifest.json` is an index of that bundle. It is not a Mitsuba scene.

```text
scene.blend
  -> infinigen.tools.export -f usdc --omniverse, on a copy
  -> bundle/scene.usdc
  -> bundle/textures/*.png
  -> bundle/room_scene_manifest.json
       |                         |
       v                         v
  Isaac loads USDC          usd_to_mitsuba.py
                            binary PLY prototypes
                            mi.load_dict shapegroup + instance
```

Whole-room OBJ is not used. The legacy `infinigen_mitsuba_scene_v1` OBJ packages, including LivingRoom, are unchanged. `scene_manifest_v1` is unchanged. Stokes definitions in `src/sensor_sim/scene_gen/convention.py` are unchanged.

## Why USDC

Infinigen's exporter documents USDC for a complete scene because OBJ, FBX, and PLY realize instances. The installed command is `python -m infinigen.tools.export` in `/home/cmoore/infinigen_envs/indoors/bin/python` (bpy 4.2.0), with `-f usdc -r 1024 --omniverse`. The wrapper enables `use_instancing=True` on `bpy.ops.wm.usd_export` because the upstream call leaves that flag commented out. The Kitchen stage is still binary `PXR-USDC`, up axis Z, meters per unit 1, and it contains 0 instanceable prims and 0 PointInstancers. `apply_all_modifiers` runs before the USD write, so the meshes that reach the stage are already realized. The adapter therefore has one prototype per mesh. That is a property of this exporter, not a second conversion.

## Shared bakes

`bake_pass` in `infinigen/tools/export.py` calls `bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"})` for albedo. Direct and indirect passes are not included. The USD branch of that function does not save the image. `scripts/qualification/run_official_usdc_export.py` saves each result as PNG, reopens it, and records the path. Names are the material name plus `_albedo`, `_roughness`, `_metallic`, or `_normal`. If the graph uses generated or object coordinates, the object name is included so those bakes are not shared.

Kitchen `shader_plaster` albedo maps are 1024² and have standard deviations from about 20 to 120, so the procedural plaster did not become a flat color. The kitchen floor hex tile albedo standard deviation is about 88. A unit test bakes a Noise Texture through a Color Ramp and requires a non-constant PNG.

Albedo is sRGB. Roughness, metallic, and normal stay linear. Mitsuba wraps the normal PNG in `normalmap` with `raw=True`. USD Preview Surface decoding uses scale `(2, 2, 2, 1)` and bias `(-1, -1, -1, 0)` on the shader, not in the file.

## Manifest

Schema `room_scene_manifest_v1`. Matrices are row-major 4×4 USD row-vector matrices (`matrix_convention` in the file). Mitsuba receives one transpose. The stage remains the geometry authority. The manifest holds stable ids, cameras, lights, and texture hashes.

Kitchen stage record:

```json
{"file": "scene.usdc", "encoding": "usdc", "up_axis": "Z", "meters_per_unit": 1.0}
```

One bound material from the Kitchen manifest:

```json
{
  "id": "World__materials_shader_basic_bsdf_001",
  "albedo_texture": "textures/shader_basic_bsdf.001_albedo.png",
  "roughness": 0.3658568263053894,
  "metallic": 0.0,
  "polarization_class": "polarization_aware_plastic"
}
```

A point lamp, with intensity in W/sr equal to watts / (4 pi). The 26 area lights whose evaluated matrix is the identity are kept. They are not dropped for being at the origin.

```json
{
  "type": "point",
  "position": [16.860795974731445, 8.96934700012207, 2.9602720737457275],
  "energy_w": 68.78096771240234,
  "intensity": 5.473415501036443,
  "conversion": "isotropic_power_over_4pi",
  "polarization": "unpolarized"
}
```

## Mitsuba

`src/sensor_sim/scene_gen/usd_to_mitsuba.py` reads the USDC with OpenUSD, writes binary PLY, and builds a dictionary for `mi.load_dict`. Mitsuba 3.9.1 has no `packed` plugin and no `Mesh.write_packed`. The report field is `unavailable_plugin_not_in_mitsuba_3_9_1`. The Y-up OBJ map `(blender_x, blender_z, -blender_y)` is not applied.

A Kitchen louver PLY header:

```text
ply
format binary_little_endian 1.0
element vertex 4264
property float x
property float y
property float z
property float nx
property float ny
property float nz
property float u
property float v
element face 3776
property list uchar int vertex_indices
```

The source `LouverDoorFactory` meshes have about 1840–1960 vertices. The PLY count is higher because corners are split for UVs. It is not the 8-vertex `door` object that also exists in the blend.

RGB and polarization are separate. `pplastic` is used when roughness is below 0.95 and the surface is not metal or glass, and that class is `polarization_aware_plastic`. A fully rough diffuse material is `depolarizing_approximation` and uses the `diffuse` plugin. Metal uses `roughconductor`. Glass uses `dielectric`. Emitters are unpolarized. The integrator stays `stokes` around `path`. DoLP and AoLP formulas are unchanged.

The world in these blends is a Nishita sky. A constant 0.35 is not that sky. The copy of the blend is rendered as a 512×256 equirectangular HDR at 16 samples, saved as `textures/world.hdr`, and loaded as a Mitsuba `envmap`. The original blend is not opened for that render.

Dictionary keys replace characters other than letters, digits, and underscore, so they contain no periods. Shape groups hold the PLY and the BSDF. Instances hold only the transform. Two NaN pixels appeared in the Kitchen Stokes buffer and were replaced with zeros; the count is `nonfinite_pixels_replaced` in the render report.

## Isaac

`scripts/qualification/render_room_isaac.py` loads `bundle/scene.usdc` when that file exists. It does not add the old distant light. The process working directory is the bundle so `./textures/...` references resolve. The SO-ARM101 is placed only at the floor height recorded from the blend. For Kitchen that height is 0.136 m. The 0.7, 1.1, and 1.6 m search only chooses among those on-floor poses. `app.close()` still hangs after the PNG is written. The snapshot process is killed after `event=isaac_snapshot`.

## Census counts are not one number

Kitchen's repaired census, written without re-exporting the USDC, is 128 expected exported meshes, 143 USD mesh prims, 15 additional meshes, and 0 missing expected meshes. The 128 includes 12 render-visible exterior shells whose Blender material slots are empty. 116 of the 128 have material slots. The 15 additional prims are `exporter_split_glass` or `renamed_or_split_from_source` children of those objects, produced by Infinigen's glass split. Do not require 143 to equal 128. `deleted_placeholder` and `hoof_parent_temp` are expected omissions. `missing_file` and `not_in_stage` fail the export.

Texture files go to `textures/` with a parent prefix when two sources share a basename. USD references, payloads, and sublayers go to `usd_dependencies/` only when the stage has one. `UsdUtils.ExtractExternalReferences` does not recurse; the packager opens each discovered layer until a cycle. Paths are relative to the layer that authored them.

## What is not portable

- Nishita sky is a baked HDR, not a live sky shader. Its orientation is the equirectangular camera on the copied blend.
- Transmission, clearcoat, and sheen are not claimed to match Cycles.
- USD instancing was requested and the written stage has none, because modifiers were applied first.
- Packed Mitsuba meshes are not available in this install.
- The 8-vertex `door` and `window` objects are in the source blend and are exported along with the real factory meshes.
- Bedroom's official USDC is 2.6 GB. It is opened by `scripts/qualification/reduce_bedroom.py` on the CPU and is not sent to the GPU. The reduced stage still has 89 meshes. Vertices are world space and the instance transform is identity, which the reduction report names, so Mitsuba must not apply that world matrix again. Source face-varying UVs are copied. Two shells with no primvar use a generated box UV and are named. Preview Surface bindings use the existing bake PNGs for the source material. Nine evaluated point lamps are in the stage. The diagnostic distant light is not added once `preview_materials_bound` is set.
- An sRGB albedo on the spectral variant is `spectral_source=rgb_albedo_approximation`. Dielectric IOR 1.5 is `ior_source=fallback_1.5`. Generic metal is `conductor_constants_source=aluminum_fallback`. Clearcoat and sheen are warnings. They are not recovered measurements.
- Isaac-to-Mitsuba per-step sync is not implemented. Isaac remains authoritative for robot transforms, Mitsuba would update transforms only, and one render would use one timestamp. That starts only after the static Kitchen and Bathroom checks pass.
- Sensor fit was not stored on the room cameras. The adapter records `sensor_fit_not_recorded` and uses the horizontal field of view. A vertical fit is supported when the manifest has `sensor_fit`. Camera shift is reported and not applied.

## How to run one room

```text
/home/cmoore/infinigen_envs/indoors/bin/python scripts/qualification/run_official_usdc_export.py \
    Kitchen_full_33 <copy-or-original.blend> <work-dir>
```

The script copies the blend before opening it. Then normalize with `sensor_sim.scene_gen.room_bundle`, bake `textures/world.hdr` from the copy, and render with `scripts/qualification/render_bundle_mitsuba.py`. Isaac uses the 3.11 interpreter and the Isaac `PYTHONPATH`, which must be unset before the sensor_sim virtualenv.

Outputs for each room are under `dataset/qualification/pipeline_section_snapshots/room_import/<room>/`. The older snapshot PNGs were not overwritten. The repair evidence is under `reports/scene_interop_audit/`. Review PNGs there use exposure 8 (`linear_scale` 256) and sRGB. The EXRs are linear and were not scaled.

Confirmed: Kitchen 128 expected meshes are in the USDC, the 15 extra meshes are glass splits, Kitchen and Bathroom texture paths resolve from `/tmp` or Isaac, and Stokes channel order is unchanged. Fixed in this pass: census no longer equates 128 with 143, dome paths are packaged without a `./` prefix, Bedroom keeps source face-varying UVs and its point lamps, and a gray fallback is refused for a material-bearing mesh. Approximations that remain: Nishita as an HDR, IOR 1.5, aluminum metal, no clearcoat or sheen, no packed meshes. Not tested on these rooms: PointInstancers, because the stages have none. The synthetic test covers that path. Per-step Isaac-to-Mitsuba sync was not started.
