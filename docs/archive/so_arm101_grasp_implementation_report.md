# SO-ARM101 grasp implementation

The object-only offline bridge stays `passed`. The grasp gate stays `blocked` until Stages 1–7 pass. This file is the running record. Hashes below were recomputed from the live tree at the start of this cycle. They agree with the bridge report. They were not copied in as the expected values.

## Stage 0 — freeze

Status: `passed`.

- Branch `main`, HEAD `d1cc0c7f0edfb84ea4f0b6bf049639d8b6c7efee`, tracking `origin/main`.
- `git status --short --branch` showed the existing task-scene implementation as uncommitted. No commit was created.
- Table package `1d28aed9d1366d2f64f417abaff443d916b778c3960dea731f139f7114d42976`. Sidecar `dataset/task_scene/library/table_dining/1.0.0.asset_extension.json` SHA-256 `5d1835f66f82ee33a58963f1a75b4e88d1d3619027a85d8f3df00b7dd42e95ca`.
- Can package `9d5419cae8b43dcf637233756a060c311df04aea59a46afb6077a4666b2dc9e2`. Sidecar `dataset/task_scene/library/can/1.0.0.asset_extension.json` SHA-256 `ef9c8e4fbd2347f4705225c76287377059e5016efe8de449308b97242ffd129f`.
- `pick_can` manifest file SHA-256 `463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72`.
- Catalog file SHA-256 `81bbec185fba599da99709a0174741822fd61569312f25dc7798107fcaafe49e`.
- Scene-resolution SHA-256 `6632efb4a5cb8e4eac2f55416a4d561d47c4b7ae5e9df0dca3d6cf117180b02b`.
- Object-only run directory `dataset/task_scene/offline_bridge/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/cf9347d7129020054a6e1c0a139120eb72440c20155487ec2464699e98d95dd7`. `states.jsonl` SHA-256 `9ad0f4a0265ef34b590d5871ab5c52f92963173805d7c5e0c1f537be29af1d3e`.
- Passed composite USDs, not overwritten: table `ded93e81144ed34554cb2fb37a6263201bdd5f3dbe52386e06695dde06b16c4f`, can `3e45d81f9e0cb84a82925797c432394bd91ab7c9a932de02731ffb98f1a8e010`.
- SO-ARM101 URDF SHA-256 `2f3269d80f84ab0040a8160b34e99bf16c8f3f197eb989e1a6afee6567725c61`. `so_arm101.py` SHA-256 `cf2ebf4167a9d390d9949f1df3018d68a6b429cf4de6fc1c23793bb54201a06c`.
- Isaac interpreter `/home/cmoore/.local/share/uv/python/cpython-3.11.16-linux-x86_64-gnu/bin/python3.11`.
- Isaac `PYTHONPATH`: `/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages/isaaclab/source/isaaclab:/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages:/home/cmoore/moore/isaac_so_arm101/src:/home/cmoore/sensor_sim/src:/home/cmoore/sensor_sim/scripts/isaac`.
- On-disk Isaac Lab package file `.../isaaclab/source/isaaclab/isaaclab/__init__.py`. `extension.toml` package version `0.47.2`, which is what `isaaclab.__version__` reads. The robot project pin is `isaaclab[all,isaacsim]==2.3.0`.
- Isaac Sim `VERSION` file `5.1.0-rc.19+release.26219.9c81211b.gl`.
- PhysX schema package directory `omni.usd.schema.physx-107.3.26+107.3.3.lx64.r.cp311.u353`. A separate `PHYSX_VERSION` symbol was not exposed in the earlier bridge run.
- Mitsuba `3.9.1`. Import-time variant is `None` until `require_variant()` selects `cuda_ad_spectral_polarized`.

The saved can composite still has `PhysicsCollisionAPI` on `/AssetRoot/Visual/geometry/mesh` with collision enabled left false and no mesh-collision API. That is the schema the next stage removes. The collision child has the convex-hull API. The table visual mesh has the same disabled collision API.

### Tests

Focused bridge tests, both `LD_LIBRARY_PATH` and `PYTHONPATH` unset, project `.venv`:

`python -m pytest tests/test_asset_library.py tests/test_task_scene_connector.py tests/test_scene_state.py tests/test_task_scene_composer.py tests/test_task_scene_contracts.py tests/test_episode_writer.py -q`

28 passed in 0.68 s.

Full project pytest, same sanitized environment:

`python -m pytest -q`

346 passed, 2 failed, in 209.96 s. Both failures are `tests/test_phase4.py` opening the missing `outputs/phase3/frames/000/stokes/render.exr`. That file was not created. The three earlier Blender failures, which came from an inherited Isaac `LD_LIBRARY_PATH`, did not recur.

`tests/test_collision_audit.py` was added after that full run and passed separately: 4 passed. It checks the schema predicate and the visual-mesh cook-log rule. It does not import Isaac.

## Stage 1 — visual collision schemas

Status: `passed`.

Command, Isaac interpreter, and `PYTHONPATH` are in `dataset/task_scene/reports/robot_collision_cleanup.json`. Isaac Lab `__file__` is the package path above and `__version__` is `0.47.2`. PhysX reported `imported`. The run did not overwrite the passed bridge USDs. Their hashes after the run are still `3e45d81f9e0cb84a82925797c432394bd91ab7c9a932de02731ffb98f1a8e010` and `ded93e81144ed34554cb2fb37a6263201bdd5f3dbe52386e06695dde06b16c4f`.

New USDs are under `dataset/task_scene/robot_collision/463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72/schema_removal_v1/`.

The can visual mesh `/AssetRoot/Visual/geometry/mesh` has no applied schemas, no collision API, and `collision_enabled` unset. The can collision mesh keeps `PhysicsCollisionAPI`, `PhysicsMeshCollisionAPI`, `PhysxConvexHullCollisionAPI`, and `PhysxCollisionAPI`, with USD approximation token `convexHull`. The table visual mesh has no collision schema. The table collision mesh uses approximation token `none` and `PhysxTriangleMeshCollisionAPI`. The can root is the only rigid body, with mass `0.0023561118122472045` kg from the closed collision-mesh volume times the simulation density 400. That mass is not a measured can mass. Render geometry stayed within 1 mm of the packaged OBJs. The maximum surface distance was `1.68e-9` m for the can.

The drop released the can 20 mm above the manifest pose, at z `0.865598` m. Settled position is the mean root position over the last 0.5 s at 120 Hz. That mean was `(-0.037886, -0.180225, 0.845598)` m. The maximum distance of a sample in that window from the mean was `6.1e-8` m. The tolerance was 5 mm. Overlap is the table collision mesh maximum z minus the can collision mesh minimum z at the settled pose. It was `2.9e-7` m, so the can rested on the packaged table collider rather than floating or penetrating. The table world matrix did not change. The can did not fall through.

`net_forces_w` on the can was nonzero during the settle window. The run maximum of that norm was `0.185` N, which includes the landing impact. The can weight at this mass is about `0.023` N. PhysX logged `GPU contact filter for collider '/World/Table' is not supported`, so this force is the can body's net normal force, not a filtered pair report. The visual mesh has no collision schema, and the collision child is the only can collider, so that contact is carried by the packaged collision mesh.

The Kit log for this process has no `Parse collision` line and no convex-cook line naming the visual mesh. `visual_cook_lines` is empty. A quiet log was not treated as sufficient by itself. The schema inspection and the settle measurement are the other two required checks.

## Stage 2 — SO-ARM101 identity and finger contacts

Status: `failed`.

Command: `scripts/isaac/so_arm101_preflight.py` with the Isaac interpreter and the same `PYTHONPATH` as Stage 1. Report: `dataset/task_scene/reports/so_arm101_preflight.json`. Earlier attempts are kept beside it as `so_arm101_preflight_attempt1` through `attempt6`. The robot package was not edited. `SO_ARM101_CFG.spawn.activate_contact_sensors` is `False` in the source and stayed `False` on the imported object. A `copy.deepcopy` set it `True` on the nested URDF spawn.

Verified on the live config: `fix_base=True`, `merge_fixed_joints=True`, `replace_cylinders_with_capsules=True`, `collision_from_visuals=False`, `collider_type=convex_hull`. The six joints resolve by name to articulation ids 0 through 5 in the order `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`. `robot.is_fixed_base` is true. `gripper_frame_link` is still an articulation body, so the importer did not merge that fixed joint away. Its origin is 34.7 mm from the measured TCP, outside the 5 mm match tolerance, so the TCP is the pad midpoint expressed in `gripper_link` and is not redefined when the jaw moves.

PhysX contact-report API is on `/World/Robot/gripper_link` and `/World/Robot/moving_jaw_so101_v1_link`. Both are rigid bodies. The no-contact run was 5.0 s at 120 Hz, 600 samples per sensor. Every sample was exactly 0 N, so the application threshold is strict positive force. `ContactSensorCfg.force_threshold` was left at `1e-4` N for air-time tracking only and was not used as this threshold.

The pinch gap used here is the distance between the inner surfaces of the distal 40 percent of each jaw, measured along the jaw-to-jaw direction perpendicular to the finger. That definition is a heuristic. It is not the pad geometry used by the later qualification. At a commanded gripper angle of 1.0 rad the achieved angle was 0.974 rad and that gap was 32.5 mm. The can collision mesh is 29.2 mm along its shortest axis. The difference of those two lengths is 3.3 mm. The 32.5 mm value is the gap at that one achieved position. It was not shown to be the maximum safe aperture. The 29.2 mm extent was not shown to lie along the jaw-closing direction. The URDF gripper limits are about -0.174533 to 1.74533 rad, and that full range was not swept as an aperture curve.

Fixed finger only, at 0.4 mm overlap: fixed-finger filtered force 0.0058 N, moving finger 0 N, and the fixed contact point lies inside the pad bounds. That case passed.

Moving finger only and bilateral contact did not pass. Placing the can on the moving pad, or between the pads, produced forces of several newtons on both bodies for at most 0.017 s. The 0.05 s bilateral requirement was not met, and those contact points were not both inside the pad regions. These facts do not identify the cause. The remaining possibilities are an insufficient maximum opening, a projected can width that is not the shortest extent, the gripper orientation, the pad definition, a wrist or palm collider, the sensor or filter mapping, actuator tracking, or a combination of those. The velocity of the can was zeroed after each calibration step. Gravity on the can was disabled. Those are calibration choices, not a grasp. This historical record stays `failed`.

## Later stages

Stages 3–7 are `blocked`. They were not started. The grasp gate remains `blocked`. The object-only bridge remains `passed`.

## Jaw collision and aperture cycle

The historical Stage 2 record above stays `failed`. These are new runs.

Stage 2A0 collision audit: `passed`. Report `dataset/task_scene/reports/so_arm101_collision_approximation_audit.json`. The imported jaw prims use approximation `convexHull`. The fixed jaw collider is `/World/Robot/gripper_link/collisions/wrist_roll_follower_so101_v1/node_STL_BINARY_`. The moving jaw collider is `/World/Robot/moving_jaw_so101_v1_link/collisions/moving_jaw_so101_v1/node_STL_BINARY_`. The same `gripper_link` also carries the servo mesh `sts3215_03a_v1`. Source-mesh vertices sit as far as about 0.108 m inside their own convex hull, so the hull does not keep the inner pad contour. No offscreen image was captured. Headless numeric bounds are in the report. World bounds from the USD cache were empty, so the mesh-point extents were used.

Stage 2A1 hull versus SDF: `failed` as a contact improvement, with the baseline hull kept. Report `dataset/task_scene/reports/so_arm101_jaw_collision_comparison.json`. Setting the two jaw prims to approximation `sdf` and applying `PhysxSDFMeshCollisionAPI` succeeds when it is done before the first physics reset. The readback token is `sdf`. The same overlap fixture then produced 0 N filtered force and 0 N net force for the hull and for SDF. SDF did not improve measured pad contact. Convex decomposition was not selected. The copied importer USD is `dataset/task_scene/robot_collision/so_arm101_jaw_variants_v1/baseline_usd/so_arm101.usd`.

Stage 2A2 settings are in `dataset/task_scene/reports/so_arm101_gripper_feasibility.json`. The physics step is 1/120 s. The gripper actuator is stiffness 60, damping 20, effort limit 2.5, and velocity limit 1.5. Contact and rest offsets were not authored on the jaw prims. They were not changed. A 5–10 mm contact offset was not used.

Stage 2B aperture: `passed` with the definition below. `g_safe_max` is the largest settled signed gap between the distal 25 percent of the collision vertices, measured from the moving-jaw body origin. The gap is taken along the part of the tip-centroid offset that is perpendicular to the finger. A sample is settled when the achieved angle is within 0.03 rad of the command and the joint speed stays below 0.015 rad/s for 12 steps. The strict 0.01 rad/s counter did not hold, because the actuator left a residual near 0.008 rad/s. Positive joint commands open the gripper. The safe range is 0.02 rad inside the live limits, about -0.155 to 1.725 rad. At command 1.725 rad the achieved angle is 1.723 rad and the gap is 110.2 mm. The minimum settled gap is 1.7 mm. Both sweep directions reached the maximum. The old 32.5 mm value is not this maximum. It was one operating point of a different pad definition.

`tool_frame` is the rigid offset from `gripper_link` stored with that sample. `pinch_center` is the midpoint of the two distal faces at that achieved angle.

Stage 2C geometry search: `passed` as a geometry screen, `not_reachability_tested`. Report `dataset/task_scene/reports/so_arm101_grasp_geometry_search.json`. The can collision mesh, at the original manifest pose, is 113.4 mm along world X, 47.5 mm along world Y, and 29.2 mm along world Z. The best gripper yaw about the table normal is 95 degrees. The can's projected width along that closing axis is 55.5 mm. Clearance is `g_safe_max - projected width` = 54.7 mm, which is above the 4 mm total screen. The can manifest was not edited. Can yaw was not searched.

Stage 2D sensor probe: `failed`. Report `dataset/task_scene/reports/so_arm101_contact_api_probe.json`. Each finger sensor matches one body. `force_matrix_w` and `contact_pos_w` have shape `(1, 1, 1, 3)`. `contact_pos_w` is an average. The 5.0 s, 600-sample baseline is exactly 0 N, so the application threshold is strict positive force. `IPhysxSimulation.subscribe_contact_report_events` exists. No contact event was recorded, so collider paths were not identified. A spherical pad sensor was not used as the pad authority.

Stage 2E contact diagnostics: `failed`. Report `dataset/task_scene/reports/so_arm101_contact_diagnostics.json`. The no-contact baseline passed. Fixed-only, moving-only, and bilateral contact did not. The overlap fixture kept gravity on and did not freeze the can, and both filtered and net force stayed 0 N.

Stage 2F pinch: `blocked`. Report `dataset/task_scene/reports/so_arm101_pinch_test.json`. The pinch was not started. Lift and reachability were not tested.

`tests/test_gripper_geometry_v2.py`: 8 passed, project `.venv`, `LD_LIBRARY_PATH` and `PYTHONPATH` unset.

The grasp gate stays `blocked`. Stages 3–7 stay unstarted.

## Interpretation of the jaw-collision cycle

The historical Stage 2 preflight above stays `failed`. The files from the jaw-collision cycle stay as written. This section corrects how those results are used.

| Result | Status |
|---|---|
| Stage 0 baseline | passed |
| Stage 1 visual/collision separation | passed |
| Stage 2A0 collision audit | passed |
| Stage 2A1 convex-hull versus SDF comparison | blocked, inconclusive |
| Previous Stage 2B aperture | provisional, not qualified |
| Previous Stage 2C geometry search | provisional, not qualified |
| Previous Stage 2D contact diagnostics | failed as executed; cause undiagnosed |
| Previous Stage 2E pinch | blocked |
| Robot reachability | not_run |
| Physical lift | not_run |
| Object-only Isaac–Mitsuba bridge | passed |

SDF schema authoring succeeded, and the readback token was `sdf`. No contact force and no raw contact event were measured for the convex hull or for SDF. A comparison in which both variants produce zero force cannot say that one collision model is better. The SDF variant is not labeled a failed physical collision model. The experiment is inconclusive because the contact-generation and measurement path was not validated.

The reported `g_safe_max` of 110.2 mm used the distal 25 percent of jaw vertices. That is not an accepted pad-surface measurement. The 55.5 mm projected can width and the 54.7 mm clearance depend on that opening and that gripper orientation. They stay preliminary. The Stage 2D tests did not prove that the can touched the intended pad colliders. The root cause of the zero force remains unknown.

## Contact-pipeline repair

Stage A API inventory: `passed` as an inventory, not as a contact test. Report `dataset/task_scene/reports/physx_contact_api_inventory.json`. The installed demo is `omni/physxdemos/scenes/ContactReportDemo.py`. It subscribes with `subscribe_contact_report_events` and decodes paths with `PhysicsSchemaTools.intToSdfPath`. Header fields include actor and collider ids. Event names in this build are `CONTACT_FOUND`, `CONTACT_PERSIST`, and `CONTACT_LOST`. The demo applies `PhysxContactReportAPI` to the dynamic body only.

Stage B cube drop: the CPU pipeline `passed` twice, in `physx_contact_positive_control_cpu1.json` and `cpu2.json`. The summary is `dataset/task_scene/reports/physx_contact_positive_control.json`. The cube starts 50 mm up, settles at z 0.025 m, and the raw callback records found, persist, and lost events. Actor and collider paths decode to `/World/Cube` and `/World/Ground/GroundPlane/CollisionPlane`. The contact normal is world +Z. Isaac Lab filtered force peaks at 23.5 N. The same drop on `cuda:0` still settles and the Isaac Lab force is 23.5 N, but the raw callback records no events. The Isaac Sim `ContactSensor` wrapper does not create its prim in this launch: the schema attribute `sensorPeriod` has an empty type name. The wrapper is `failed`. The qualified reporting paths are the CPU callback and the Isaac Lab sensor.

Stage C jaw diagnosis: `failed`, classification `transform_or_geometry_mismatch`. Report `dataset/task_scene/reports/so_arm101_zero_contact_diagnosis.json`. On CPU, with the can far away, there is no can event and both filtered forces are 0 N. Placing the can on the gripper-link origin before stepping produces 48 can events and about 19.6 N on the fixed sensor. The first collider is `/World/Robot/lower_arm_link/collisions/sts3215_03a_v1/node_STL_BINARY_`, the servo, not the finger pad. Placing it on the moving-jaw origin first hits `/World/Robot/wrist_link/collisions/wrist_roll_pitch_so101_v2/node_STL_BINARY_`. The contact pipeline can see robot/can contact. The earlier all-zero GPU callback is the cuda reporting limit above. The pad itself was not the collider in these placements.

Stage D pad-local hull depth: `passed` as a mesh measurement. Report `dataset/task_scene/reports/so_arm101_gripper_collision_geometry.json`. Vertices more than 1 mm inside the convex hull are the filled pocket. The fixed-jaw pocket maximum is 0.108 m. That number is not a qualified pad-surface error. `gripper_link` still carries both the follower mesh and the servo mesh.

Stages E, F, G, and H are `blocked`. The 110.2 mm opening and the 54.7 mm clearance are not reused. Reports: `so_arm101_gripper_feasibility_v2.json`, `so_arm101_grasp_geometry_search_v2.json`, `so_arm101_contact_diagnostics_v2.json`, `so_arm101_pinch_test_v2.json`. Reachability and lift stay `not_run`.

Focused project tests, both library paths unset: 38 passed. The full sanitized suite is 364 passed and 2 failed in 211.06 s. Both failures are `tests/test_phase4.py` opening the missing `outputs/phase3/frames/000/stokes/render.exr`. That file was not created. The survey is `dataset/task_scene/reports/scene_simulation_integration_survey.json`. The object-only bridge was not rerun. Mitsuba replay of an Isaac snapshot stays an offline path.
