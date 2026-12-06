# Task-scene pipeline cycle report

The pipeline is not complete. Stage 2 is blocked, Stage 4 did not find a reachable can pre-grasp, and Stage 5 stays closed.

## Status

| Stage | Status |
|---|---|
| Stage 0 — freeze bridge | passed |
| Stage 1 — visual collision schemas removed | passed |
| Object-only Isaac–Mitsuba bridge | passed for the existing offline run only |
| Stage 2 — finger-pad contact | blocked |
| Stage 3 — visual binding and URDF FK | passed |
| Stage 4 — TCP, 5D Jacobian, reachability | failed |
| Stage 5 — physical grasp | blocked |
| Stage 6 — no-contact articulated record | passed for pose recording; contact callback not qualified |
| Stage 7 — offline Mitsuba replay | passed on transforms; the table camera does not show the arm |
| Stage 8 — this report | written |

A script that writes JSON is not a pass. The statuses above follow the acceptance checks in each section.

## Stage 2 — blocked before the fixture

Command:

`env -u LD_LIBRARY_PATH -u PYTHONPATH /home/cmoore/sensor_sim/.venv/bin/python scripts/isaac/audit_so_arm101_pad_surfaces.py`

Report: `dataset/task_scene/reports/so_arm101_pad_surface_audit_v1.json`

The audit transforms each STL by the link pose and the URDF collision origin at the reference joints `[0, 0, 0, 1.57, 0, 0]`, then calls `facing_face_ids`. Both source surfaces face each other.

| Pad | Faces | Median depth inside its convex hull | Preserved by the hull |
|---|---|---|---|
| `wrist_roll_follower_so101_v1` on `gripper_link` | 7515 | 0.0993 m | no |
| `moving_jaw_so101_v1` on `moving_jaw_so101_v1_link` | 5275 | 0.0772 m | no |

Depth is the distance from a candidate face to the outside of the mesh convex hull. A face more than 1 mm inside the hull is not a surface the imported `convexHull` collider keeps. The imported prims are confirmed `convexHull`:

- `/World/Robot/gripper_link/collisions/wrist_roll_follower_so101_v1/node_STL_BINARY_`
- `/World/Robot/moving_jaw_so101_v1_link/collisions/moving_jaw_so101_v1/node_STL_BINARY_`

The minimum distance from the fixed candidate centroid to the servo and wrist clouds is 0.0148 m, so those non-pad meshes were not selected as the pad. The collision representation was not switched to SDF.

`scripts/isaac/so_arm101_pad_contact_fixture.py` reads that audit and exits blocked. The four cases are `not_run`: no contact, fixed pad only, moving pad only, bilateral. Output: `dataset/task_scene/robot_collision/so_arm101_pad_contact_v1/report.json`.

Next action: a collision representation that keeps the inward source faces, then the four CPU tests with those collider paths. Do not treat a servo or wrist hit as a pad contact.

## Stage 3 — passed

Script: `scripts/isaac/bind_so_arm101_visuals.py`

Outputs:

- `dataset/task_scene/robot_visual/so_arm101_visual_binding_v1/binding.json`
- `dataset/task_scene/robot_visual/so_arm101_visual_binding_v1/report.json`
- `dataset/task_scene/robot_visual/so_arm101_visual_binding_v1/robot_view.png`

URDF SHA-256 `2f3269d80f84ab0040a8160b34e99bf16c8f3f197eb989e1a6afee6567725c61`. Seventeen visual meshes each have one USD prim. `missing_visuals` and `duplicate_visuals` are empty. `gripper_frame_link` is recorded as a fixed frame with no visual mesh. Visual prims and the 17 collision prims do not share paths. `Usd.TraverseInstanceProxies` raised the traversed prim count from 65 to 269.

FK against the imported body poses passed at the default joint vector and five limit-fraction vectors. The tolerance is 2 mm and 0.5 degrees. No link missed it. The saved camera frame shows the arm, small in a dark view. Mean RGB is about `(3.5, 3.1, 0.8)`.

Kinematics tests: `tests/test_robot_kinematics.py`.

## Stage 4 — Jacobian passed, reachability failed

TCP joint `gripper_frame_joint`, parent `gripper_link`, xyz `(-0.0079, -0.000218121, -0.0981274)`, rpy `(0, 3.14159, 0)`. TCP +Z in the gripper frame is approximately parent −Z. The pinch center stays `unqualified`.

`FrameTransformerCfg` imports, and a transformer was constructed. This build has no `OffsetCfg`, so that object was not given the TCP offset. The primary TCP is the URDF joint composed with `gripper_link`. The composed TCP matches the URDF TCP to about `1e-7` m.

The installed linear Jacobian is at the gripper-link center of mass, whose URDF inertial origin is `(0.000214, 0.000245, -0.025187)` m. Transport to the TCP is `J_v_tcp = J_v_com - [r]_x J_w`, with `r` from that center of mass to the TCP. After that transport, the 5×5 task Jacobian matches the URDF Jacobian. Absolute error is the maximum entrywise difference. Relative error is computed only where the analytic entry is at least `1e-3`. The transported absolute max is `3.9e-7`. Angular rows match to `8.5e-7`. Central differences at `1e-4` rad and `5e-5` rad passed. Report: `dataset/task_scene/robot_visual/so_arm101_jacobian_v1/report.json`.

Damping is `0.05` for every target. The task error scales the two approach rows by the summed arm-joint origin length. Success would be 5 mm and 5 degrees.

Reachability from `SO_ARM101_CFG.init_state`, position `(0, 0, 0)` and quaternion `(1, 0, 0, 0)`, did not solve any target. Both passes agree. Position error is the TCP distance after the iteration limit.

| Target | Class | Position error |
|---|---|---|
| can +X face, 20 mm outside | kinematically_unreachable | 0.537 m |
| can −X | kinematically_unreachable | 0.721 m |
| can +Y | kinematically_unreachable | 0.619 m |
| can −Y | kinematically_unreachable | 0.720 m |
| can +Z | kinematically_unreachable | 0.627 m |
| target-region top probe | kinematically_unreachable | 0.677 m |

Report: `dataset/task_scene/reports/so_arm101_reachability_v1.json`. No path was collision-checked because no target converged. The base was not moved. Stage 4 fails the requirement of one collision-free can pre-grasp.

Next action: a recorded base pose that can put the TCP on a can face, then the same IK and convex-hull clearance check. Do not call the current result reachable.

## Stage 5 — blocked

No grasp, closure, or lift was run. Stage 5 waits on a passing Stage 2 pad test and one Stage 4 collision-free can pre-grasp.

## Stage 6 — pose record passed, callback not qualified

Schema `articulated_state_v1` in `src/sensor_sim/scene_gen/articulated_state.py`. `episode_record_v1` and `scene_state_snapshot_v1` were not modified.

Record: `dataset/task_scene/robot_state/so_arm101_nocontact_v1/record.json`

SHA-256 `2fdeaeb299497f24c28f46741479211398124eed746d1351970ab8d96d02315d`. 120 frames, one per physics step at `1/120` s, six joint poses from the Stage 3 fractions, 20 steps each. `SimulationContext` device is `cpu`. Robot/can contact events during those frames: 0.

The isolated qualification cube produced 0 raw events, so contact status is `not_measured`. The zero robot-event count is not a qualified proof of no contact. The pinch center is `unqualified`. This is not a grasp episode.

Second process: `scripts/isaac/replay_so_arm101_state.py`. At frames 0, 60, and 119, writing the recorded joint position reproduces the recorded gripper-link position and the TCP with 0 m error in this comparison. Tracking error is separate: one physics step toward the recorded target leaves 1.98 rad, 1.81 rad, and 3.56 rad of joint error. Report: `dataset/task_scene/robot_state/so_arm101_nocontact_v1/replay_report.json`.

Next action for the callback: repeat the cube-drop positive control in the recording process until a `CONTACT_FOUND` event names the cube, then keep that phase out of the trajectory frames.

## Stage 7 — transforms passed

Script: `scripts/mitsuba/replay_so_arm101_nocontact.py`

The object-only `scripts/mitsuba/replay_isaac_states.py` was not replaced. Variant is `cuda_ad_spectral_polarized`. Frames 0, 60, and 119 were rebuilt and rendered to `dataset/task_scene/mitsuba_replay/so_arm101_nocontact_v1/`.

TCP translation error against `gripper_link` composed with the fixed joint is `8.1e-8` m, `3.2e-8` m, and `1.4e-7` m. Rotation error is below `3e-5` degrees. Each visual binding has its own OBJ even when the STL hash is shared. `frame_60.png` shows the table and can. The robot base is at the world origin, and the frozen `pick_can` camera frames the table, so the arm is outside that image. That is a camera-framing result, not a missing-link result. It is not a live Isaac sync, and it is not a pixel comparison.

## Tests

Focused set, both environment variables unset: 57 passed before the full suite.

Full suite:

`env -u LD_LIBRARY_PATH -u PYTHONPATH /home/cmoore/sensor_sim/.venv/bin/python -m pytest -q --tb=no`

380 passed, 2 failed, 214.92 s. The failures are the existing Phase 4 tests that need `outputs/phase3/frames/000/stokes/render.exr`. That file was not created. The earlier baseline was 364 passed and the same 2 failures. The added tests are the 16 new passes.

## Next action for every blocked or failed gate

- Stage 2: keep the inward faces through the collision shape, then run the four CPU collider tests. The fixture must stay stopped until that geometry exists.
- Stage 4: choose and record a base pose that can reach a can face, then repeat IK and the convex-hull path check. The origin base does not.
- Stage 5: stay closed until both of those pass.
- Stage 6 contact: qualify the CPU callback with a cube drop in the same process before calling the empty event list measured.
- Stage 7 image: aim a replay camera at the arm if a picture of the robot is required. The transform check already passed.
