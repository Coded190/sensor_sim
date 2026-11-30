# SO-ARM101 start-pose correction

The mounting face is identified, and 662 of the 1755 tabletop cells support that footprint. No ready posture passed the staging, margin, and clearance rules, so `start_state.json` was not written. The blocked diagnostic is `dataset/task_scene/robot_state/so_arm101_start_state_v1/blocked.json` (SHA-256 `cfe48d129ec8c34ae2c21f9280e6831066acf71cf5213c1e4ec58c869be109ac`). There is no start-state SHA-256 because that file does not exist.

Stage 2 stays blocked. Stage 4 stays failed. Stage 5 stays closed. Gripper friction, gains, and contact offsets were left unchanged. The frozen `pick_can` manifest, the origin-base reachability report, the no-contact recording, and `robot_view.png` keep the hashes listed below.

## Original spawn

The audit is `dataset/task_scene/reports/so_arm101_start_state_audit_v1.json`, run on CPU. `SO_ARM101_CFG` was deep-copied. The configured root is position `[0, 0, 0]` m and quaternion `[1, 0, 0, 0]` (`wxyz`). The configured joints, in the order `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`, are `[0, 0, 0, 1.57, 0, 0]` rad.

The reset writes the root pose and velocity, writes the joint position and zero velocity once, calls `robot.reset()`, sets the named position targets, and calls `write_data_to_sim()`. The following 60 steps at `1/120` s resend that position target and do not call `write_joint_state_to_sim`. The settle error is the absolute difference between the measured joint and that configured command. The tolerance is `0.02` rad.

After 60 steps the errors are `9.53e-6`, `0.047282151877880096`, `0.001670`, `0.000389`, `1.44e-5`, and `3.92e-6` rad. `shoulder_lift` is outside the tolerance. The measured settled vector is `[9.53e-6, 0.047282151877880096, 0.001670, 1.569611, 1.44e-5, 3.92e-6]` rad. `missing_measurements` is empty. The audit status is `failed` with reason `settled_joint_outside_tolerance`. Gains were not changed to pull that joint back.

The same audit lists the other stored vectors and marks each `is_home_pose: false`: `pad_surface.REFERENCE_JOINTS` for the pad-mesh test, `deterministic_configurations()` for FK tests, the first recording pose in `record_so_arm101_state.py` (that same first FK vector), and `SO_ARM101_CFG.init_state` for spawning.

## Mounting face

The face is a planar cluster of a `base_link` collision mesh. Triangles are grouped within 8 deg and 0.5 mm of a seed plane. A cluster is a mounting face when, after its normal is aligned with world −Z, no vertex of `base_so101_v2`, `base_motor_holder_so101_v1`, `sts3215_03a_v1`, or `waveshare_mounting_plate_so101_v2` lies more than 1 mm below the plane (`below_count = 0`).

The selected face is `base_so101_v2`, face index 2 after the area sort. Its area is `0.002066655641603044` m². The mesh SHA-256 is `bb12b7026575e1f70ccc7240051f9d943553bf34e5128537de6cd86fae33924d`. The base-frame normal is `[-3.67e-6, -1.35e-11, -0.999999999993254]` and the plane offset is `0.002400023378868673` m (`normal · point = offset`). `below_count` is 0. The larger underside of the same mesh has vertices below its plane and was rejected by this rule. The waveshare plate's largest face is vertical.

With that face on the support plane, the root height of a level mount is `0.8479921064715585` m.

## Table

The support plane comes from the frozen table collision mesh, whose SHA-256 is `06bf6bfe3e796af81a52a377167838a77697f709fe0747b6cb1916186cfba22c`. The support polygon, in meters, is the four top corners:

- `[-0.549114, -0.470594]`
- `[0.549114, -0.470594]`
- `[0.549114, 0.470594]`
- `[-0.549114, 0.470594]`

The measured support height is `0.845598` m. The check against that same value has error `0`. The floor used for a pedestal would be the table's minimum z, `0`. The can stays at its manifest pose. Its world bounds are x `[-0.094498, 0.018924]`, y `[-0.203977, -0.156509]`, z `[0.845598, 0.874827]` m. The target anchor is `[0.15, 0.1, 0.845598]` m. The manifest has no keep-clear region, so a cell is rejected for the anchor only when the footprint contains that point. The staging midpoint used for yaw is the average of the can and target XY, `[0.05610664692103205, -0.040121281150689095]` m.

## Mount grid

The grid is a 25 mm lattice over the support-polygon bounding box, 1755 cells. Each cell gets one reason, in this order: footprint leaves the support polygon, the face is off the plane, the base penetrates more than 1 mm, the footprint is within 20 mm of the can, the footprint contains the target anchor, the transformed base meshes are within 20 mm of the table or can in the narrow phase, then the horizontal shoulder-to-midpoint distance exceeds the extension-chain length `0.4131699028389965` m. Intended contact between `base_link` and the support top is excluded from the 20 mm rule. The 20 mm scene distance is a GJK distance on the convex hulls after an AABB prefilter.

| Reason | Cells |
| --- | ---: |
| Accepted geometric mount | 662 |
| `base_clearance` | 481 |
| `footprint_outside_support` | 323 |
| `insufficient_extension_room` | 200 |
| `footprint_near_can` | 75 |
| `footprint_covers_target_anchor` | 14 |

The 662 survivors are real tabletop mounts, so no evaluation pedestal was built and `pick_can` was not edited. Every cell, with its grid XY, root pose, yaw, and reason, is in `dataset/task_scene/reports/so_arm101_start_pose_correction_v1.json`. The footprints are in the blocked diagnostic.

Yaw is the rotation that aligns the horizontal shoulder-pitch-to-TCP direction, measured at the orientation seed in the root frame, with the horizontal direction from the cell toward the staging midpoint. The forward axis is that measured direction. It is not assumed to be root +X or root +Y.

## Ready posture

The TCP target is the staging midpoint at 125 mm, then 100 mm, then 150 mm above the support plane (`z = 0.970598`, `0.945598`, `0.995598` m). After those three heights, the search tries four XY offsets of exactly 50 mm at the 125 mm height. The approach is world −Z. Success is 5 mm and 5 deg on the existing 5D solver, with 40 iterations and damping `0.05`. The arm must then keep at least 10 percent of each joint's range as margin, stay at least 1 mm from itself and 20 mm from the table and can, and have a finite full-rank scaled task Jacobian. The normalized margin is `min(q - q_min, q_max - q) / (q_max - q_min)`. The reported minimum is over the five arm joints. The gripper command is `q_min + 0.75 (q_max - q_min) = 1.26536425` rad, and the positive direction opens.

`wrist_flex` limits are `[-1.65806, 1.65806]` rad, so the inner 10 percent band is `[-1.326448, 1.326448]` rad.

The search ran 18,536 solves: 662 mounts, four arm seeds, and the primary wrist roll. The primary roll is the middle of the URDF range, `0.048680` rad. The other roll fractions are refined only after a primary-roll candidate passes.

| Target | Solves inside 5 mm and 5 deg | Remaining solves |
| --- | ---: | ---: |
| 125 mm | 0 | 2648 |
| 100 mm | 57 | 2591 |
| 150 mm | 0 | 2648 |
| each 50 mm XY offset | 0 | 2648 |

All 57 solutions are at the 100 mm height, and every one has `wrist_flex` at the URDF upper limit `1.65806` rad. Their only rejection reason is `joint_margin`. The 20 mm scene check and the 1 mm self-collision check both passed for those rows. `minimum_clearance_m` in the diagnostic is the smaller of the self distance and the scene distance, so the stored values near `0.0014` m are self-collision distances above the 1 mm threshold. The closest of these rows is mount `tabletop_1265`: position error `0.003067` m, approach error `2.076` deg, joints `[-0.084221, -0.269982, 0.146498, 1.65806, 0.099987, 1.265364]` rad. The closest 125 mm solve, which missed the IK tolerance, has position error `0.0109` m and approach error `23.54` deg.

No row passed, so no ready joints, link positions, extension ratio, or task-mount Jacobian were stored. The extension denominator, if a pose is accepted later, is the sum of the URDF origin translations of `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper_frame_joint`: `0.4131699028389965` m.

### Downward workspace sample

This sample explains the rejections. It is a bound from 20,000 draws, not an exhaustive proof. The generator is NumPy `PCG64` with seed `20261121`. Each arm joint is drawn uniformly from the central 80 percent of its URDF range, and the gripper is held at `1.26536425` rad. A draw is kept when the TCP +Z axis is within 10 deg of world −Z. Of 20,000 draws, 1,078 meet that approach limit.

The height is `root_z + tcp_z_in_root - support_z`. The root height is the mean of the geometric survivors, `0.8479921064715585` m, and the support height is `0.845598` m. The maximum kept draw has `tcp_z_in_root = 0.06519190176859248` m, so

`0.8479921064715585 + 0.06519190176859248 - 0.845598 = 0.06758600824015104` m

above the support plane. The specified 100 mm staging height is above that sampled maximum. The joints of that maximum are `[-0.574693, -0.005616, 0.087906, 1.317509, -0.159518, 1.265364]` rad, with an approach error of `9.798` deg. Those joints lie inside the 10 percent margin. The probe also varies `wrist_roll` across the margin band, which covers the roll fractions the IK refinement did not reach.

## IK controls and reachability

Three FK-to-IK controls passed. Each control puts every joint at the same fraction of its URDF range (`0.3`, `0.5`, `0.7`), records the TCP, perturbs the seed by the fixed vector `[0.05, -0.04, 0.03, -0.02, 0.04, 0]` rad, and asks `solve_ik` to recover the TCP within 5 mm and 5 deg. The base for this run is the identity. A task mount was not available, so these controls qualify the solver on its own.

| Fraction | Position error | Approach error | Iterations |
| --- | ---: | ---: | ---: |
| 0.3 | 0.001087 m | 0.148 deg | 2 |
| 0.5 | 0.001552 m | 0.033 deg | 2 |
| 0.7 | 0.001081 m | 0.080 deg | 2 |

`dataset/task_scene/reports/so_arm101_reachability_v2.json` (SHA-256 `c6a85fce9b5844b3c56397beec670a403d46f6a4b24377917f8c09bb870dd69e`) has status `blocked` and reason `start_state_not_qualified`. The can evaluation did not run, and the nine task seeds were not drawn. A target can be called `kinematically_unreachable` only after these controls pass and all nine seeds fail at the qualified mount. That classification was not made. The origin-base report `so_arm101_reachability_v1.json` is unchanged, SHA-256 `b269edceac339126e31ebbbc6f7d21abd151ed89d16bd145e9a3ec50e473109a`.

## Trajectory, replay, and views

`dataset/task_scene/robot_state/so_arm101_ready_trajectory_v1/record.json` is `blocked` with reason `start_state_not_qualified`. Isaac was not started. The replay, the three camera views, and the new Mitsuba replay are blocked for the same reason. No images were written, so there are no mask pixel counts. Contact remains `not_measured`.

The quintic and the duration formula are unit-tested. `s(u) = 10u^3 - 15u^4 + 6u^5`. The segment duration is the maximum over joints of `1.875 |dq| / v_max` and `sqrt(5.7735 |dq| / a_max)`, rounded up to an integer number of `1/120` s steps. The acceleration bound is `2` rad/s² and is an evaluation choice. `v_max` is the smallest positive finite value among the URDF limit, the actuator `velocity_limit`, `velocity_limit_sim`, and the live articulation limit. The URDF file stores `10` rad/s on each controlled joint. The live actuator and articulation limits were not read. The historical no-contact record is unchanged, SHA-256 `2fdeaeb299497f24c28f46741479211398124eed746d1351970ab8d96d02315d`. `robot_view.png` is unchanged, SHA-256 `1998a1d3d33fe37bcef7df09ea245d73a5f9b1b4b1bf474c63b846ce9566b05f`.

## Tests

The focused set is `test_start_state.py`, `test_ready_trajectory.py`, `test_robot_reachability.py`, `test_robot_kinematics.py`, `test_task_scene_connector.py`, `test_collision_audit.py`, `test_gripper_geometry.py`, `test_gripper_geometry_v2.py`, `test_articulated_state.py`, and `test_robot_visual_replay.py`. Result: 66 passed, 0 failed, 7.16 s.

The full suite used `env -u LD_LIBRARY_PATH -u PYTHONPATH /home/cmoore/sensor_sim/.venv/bin/python -m pytest`. Result: 407 passed, 2 failed, 217.52 s. Both failures are the existing Phase 4 tests that open `outputs/phase3/frames/000/stokes/render.exr`. That file is still absent and was not created.

The loader tests cover a missing artifact, joint order, an unknown name, a bad quaternion, a joint outside its limit, a non-finite value, bad units, a URDF hash mismatch, a pedestal mount with a missing or mismatched mesh, an override with an empty reason, and base and joint application on a fake articulation. The real-mesh test checks that the selected mounting face has `below_count = 0`.

## What this cycle measured, and what it left closed

Measured: the origin settle, the mounting face and its hash, the table polygon, all 1755 mount cells, 18,536 staging solves, the 20,000-draw workspace sample, and the three identity-base IK controls.

Left unmeasured: a settled ready posture in Isaac, the live velocity limits, trajectory tracking error, camera masks, and a Mitsuba visibility render. The new scripts call `require_qualified_start_state` and return before starting Isaac or Mitsuba when the artifact is absent.

Code hashes: `start_state.py` `4d0820c134c9267bcc58a5e1c397f3dd5383d403651220a5da8a8936edbfbe56`, `ready_trajectory.py` `e5128ef59b8d78685b98b9f855e4cfee9a44adc2ec80ad7c8c08291070bbb291`, `robot_reachability.py` `197e2312bf090eff37bd3efc5dd136941b7dc0c8820700f48b3134874b1946e0`. The `pick_can` manifest SHA-256 remains `463d082c30e0e892a1842c696082799b28cbaeb02111cc9ee5e74c0d42e1db72`.

## Next action for each closed gate

- Ready posture. The 100, 125, and 150 mm staging heights sit above the sampled margin-constrained maximum of `0.067586` m. The 57 solutions that reach the 100 mm target put `wrist_flex` on its URDF limit and fail the 10 percent margin. A ready pose stays unwritten until the staging height or that margin rule is changed explicitly.
- Stage 4. It stays failed until a qualified ready pose exists and one can pre-grasp is reachable along a collision-free joint-space path. The v2 report does not classify the can.
- Stage 2. It stays blocked until the inward pad faces survive in a real collider and the four collider tests pass.
- Stage 5. It stays closed until Stage 2 and Stage 4 both pass.
- Trajectory and views. They stay blocked until `start_state.json` exists. The recorder, the replay, the camera script, and the Mitsuba script already stop on that missing file.
