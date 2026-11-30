# SO-ARM101 grasp alignment, attempt 1

The lift scene now spawns the dining table before physics starts. With that table, the can stays on the support. The open-jaw alignment puts both inward pad faces several millimetres from the can. The close then hits the can with the moving jaw, saturates the existing gripper effort limit, and the servo collider meets the can. The lift was not started.

Git HEAD is `b830a6e578ef4e5d8fdb9aea7519a805f49cb4f3`. The working tree was already dirty with the task-scene scripts. Nothing was committed or pushed. The frozen `pick_can` manifest, the can pose, `start_state_v2`, the gains, the effort limits, the friction, and the contact offsets were left as they were. The earlier stage 2 reports were not overwritten.

## What changed in the lift scene

`_lift` in `scripts/isaac/diagnose_so_arm101_pad_runtime_contact.py` now calls `_spawn_table()` after the robot is created and before the can is created and before `sim.reset()`. The table is the same USD the passing can drop used, placed at the world origin with identity rotation.

On that stage the collision mesh is `/World/Table/Collision/geometry/mesh`. `CollisionAPI` is applied and `physics:collisionEnabled` is true. The mesh approximation attribute reads `none`, so PhysX is using the triangle mesh rather than a convex hull. The prim has no rigid-body API, so the body is static. Its world bounds are `x [-0.549114, 0.549114]`, `y [-0.470594, 0.470594]`, `z [0, 0.845598]`. The support height used below is the top of those collision bounds, `0.8455979824066162` m. That is `1.8e-8` m below the nominal `0.845598` m. No pair filter was authored on this table.

## Support tests

Each case is a fresh CPU process. The can bottom is the lowest corner of the collision mesh after the live root pose is applied. A case passes when a can–table contact header is present, the bottom stays within 1 mm of the collision-surface height, the absolute vertical speed stays below 0.01 m/s for the last 20 steps, and the bottom does not drift down.

| Case | Scene | Status | Bottom error | Last vertical speed | Contact headers |
| --- | --- | --- | --- | --- | --- |
| A | table and can | passed | `-3.8e-7` m | 0 | table 47 |
| B | A, plus the robot, pad pieces disabled | passed | `-3.8e-7` m | 0 | table 47, no robot |
| C | B, with the pad pieces enabled | passed | `+5.1e-7` m | 0 | table 53, fixed pad 174, moving pad 0 |

A, B, and C all pass, so the can that fell through the earlier lift fell because that scene never spawned the table. The fixed-pad headers in C are the separate geometry problem: at the saved pre-grasp the fixed pad is already inside the contact offset.

## Pad surfaces and the closing direction

Signed separation is the GJK witness distance between one convex pad piece and the can convex hull, using the live physics poses. Positive is a gap. Negative is a penetration. This is not a visual-mesh distance and not a centroid distance. When the shapes overlap, the penetration depth is the smallest support along the centroid axis and the principal axes. It is not a full expanding-polytope depth.

At the saved open pre-grasp:

- Fixed inward face `pad_piece_fixed_16`: gap `0.512` mm. The normal points almost in `+Y`, `[0.033, 0.999, 0.001]`. Both witness points sit at `z = 0.849` m, on the side of the can.
- Moving inward face `pad_piece_moving_248`: gap `21.8` mm. Its normal is `[-0.208, -0.863, -0.461]`, so this face is partly above the can.
- Nearest moving piece of any orientation: gap `11.0` mm, normal almost `-Z`. That is a piece above the lid, not the pinch face.
- Nearest pair of any fixed and moving pieces: `0.656` mm. That pair is the hinge, which stays near at every gripper angle. It is not the aperture.
- Can width projected on the measured closing direction: `51.1` mm.
- Angle between the can's vertical axis and the closing direction: `146.8` deg.

The closing direction was measured by commanding `+0.02` rad and `-0.02` rad from the open joint, recording the moving-pad centroid motion, and restoring the joints. The negative step moves the moving pad toward the fixed pad. The closing sign is `-1`. The unit direction is `[-0.0033, -0.548, -0.837]`. The pad moves `74.5` mm per radian along that direction, so a `0.02` rad step is about `1.5` mm of pad motion. The joint error after restoring the original command was below `1e-7` rad.

The fixed pad meets the can first because its inward gap is `0.51` mm while the moving inward gap is `21.8` mm. A `0.51` mm gap is inside the contact offset, which is why test C already reports fixed-pad headers before any close. The moving jaw has about `0.29` rad of travel left before that inward face would reach the can, and the gripper joint at `1.265` rad has room below that. The travel is not the thing that stops the close. The jaw's closing motion is aimed down as well as sideways, so a piece of the moving jaw meets the can before the two inward faces meet.

The surfaces, the closing arrow, and the witness segments are in `dataset/task_scene/reports/so_arm101_grasp_alignment_v1/pad_can_gaps.png`.

## Open-jaw alignment

`solve_ik` now takes `position_tolerance_m` and `approach_tolerance_deg`. The defaults remain 5 mm and 5 deg. This solve used 1 mm, 1 deg, and damping `0.05`. Those gates are the TCP position error and the angle between the TCP approach axis and the target approach. They are not clearance and they are not contact.

The target is the saved pre-grasp TCP translated by `[-0.38, -11.4, -0.007]` mm. That shift is the translation along the fixed-face normal that equalizes the two inward gaps. The predicted equal gap is `11.9` mm. The can pose was not moved. The gripper joint stays at the open command, `1.26536425` rad.

The solve from `top_1` at mount `grasp_900076_-15` reached a TCP error of `0.569` mm and an approach error of `0.013` deg. The minimum arm margin is `0.108`, above the `0.10` gate. The margin is the smallest, over the five arm joints, of `(q - q_min)` and `(q_max - q)`, divided by that joint's range. The gripper is excluded. The approach path has 9 samples, including both ends, with at most 2 mm of TCP translation and 1 deg of TCP rotation between samples. The base, the wrist mesh, and the servo mesh stay at least 2 mm from the can on those samples, and the witness-point gaps stay positive.

After the controller tracked that path, the live inward gaps were `14.4` mm on the fixed pad and `8.6` mm on the moving pad. The can bottom was still on the support. The arm's steady residual on the last sample was `0.027` rad, which is outside the `0.02` rad band accepted for the saved start state. It is the shoulder residual under gravity. The live gaps, not that residual, were the gate for closing.

## Closure

The close commands the measured closing sign. The first step is `0.02` rad. After any pad–can contact header, the next commands are `0.005` rad. A step is settled only when the measured gripper joint stays within `0.005` rad of the command for three consecutive steps. The command advances from the last command, not from the lagging measurement.

| Step | Command, rad | Measured, rad | Nearest moving gap | Inward moving gap | Can motion | What arrived |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 0 | 1.2453 | 1.2500 | 2.5 mm | 6.7 mm | none | moving piece 228, separation `+2.47` mm, still on the table |
| 1 | 1.2403 | 1.2450 | 1.6 mm | 12.0 mm | none | the same moving piece, closer |
| 2 | 1.2353 | 1.2653 | 0.2 mm | 0.2 mm | 3.1 mm, 2.0 deg | effort `2.5` N·m, servo `sts3215_03a_v1` separation `-4.35` mm |

The gripper effort on the first two steps was about `0`. On the third step the applied effort reached the existing limit of `2.5` N·m, the measured joint moved back to the open value instead of toward `1.235` rad, and the servo collider on `gripper_link` penetrated the can. Two fixed-pad headers appeared in that same step, so the fixed pad was not yet a sustained contact. Bilateral contact requires both pads on the same step for six consecutive steps, which is `0.05` s at 120 Hz. The run had zero such steps.

The close stopped there. The can was still on the table. The horizontal motion, `3.1` mm, was under the `5` mm abort, and the rotation, `2.0` deg, was under the `5` deg abort. The effort limit, the loss of joint tracking, and the servo collision are the abort. The command and the measured joint are in `closure_history.png`.

## Lift

The lift was not started. The gate is sustained bilateral contact on the can mesh, and that gate was not met. There is no 0.5 s hold and no quintic. Stage 5 does not pass.

The lift code, which did not run, would have used the smallest positive finite limit among the URDF velocity, the actuator `velocity_limit_sim`, and the live articulation limit, with the evaluation acceleration bound of `2` rad/s². That bound is an evaluation choice, not a measured hardware limit. A hold passes only when the lowest can-bottom sample stays at least 10 mm above the support for the whole second and both pads are still in contact. Slip is a can motion relative to `gripper_link` above 5 mm or 5 deg, or the loss of either pad.

## Status

| Item | Status | Reason |
| --- | --- | --- |
| Support A, B, and C | passed | the can rests on the table collision surface |
| Surface gaps | measured | fixed face 0.51 mm, moving face 21.8 mm, closing sign −1 |
| Open-jaw alignment | passed | 0.57 mm, 0.013 deg, margin 0.108, live gaps 14.4 mm and 8.6 mm |
| Closure | failed | servo contact, gripper effort at 2.5 N·m, joint did not track |
| Lift | not_run | bilateral contact was not established |
| Stage 2 | partial | the earlier four contact cases still lack the 1 mm surface check |
| Stage 5 | failed | this lift did not hold, because it was not started |

The old 11 mm embedded-can placement is not a stage 2 pass.

## Files and tests

Changed for this attempt:

- `scripts/isaac/diagnose_so_arm101_pad_runtime_contact.py`
- `scripts/isaac/diagnose_so_arm101_can_support.py`
- `scripts/isaac/execute_so_arm101_grasp_lift.py`
- `scripts/solve_so_arm101_grasp_alignment.py`
- `src/sensor_sim/scene_gen/grasp_alignment.py`
- `src/sensor_sim/scene_gen/robot_reachability.py`
- `tests/test_grasp_alignment.py`

Outputs are under `dataset/task_scene/reports/so_arm101_grasp_alignment_v1/`. SHA-256 hashes and the test counts are in `final_report.json`.

The focused file `tests/test_grasp_alignment.py` passed 16 tests. They cover the table spawn in `_lift`, the A/B/C interpretation, the bottom-height rule, signed separation, the closing sign, the centering shift, the 1 mm / 1 deg gate with the 5 mm / 5 deg defaults left in place, the path sampler, the 0.02 rad and 0.005 rad steps, continued closure past a fixed-pad contact until a real abort, the servo and effort aborts, six consecutive bilateral steps, the strictest velocity limit and the 2 rad/s² bound, the 10 mm hold, and slip.

The full suite was `445` passed and `2` failed in `226.13` s. Both failures are the existing missing Stokes EXR tests in `tests/test_phase4.py`: `test_dolp_on_a_known_pixel_matches_polarization_maps` and `test_feature_stack_widths_and_order`. That EXR was not created.
