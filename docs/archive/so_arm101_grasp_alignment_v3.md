# SO-ARM101 grasp alignment, attempt 3

The pinch was not established, so the arm was not settled under a grasp and the lift was not run. Two independent gates fail before a close is allowed. The source inward patch is not on the collision surfaces that the runtime actually enables, and every candidate that reaches the pre-grasp still misses the 1 deg full-orientation gate.

Git HEAD before these edits is `b830a6e578ef4e5d8fdb9aea7519a805f49cb4f3`. Nothing was committed or pushed. The frozen `pick_can` manifest, the can pose, `start_state_v2`, the gains, the damping, the 1.9 N·m arm and 2.5 N·m gripper effort limits, the friction, and the contact offsets were left as they were. v1 and v2 stay historical. New measurements are under `dataset/task_scene/reports/so_arm101_grasp_alignment_v3/`.

Stage 2 stays `partial`. v1 stays a historical failure. v2 stays a historical failure with lift `blocked`. v3 is `blocked`. The lift is `not_run`. Stage 5 does not pass.

## Active pad colliders

`wrist_roll_follower_so101_v1.stl` is the fixed entry in `PAD_MESHES`. The runtime map does not treat that filename as the enabled collider. After the pad pieces are authored, the stage has 100 collision shapes. Each enabled shape has one role: 47 `fixed_pad`, 36 `moving_pad`, 6 `servo_housing`, 2 `wrist_or_wrist_roll`, and 7 `other_robot_collision`. The original jaw collisions are disabled, so a source mesh and its generated pieces are not both enabled. The duplicate list is empty.

The author keeps every fourth cluster from `pad_link_pieces` (`index % 4 == 0`). The source inward set has 187 fixed clusters and 142 moving clusters. The enabled sets have 47 and 36. Comparing the source patch points with the enabled mesh vertices gives a maximum nearest-point distance of 10.45 mm on the fixed jaw and 10.11 mm on the moving jaw. The 1 mm representation gate fails. That is a collider-geometry failure. The omitted clusters are not contact surfaces.

Contact-offset getters on those shapes are defaulted. Seventeen return no value and eighty-three return `-inf`. A missing attribute is not a zero offset. No offset was changed.

## Closing axis and the aperture identity

The closing direction is the centered finite difference of one moving-patch reference point, `u_close = normalize((p(q+δq) − p(q−δq)) / (2 δq))`, with `δq = 0.01` rad. At the `top_1` start seed the direction changes by 5.73 deg across the three sampled jaw angles. The URDF hinge is the rotation axis. Its angle with `u_close` is not an error.

`s(p) = dot(p, u_close)`. On one station:

- aperture is `s_fixed − s_moving`
- can projected width is `s_can_fixed − s_can_moving`
- fixed-side clearance is `s_fixed − s_can_fixed`
- moving-side clearance is `s_can_moving − s_moving`

Positive clearance is a gap. These four scalars are computed from the same projections, so their identity residual is 0. That residual is not a measurement of the nearest surface. The v2 distances 21.3 mm and 34.3 mm stay nearest-surface distances and are not these side clearances.

At the `top_1` start seed the selected clusters are `pad_piece_fixed_55` and `pad_piece_moving_210`. Their projections give aperture −41.5 mm, can width 51.8 mm, fixed-side clearance −34.3 mm, and moving-side clearance −59.1 mm. The identity holds. The nearest-surface gaps of the whole jaw clouds are a different pair of numbers: +0.87 mm fixed and +8.36 mm moving. `grasp_frame.png` shows the two selected clusters in the world YZ plane. They are not opposite faces of one can cross-section. A negative projected clearance on that pair is overlap of those clusters with the can's projection, not a pinch.

The can width along this axis, 51.8 mm, is the remeasure of the old 51.1 mm width. The old 63.967 mm jaw gap is not this aperture.

## Pairwise contact onset

The sweep moves the can root along world Y from +40 mm to −10 mm at the start pose and records the first raw header. It does not change offsets.

| Pair | Result | Header separation |
| --- | --- | --- |
| can / fixed pad | first header at a commanded Y shift of 10 mm; the previous sample, 12 mm, was clear | +2.504 mm |
| can / moving pad | no header in this sweep | not observed |
| can / servo | no header in this sweep | not observed |
| can / wrist-roll follower | no header in this sweep | not observed |

The 10 mm to 12 mm bracket is a commanded root shift, not a per-shape PhysX offset. The header separation, +2.504 mm, is the contact's own separation field. `per_shape_offset_m` is null.

## Candidates

Each of the seven grasps was solved from four seeds: the saved start arm, the last settled `top_1` pre-grasp, the elbow on the opposite side of its range, and the start arm with `wrist_roll` increased by 1 rad. The gates are 1 mm of TCP position, 1 deg of full TCP orientation, and 1 deg of approach-axis error. The TCP pose is `T_world_gripper_link * T_gripper_link_tcp`. The margin is the smallest, over the five arm joints, of the distance to the nearer limit divided by that joint's range.

`solve_ik` matches position and the approach axis. It does not match roll about that axis. The best `top_1` seed is the start state: position error 0.3 mm, approach-axis error 0.01 deg, full orientation error 24.95 deg, arm margin 0.133. The other three `top_1` seeds are 26.3 deg, 10.9 deg with no IK convergence, and 83.9 deg. Every other grasp fails the same full-orientation gate. The label is `not_solved_with_tested_seeds`.

The same seven candidates were repeated at the 12 nearest accepted mounts, ranked by root distance from `[-0.049114, -0.333094, 0.847992]` and then by yaw. The current mount is the nearest. None passed. The grid was not rerun.

No candidate passed the patch map and the full-orientation gate, so the gravity hold was not started. Inverse dynamics was not read. The close and the lift were not started. The lift status is `not_run`.

## Contact calibration

The v2 floor of 0.283 N·s is not used. Three fresh processes recorded raw impulses. An intended event is a raw header whose collider names contain the can and one pad. Mean force, when used, is `normal_impulse / dt` with `dt = 1/120` s. No filtered force was read.

| Process | Fixed-can headers | Moving-can headers | Max intended impulse |
| --- | --- | --- | --- |
| Open start pose, 120 steps | 325 | 0 | 0.0881 N·s |
| Gripper command 0.4 rad, labeled fixed probe | 363 | 46 | 0.172 N·s |
| Gripper command 0.2 rad, labeled moving probe | 452 | 149 | 0.199 N·s |

The open pose already produces fixed-pad impulses, so it is not a quiet baseline. Both gripper commands contact both pads, so they are not single-pad probes. The quiet maximum, 0.088 N·s, sits inside the range of the commanded contacts. The two distributions are not separable. Load-bearing classification is not qualified, and a close cannot claim a loaded grasp.

The earlier moving-pad event of 0.0057 N·s, on `pad_piece_moving_288` at separation −0.57 mm, is smaller than the open-pose fixed-pad impulses measured here. v2 recorded it without a fixed-pad header and without a held can. It is not treated as noise and it is not a grasp.

## Status

v3 is `blocked` at the collider-geometry gate: the source patch is up to 10.5 mm from an enabled surface. The full-orientation gate also fails, by 24.95 deg on the best seed, so there is no pose to settle or close. The lift is `not_run`.

Changed files and SHA-256:

| File | SHA-256 |
| --- | --- |
| `src/sensor_sim/scene_gen/grasp_alignment.py` | `2c81a5245f8b909ca369e927fe52daab01994bf335f9c7e2551d6ae6a74439ac` |
| `tests/test_grasp_alignment.py` | `5d88d6d8dee366e9840a345c6c710e19e984cf10d8b2ad06e246acbb8fe4d39a` |
| `scripts/solve_so_arm101_grasp_v3.py` | `5764ddb726bfc62e7ea2111a3d4f316af135efebd84c11492b479a30f8d9ac64` |
| `scripts/isaac/diagnose_so_arm101_grasp_v3.py` | `60c53b4139f6838a03bc6f4553c34a347132c6672ad9fa5b16f9e444e92f8414` |

The focused grasp tests passed: 29 passed in 0.13 s. The full suite is 458 passed and 2 failed in 226.64 s. Both failures are the existing Stokes EXR tests in `tests/test_phase4.py` (`test_dolp_on_a_known_pixel_matches_polarization_maps` and `test_feature_stack_widths_and_order`). They look for `outputs/phase3/frames/000/stokes/render.exr`, which is not part of this work.
