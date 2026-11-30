# SO-ARM101 blocker resolution, version 2

The can stayed where the frozen `pick_can` manifest places it. The search looked for a supported tabletop mount and an open gripper around that can. Jaw collision, the recording callback, tracking, and camera visibility were measured separately. A written pose is an open-gripper pre-grasp. It is not a physical grasp, and Stage 2 did not pass, so Stage 5 stays closed.

## How the numbers are defined

- Arm-joint margin is `min(q - q_min, q_max - q) / (q_max - q_min)` over `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, and `wrist_roll`. The gripper is not part of that minimum. Ten percent is the qualified threshold. Five, two, and zero percent are conditional.
- Settle error is the absolute difference between the commanded joint position and the measured position after 60 steps at `1/120` s, which is 0.5 s. The tolerance is 0.02 rad.
- Open jaw gap is the distance between the mean of the fixed-pad vertices and the mean of the moving-pad vertices at gripper command `1.26536425` rad. The provisional 110.2 mm aperture is not this measurement. The measured gap is 0.063967 m.
- Pad deviation is the distance from an inward pad vertex to the nearest convex-piece surface. The limit is 1 mm.
- Tracking error is the absolute difference between the quintic joint target and the measured joint position. The maximum and the RMS are taken over every joint and every sample. The operative velocity limit is the smallest positive finite value among the URDF, the actuator, and the live articulation. The URDF value of 10 rad/s is recorded and is not the limit that timed the motion. The acceleration bound of 2 rad/s² is an evaluation choice.
- Visibility counts are pixels in the rendered RGB image. A robot pixel has all three channels above 0.15. A table pixel is green-dominant. A can pixel is red-dominant.

## What passed

The mount face is still `base_so101_v2`, mesh SHA-256 `bb12b7026575e1f70ccc7240051f9d943553bf34e5128537de6cd86fae33924d`, with `below_count` 0. On the 25 mm grid with yaw offsets of -30, -15, 0, +15, and +30 deg, each of the seven grasps that fit the open jaw had about 4,250 accepted cells out of 8,775.

The settled pose is mount `grasp_900076_-15` for the top grasp `top_1`. The root is `[-0.049114, -0.333094, 0.847992]` m with quaternion `[0.721959, 0, 0, 0.691936]` wxyz. The open gripper command is held. The arm margin is 0.1349. After 0.5 s of gravity the largest joint error is 0.01754 rad, on `shoulder_lift`. The kinematic TCP difference between the commanded joints and the settled joint readings is 0.00353 m. That difference is forward kinematics of the two joint vectors. It is not a body pose read from the simulator. The file is `dataset/task_scene/robot_state/so_arm101_start_state_v2/start_state.json`, SHA-256 `b2e340e3d401e6bda96dcad695cae7febc24f39055d68d43f562b6b627cbcc5f`.

Hover had reachable solutions. Pre-grasp had 21 solutions with at least 10 percent margin and no 1 mm collision. The solved set is the nearest mounts, not every accepted cell.

The jaw clusters at 2 mm keep the inward pads within 0.00028 m of the convex pieces, and the gap between the jaws stays open. The recording callback, using the CPU cube drop, reported `CONTACT_FOUND` for `/World/Cube` at step 7. The cube fell from 0.0709 m to 0.0250 m. Tracking used a live velocity limit of 1.5 rad/s on every joint. The maximum tracking error is 0.05914 rad and the RMS error is 0.02509 rad. The visibility renders show the robot, the table, and the can. Frame 0 has 831 robot pixels, 16,050 table pixels, and 17 can pixels. Frame 119 has 924, 16,280, and 148.

## Origin settle

With gravity, the origin command `[0, 0, 0, 1.57, 0, 0]` leaves `shoulder_lift` 0.04691 rad from the target after 0.5 s, and the applied effort sits on the configured limit of 1.9. The same command with gravity disabled finishes within 5e-8 rad and with zero effort. The joint names match the controlled order, the target does not change during the trace, and `shoulder_lift` is not on a position limit. The contributing causes are the gravity load and the effort limit. This diagnosis did not block the can search, and the gains were not changed.

## What is still blocked

Stage 2 is blocked. The geometry comparison passed, and the fixture's pad pieces read back as `convexHull`. The no-contact case stayed silent. The fixed, moving, and bilateral cases also recorded zero contact events, including after the probe was placed on the simulated pad point. No lift was run.

The mounts outside the nearest solved set are indeterminate. They were not solved, so they are not classified as unreachable. The geometric grasp targets were written and were not sent to IK. A geometric target is not a physical grasp.

The search solved the nearest 48 in-range mounts per grasp plus the 12.5 mm refinement of the closest 24. It did not solve every accepted cell. Doing that for about 4,300 accepted cells, four arm seeds, and nine wrist rolls was not completed.

## Tests

The focused grasp, jaw, camera, and IK tests passed. The full suite finished with 420 passed and 2 failed. Both failures are the existing missing Stokes EXR in `tests/test_phase4.py`. That EXR was not created.

## Next action

Do not close a physical grasp from `start_state.json` while Stage 2 is blocked. The next Stage 2 step is to confirm that the authored pad pieces are actually cooked into the PhysX scene, then repeat the fixed, moving, and bilateral cases. The origin pose should not be used as a ready pose. Its gravity error is explained by the effort limit, and changing the gains was out of scope.
