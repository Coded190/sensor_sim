# SO-ARM101 runtime contact and one simulated lift

Git HEAD at the start of this run was `b830a6e578ef4e5d8fdb9aea7519a805f49cb4f3`. The working tree was already dirty. `start_state_v2`, the v2 reports, the frozen can pose, the gains, the friction, and the contact offsets were left unchanged. Physics ran on CPU. AppLauncher still logs `cuda:0`; `SimulationContext` device `cpu` is the device used here.

## What the counters mean

`callback_invocations` counts entries into the PhysX contact callback. `raw_event_count` counts headers stored before any path filter. `decoded_event_count` counts headers whose paths contain the requested body. An empty decoded list is not a silent callback. Contact `separation` is the PhysX value in meters; a negative value is penetration. Bilateral duration is the number of timesteps that contain both a fixed-pad and a moving-pad header, times `1/120` s. Can height above the table is the can root `z` minus the support height `0.845598` m. The can asset origin is the bottom of the can when it is resting, so this height is the bottom clearance. The arm margin is the minimum, over the five arm joints, of the distance to the nearer limit divided by that joint's full range. IK accepts a pose at or under 5 mm and 5 deg. The gripper joint is not part of the margin.

## Can

The live can has one dynamic rigid body at `/World/Can` and one collision mesh at `/World/Can/Collision/geometry/mesh`. That mesh is enabled, uses `convexHull`, and carries `PhysxConvexHullCollisionAPI`. Its world bounds match the task-scene can. The material read back as static friction 0.60, dynamic friction 0.50, and restitution 0. A copy dropped from 20 mm above the support returned to `z = 0.845599` m and stopped. It did not fall through the table.

That landing produced no callback until the can was spawned with `activate_contact_sensors` and a contact sensor was created before `sim.reset()`. The passing drop then recorded 47 callback invocations and 47 raw headers. Applying the report API only after reset, or enabling the sensor extension without the sensor, left the callback at zero even though the can still landed. The subscription object also has to stay referenced. Dropping it made the cube-drop control silent while the cube still reached the ground.

## Pads

After physics initialization, 83 authored pad pieces were collision-enabled, were not instance proxies, and named either `gripper_link` or `moving_jaw_so101_v1_link` as the rigid-body ancestor. Their approximation read back as `convexHull`. The original jaw collision prims are instance proxies, so a direct edit of those prims is rejected. The links were uninstanced before the new pieces were added, and the source jaw collisions were then disabled.

A box on `gripper_link` and a box on `moving_jaw_so101_v1_link` both reported contact with a dynamic probe. The same probe missed the imported hulls when it was placed on the USD time-0 bounds. Those bounds do not follow the physics pose of the link. Placing the probe from the live body pose plus the hull's link-frame centroid produced contact on both pads. The fixed-pad sample is `pad_piece_fixed_4` against the probe, with separation `-0.00213` m, which is the commanded 2 mm overlap. The first raw headers in that run are the servo, and those headers were not counted as the pad result.

## Four Stage 2 cases

With the can mesh center placed on the physics pose of the pads, the four cases passed with gravity off and again with gravity on. The no-contact can stayed at `(2, 0, 1)` and produced no pad headers. The fixed-only and moving-only cases reported only the requested pad. The moving-only case disabled the other pad's pieces because the can is larger than the open gap and otherwise hits both. The bilateral case kept both pads enabled. Both pads reported together for 1.5 s, which is longer than the required 0.05 s.

The can-center placement penetrates the pads. The fixed-pad sample separation is about `-0.011` m, and the contact is 24 mm from the mean of the eight piece centers used as the placement target. That 24 mm figure is not the distance to the contacted piece. The 1 mm surface check is therefore not met for the can cases. Pair identity and duration passed. The surface-distance metric did not. Stage 2 is `partial`.

## Grasp path

`top_1` was solved from the saved pre-grasp at mount `grasp_900076_-15` with damping 0.05. The position error is 3.66 mm and the approach error is 0.0027 deg. The minimum arm margin is 0.126. The TCP moves 5.98 mm from the pre-grasp to the grasp, so the sampled path has the start and the goal. Scene clearance on that path passed, including the base contact with the table support being excluded. This is a kinematic path. It is not a grasp.

## Simulated lift

The lift used the frozen can pose and the saved root and joints. Gains, friction, and contact offsets were not changed. After one physics step the gripper joint was still 1.265 rad and the can root was already at `z = 0.83944` m, 6.2 mm below the support, with only fixed-pad contacts. The close command then reduced the measured gripper joint by 1.003 rad, to 0.263 rad, so the closing direction was measured rather than assumed. Bilateral contact remained zero. The can finished at `z = -23.16` m. The 10 mm arm lift was not started. The result is a failed simulation, not a physical-world grasp test. Stage 5 stays closed.

## Root cause of the earlier zero-contact runs

The v2 pad fixture applied the report API to the probe after reset and placed that probe on a USD centroid. In this runtime a contact header is produced when three things are true together: the subscription stays referenced, the owning body is created with contact reporting active, and the other shape actually overlaps the physics pose. The cube, the can, both primitive boxes, and both imported pad sets all report once those conditions are met. USD readback of `convexHull` was not, by itself, that evidence.
