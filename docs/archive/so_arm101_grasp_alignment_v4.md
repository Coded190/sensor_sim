# SO-ARM101 grasp alignment, attempt 4

The jaws were re-authored without the every-fourth-cluster skip. `top_1` reaches the pre-grasp in position and approach. It does not put a tangent pad on each side of the can, so the gripper was not closed and the can was not lifted or released.

Git HEAD before these edits is `b830a6e578ef4e5d8fdb9aea7519a805f49cb4f3`. Nothing was committed or pushed. The URDF, the source STLs, `start_state_v2`, the can pose, the gains, and the effort limits were left as they were. v1 through v3 stay historical. New files are under `dataset/task_scene/reports/so_arm101_grasp_alignment_v4/`.

Stage 2 is `blocked`. The grasp, the lift, and the release are `not_run`. The task is `blocked`.

## Why the old pads were incomplete

`pad_link_pieces` already returns every inward cluster. The loss was in `_author` in `scripts/isaac/diagnose_so_arm101_pad_runtime_contact.py`: `if index % 4: continue`. That function is unchanged, so the v3 diagnostic still reproduces. v4 does not call it.

`PAD_MESHES` matches the URDF. The fixed jaw is `gripper_link` / `wrist_roll_follower_so101_v1.stl`. The moving jaw is `moving_jaw_so101_v1_link` / `moving_jaw_so101_v1.stl`.

## Convex decomposition, then explicit pieces

On the two original jaw prims the approximation was set to `convexDecomposition` and the decomposition API was applied. After physics initialization the cooked hull vertices are not exposed. The USD point count on those prims is null, and the decomposition attributes are limits (`hullVertexLimit`, `maxConvexHulls`, `voxelResolution`), not cooked vertices. Scene-query rays from the inward faces returned `hit: False`, so no 1 mm cooked-surface pass is claimed.

The fallback authors every valid cluster. There is no index filter. The inward set is all 329 `pad_link_pieces` clusters (187 fixed, 142 moving). The rest of each jaw is 188 coarser body clusters. The original jaw colliders are disabled in the same configuration, before the next reset. After initialization the inventory is 187 fixed inward, 142 moving inward, 188 body, 6 servos, and 2 wrist shapes. `source_still_enabled` is 0.

A 2 mm clustering of the whole meshes, which is the reference used by `jaw_variants`, keeps the inward faces within 0.28 mm of the cluster hulls on the moving jaw and within numerical noise on the fixed jaw. That is a plane distance of the source pad points, not a 0.5 mm point-to-triangle sample of the authored 4 mm pieces in both directions. The authored set is therefore not reported as a passed 1 mm exposed-boundary gate.

The moving-jaw link origin does not translate when the gripper joint moves, because the hinge is at that origin. A point 20 mm from the hinge in the link frame moves 3.99 mm when the joint changes by 0.2 rad. Pieces parented to `moving_jaw_so101_v1_link` follow that motion. The jaw gap between the cluster clouds stays open.

## The reachable pose is not a tangent pinch

`solve_ik` is still the five-constraint solver: 3 position components and 2 approach components, damping 0.05, called at 1 mm and 1 deg. Full orientation, including roll, is reported and does not gate.

`top_1` from the start seed reaches 0.29 mm and 0.012 deg of approach, with arm margin 0.133. The full orientation residual is 24.95 deg. The other six grasps do not meet the 1 mm / 1 deg task from the four seeds. The same seven candidates at the 12 nearest accepted mounts also fail.

The stored-patch rule requires the projected side clearance to agree with the nearest-surface gap within 5 mm, so a piece that touches an edge is not treated as the side contact. At the `top_1` pose the nearest-surface gaps are +0.87 mm fixed and +8.36 mm moving. The projections of the selected clusters are −34.3 mm and −59.1 mm. The aperture identity of those four projection scalars is 0, and the can width on that axis is 51.8 mm. The projections and the surface gaps are not the same measurement, so the candidate does not pass. No fixed cluster at that pose has a projected clearance within 5 mm of its own surface gap.

`clearance_mismatch.png` shows the two pairs of numbers in millimetres.

No candidate passed the pad gate, so the gravity hold was not started. Inverse dynamics was not read.

## Contact at the open pose

A fresh process with the repaired colliders, the frozen can, and the start pose recorded 120 steps. There were 4829 raw pad/can headers. The compressive normal impulse, defined as the impulse component opposing the contact normal, has maximum 0. A tangential impulse would also be excluded; these headers do not carry a compressive normal load. They are still pad/can entries, so the no-contact Stage 2 case does not pass. The single-pad and bilateral cases were not run on this pose.

## What did not run

The close, the 10 mm hold, and the release need a candidate whose pads face opposite sides of the can, a quiet contact baseline, and all four Stage 2 cases. Those gates are not met. The lift and the release are `not_run`.

Focused grasp tests: 31 passed. The full suite is 460 passed and 2 failed in 226.87 s. Both failures are the existing Stokes EXR tests in `tests/test_phase4.py`.

| File | SHA-256 |
| --- | --- |
| `src/sensor_sim/scene_gen/jaw_collision.py` | `8e2518a98f5da503a14ccc6f22a6eb213838f01a64f7eac8051240a413b8d69d` |
| `src/sensor_sim/scene_gen/grasp_alignment.py` | `1bcf4f5f8fa3eed99605a7138a319b7d981e4bfcb942874ce4c73e0d8b59116d` |
| `tests/test_grasp_alignment.py` | `2db8ece2894d870c849496b9c65da53cbb0fba46d60cb38285862547a1d7286c` |
| `scripts/solve_so_arm101_grasp_v4.py` | `b1692bcd4d5d8da1f6eb78b682cedea60f7325fcb766ee379ddc5b945eb4d078` |
| `scripts/isaac/diagnose_so_arm101_grasp_v4.py` | `37a5a9c1181b64bcc306b9ae186fdca18983159090027aa5244394c205661b8d` |
