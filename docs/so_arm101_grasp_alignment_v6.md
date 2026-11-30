# SO-ARM101 grasp alignment, attempt 6

The v5 nearest-vertex gap and the PCA patch normal were replaced with a closest point on the can triangles and an area-weighted exposed-triangle normal. A Sobol search of 4,096 arm samples on the current mount and 23 other mounts did not produce a pose where both pads meet opposite sides of the can inside 1 mm at one gripper angle. The can was not grasped, lifted, or released.

Git HEAD before these edits is `b830a6e578ef4e5d8fdb9aea7519a805f49cb4f3`. Nothing was committed or pushed. The URDF, the source STLs, `start_state_v2`, the can pose, the gains, the damping, and the effort limits were left as they were. v1 through v5 stay historical.

The search status is `no_candidate_found_in_tested_search`. That label covers the tested joint domain, the 24 mounts, and the 40 patch pairs. It is not a claim that no other pose exists. Stage 2, the grasp, the lift, and the release are `not_run`. The task is `blocked`.

## What was wrong in v5

`_gap` in `scripts/solve_so_arm101_grasp_v5.py` takes the nearest can vertex. `_normal` takes the thin axis of the cluster. Replaying the v5 refined pose, whose vertex gap was 24.0 mm, with the triangle query gives a Euclidean distance of 15.6 mm, a signed normal gap of −2.2 mm, and a tangential miss of 15.5 mm. The pad and can normals do not oppose. Those three numbers are different measurements. A small Euclidean distance is not an opposing contact.

The signed normal gap is `dot(c - p, n_pad)`. The tangential miss is the remainder of `c - p`. It is used as a tangent-plane separation only when the normals satisfy `dot(n_pad, n_can) <= -cos(5 deg)` and the tangential miss is within 5 mm. Overlap is not inferred from that expression.

## Authored surfaces and the can axis

The 2 mm inward clusters stay within 1 mm of their own hulls: fixed maximum 0.61 mm over 356 clusters, moving maximum 0.56 mm over 261 clusters. After dropping inconsistent normals, 170 fixed and 81 moving clusters remain, merged into 79 fixed and 42 moving regions. This is the authored-geometry result. It is not a cooked PhysX surface. The runtime does not expose cooked decomposition vertices, so that 1 mm criterion is unmet. No runtime registration pass is claimed for this attempt.

The can collision extents in the source frame are 113.4 mm, 47.5 mm, and 29.2 mm. The longest source axis and the principal axis of the world collision vertices differ by 2.52 deg, so the stations use that shared axis. Six stations lie on the middle 60 percent of the axis.

## Search

Samples fill the inner 80 percent of each arm limit, which leaves 10 percent at each end. The generator is scrambled Sobol, `d=5`, seed 5, `random_base2(12)`, so the count is 4,096. The current mount `grasp_900076_-15` is included, plus the 23 accepted mounts whose root-to-can distance is closest to 0.28 m. Other accepted mounts were left out of the detailed search for that reason. Exact triangle distance was run on the best 50 screened poses, and 10 were refined.

Contact-target IK, using the pad centroid and the TCP offset in the gripper link, solved 0 of the recorded seeds at 1 mm and 1 deg. The closest exact poses put the fixed patch within 1 mm of a can triangle, sometimes with a signed gap of about −0.2 mm, while the moving patch stays about 1.5 mm to 4.5 mm away at the same angle. The closing sweep does not bring both signed gaps into `[0, 1]` mm together with opposing normals. None of the five geometry gates needed for settling were passed, so gravity settle was not started.

## Images

Four orthographic hover views of the frozen scene were captured from the Isaac simulation. The USD projection was set to `orthographic` and read back before rendering. They are `hover_front_ortho.png`, `hover_side_ortho.png`, `hover_top_ortho.png`, and `hover_gripper_ortho.png`. Grasp-ready images are `not_run`.

## Tests

`test_exact_surface_distance_keeps_gap_and_tangential_miss_separate` checks parallel-plane separation, overlap, an interior closest point, the inner-80-percent limits, and a reproducible 4,096-sample Sobol draw. The grasp file passed, 33 tests. The full suite is 462 passed and 2 failed in 226.12 s. The failures are the two Stokes tests, which stop because `outputs/phase3/frames/000/stokes/render.exr` is missing.
