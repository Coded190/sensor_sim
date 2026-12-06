# SO-ARM101 grasp alignment, attempt 5

The authored jaw surfaces were measured against their own hulls. A library of opposing patches was searched with 256 Halton arm samples, a local refinement, and the 12 nearest accepted mounts. No sample puts both patches on opposite sides of the frozen can with both gaps in the 0–1 mm band at one gripper angle. The gripper was not closed, and the can was not lifted or released.

Git HEAD before these edits is `b830a6e578ef4e5d8fdb9aea7519a805f49cb4f3`. Nothing was committed or pushed. The URDF, the source STLs, `start_state_v2`, the can pose, the gains, the damping, and the effort limits were left as they were. v1 through v4 stay historical. New files are under `dataset/task_scene/reports/so_arm101_grasp_alignment_v5/`.

The search status is `no_candidate_found_in_tested_search`. Stage 2, the grasp, the lift, and the release are `not_run`. The task is `blocked`.

## Surface fidelity

The v4 figure of 0.28 mm is the 2 mm `jaw_variants` reference. It is not a measurement of the 4 mm pieces. v5 measures each inward cluster against that cluster's convex hull. An interior sample's distance is the slack to the nearest face plane. Hull vertices are measured back onto the source triangles. A centroid neighborhood is not used.

At a 4 mm cluster size the fixed jaw's source-to-collider maximum is 1.62 mm and the moving jaw's is 1.65 mm. The reverse direction stays under 0.2 mm. That fails the 1 mm gate. At 2 mm every kept inward cluster passes: 356 fixed clusters, maximum 0.61 mm, and 261 moving clusters, maximum 0.56 mm. The reverse maxima are 0.13 mm and 0.34 mm. The patch library uses these 2 mm clusters. A cluster whose hull fails is dropped.

Cooked convex-decomposition vertices are still not exposed by the USD mesh, as recorded in v4. No 1 mm cooked-surface pass is claimed. The preferred measured surface is the explicit 2 mm hull.

## Patch library and the search

A patch is one 2 mm inward cluster that passed the 1 mm measurement. Its normal is the thin axis of the cluster, pointed toward the other jaw. A pair is kept when the normals oppose by at least 0.5 and the open aperture is between 30 mm and 90 mm. The best 10 pairs are kept. Pair identity is the cluster key, not a v4 piece index.

The arm search uses the Halton sequence, seed 5, 256 samples, inside the inner 90 percent of each arm joint's URDF range. The start pose and the previous `top_1` joints are added. The gripper stays at the measured open command, 1.265 rad, during the arm search. A gap is the distance from the patch to the nearest can vertex, signed by the patch normal. It counts as facing the can only when the tangential miss is at most 5 mm. The fixed gap has to lie in [0, 1] mm before the jaw is swept, because the fixed pad does not move with the gripper. At that same open angle the moving gap has to still be larger than 1 mm, so the pose is not already driving the moving pad through the can. The sweep then looks for a later gripper angle where the moving gap is also in [0, 1] mm.

On the current mount the closest facing fixed gap is 26.5 mm, with a tangential miss of 0.6 mm. Refinement of that family reaches 11.4 mm and then stops. The best 20 samples do not enter the 1 mm band while the moving pad is still clear. Several nearby mounts put the fixed patch within 0.1 mm of a can vertex, but the paired moving patch is already through the can or its nearest can point is tens of millimetres off the patch normal. Those poses are rejected. The same search on the nearest accepted mounts does not add a passing pair. The result is `no_candidate_found_in_tested_search`. It is not a claim that no pose exists outside this sample set.

## Images

Four orthographic views were captured from the Isaac scene at the closest facing pose, with the gripper still open. The USD camera projection was set to `orthographic` and read back as `orthographic` before and after the capture. The files are `hover_front_ortho.png`, `hover_side_ortho.png`, `hover_top_ortho.png`, and `hover_gripper_ortho.png`. Full views are 1920×1080 and the gripper view is 1600×1200. They are labeled `diagnostic_only`. Grasp-ready images were not written.

The views show the arm and the table. They are not a grasp. The search had no pose in which both pads face opposite sides of the can inside 1 mm.

## What was not run

Gravity settle, the jaw-close sweep on a passer, the four Stage 2 contact cases, the close, the 10 mm / 1 s lift, and the release were not started. There is no passer to settle. v4 already recorded thousands of open-pose pad/can headers with zero compressive impulse; that record is historical and is not reused as a v5 Stage 2 pass.

## Tests

`tests/test_grasp_alignment.py` covers the Halton generator, the fixed-gap rejection above 1 mm, both gaps at one angle, the three contact classes, and the lexicographic rank. That file passed, 32 tests. The full suite is 461 passed and 2 failed in 227.34 s. The two failures are `tests/test_phase4.py::test_dolp_on_a_known_pixel_matches_polarization_maps` and `test_feature_stack_widths_and_order`. Both stop on the missing file `outputs/phase3/frames/000/stokes/render.exr`. That file was not created.
