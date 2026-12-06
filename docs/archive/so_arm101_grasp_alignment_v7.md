# SO-ARM101 grasp alignment v7

The table does block the robot at the saved start pose. The first unintended pair is the fixed jaw mesh `wrist_roll_follower_so101_v1` against the table collision mesh. The mounting face of `base_so101_v2` also meets the support, and that pair is the intended mount. A 256-sample screen on the current mount found arm poses that lift the jaw clear of the support polygon. None of those poses put both pads on the can. The grasp, the lift, and the release were not run.

## How the states are defined

`clear` is a positive surface gap with no intersection. `proximity` is a positive gap inside the 2 mm pair onset used for this audit. `geometric_contact` is a gap at or below 0.5 mm. `penetration` is a robot sample inside the support polygon and more than 1 mm below the measured support height 0.845598 m. `loaded_contact` is a runtime pair with compressive impulse. The nearest-point distance is unsigned, so a low sample outside the support polygon is not a tabletop hit.

## What was measured

The support height rebuilt from the upward table triangles is 0.845598 m. At the start pose the base mounting face is 0.006 mm from that surface, over the polygon. The fixed-jaw follower has a sample 6.1 mm below the support and a nearest surface distance of 0.05 mm. The moving jaw stays 18.8 mm above the support.

Test A, robot and table, no can, 120 steps, reported 121 robot/table events. The two collider pairs are the follower and `under_arm_so101_v1`. Test B, the same pose with the frozen can, reported the same two pairs. Test C measured the three closest v6 rows at their saved roots. `grasp_1177_0` and `grasp_488_15` put the follower on the surface. `grasp_1218_-30` also puts the wrist, the gripper servo, and the moving jaw through the support. Test D was not run: every static pose in that set already intersects the table, so the close sweep was not started.

## Branch

Case 1. The higher screen used scrambled Sobol samples, seed 7, count 256, inner 80 percent of the arm limits, current mount only. 187 samples kept the watched jaw, servo, and wrist points at least 1 mm above the support. The five highest clearances are about 84 mm, and both pads stay 141 mm to 384 mm from the can with opposing normals false. Status of the search: `no_candidate_found_in_tested_search`.

## What did not run

Gravity settling, Stage 2, the close, the 10 mm hold, and the release did not run. Grasp-ready images were not written. Annotated copies of the four v6 views and `table_clearance_visualization.png` are in `dataset/task_scene/reports/so_arm101_grasp_alignment_v7/`.

The grasp tests passed 34 cases. The full suite passed 463 and failed the same two Stokes EXR tests.
