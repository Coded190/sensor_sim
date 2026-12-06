# SO-ARM101 grasp alignment v8

The can is the historical size in world coordinates. The failed lift is a posture and alignment problem, not a unit conversion. No tested pose put both pads on opposite sides of the can, so the grasp, the lift, and the release were not run.

## What was measured

World extents of the collision mesh and the render mesh are both **113.4 × 47.5 × 29.2 mm**. The frozen pose is an identity rotation, so those are the world dimensions. The manifest SHA-256 `463d082c…` is not the visual file hash. Point-to-triangle deviation from render samples to the collision surface has a maximum of **6.69 mm** and an RMS of **0.84 mm**. Collision samples to the render surface have a maximum of **1.58 mm**. The bounding boxes match, so this is a surface mismatch, not a doubled scale or a millimeter conversion. The manifest does not state a separate real-world can size. The can was not resized.

The open jaw aperture, measured from the moving-pad centroid displacement, is **61.4 mm**. Insertion allowance is the 2 mm pair onset plus 1 mm on each side, **6 mm** total. The 113.4 mm axis does not fit. The 47.5 mm and 29.2 mm axes do. A fit is not a pinch. At the saved open pose the jaw centroids sit about 85 mm from the can center.

## States and the mount

State A is the open `grasp_1177_0` pose. State B was recomputed with the same `solve_ik` call. The residual is **0.25 mm** and **0.015 degrees**, so State B is `exact_replay`. The historical can-origin change of **−1.76 mm** is root displacement. It is not the can-bottom lift.

The rebuilt mounting face has a world normal opposing the support. Its root height matches the saved roots at **0.847992 m**. Tests A and B, the v7 joints on the original root and on the rebuilt root, both report the follower and `under_arm_so101_v1` on every step. Moving the root did not remove those contacts. At the best table-clear posture the source meshes of those two parts are **188 mm** and **291 mm** above the support. Tests C and D record one runtime table event rather than a contact on every step.

Twelve inverse-kinematics seeds on the rebuilt root did not reach the can. Three top-approach seeds on the original `grasp_1177_0` root did, within 1 mm and 1 degree, with the target 40 mm above the can centroid. The fixed pad was then **20.2 mm** from the can and the moving pad **77 mm**, and the moving normal did not oppose the can. Status: `no_candidate_found_in_tested_search`.

## What did not run

Gravity settling beyond the 60-step contact holds, Stage 2, the close, the 10 mm can-bottom hold, and the release did not run. Grasp-ready images were not written. The open and lift-hold orthographic views, with a 10 mm scale bar taken from the camera width, are under `dataset/task_scene/reports/so_arm101_grasp_alignment_v8/state_a/` and `state_b/`. The can is tinted red in those renders only.

The grasp tests passed 35 cases. The full suite passed 464 and failed the same two Stokes EXR tests.
