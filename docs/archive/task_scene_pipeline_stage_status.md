# Task-scene pipeline stage status

This file is the consolidated status after the current cycle. It does not replace the historical reports linked below. The cycle narrative is `docs/task_scene_pipeline_cycle_report.md`.

| Stage | Status |
|---|---|
| Stage 0 — freeze bridge | passed |
| Stage 1 — remove visual collision schemas | passed |
| Existing object-only bridge | passed for the existing offline run only |
| Stage 2 — SO-ARM101 pad contacts | blocked |
| Stage 3 — robot visual binding | passed |
| Stage 4 — TCP Jacobian and 5D reach | failed |
| Stage 5 — physical grasp | blocked by Stages 2 and 4 |
| Stage 6 — articulated state | pose record passed; contact callback not qualified; not a grasp episode |
| Stage 7 — Mitsuba replay | passed on transforms; table camera does not show the arm |
| Stage 8 — final report | written |

Stage 5 stays blocked until the Stage 2 pad audit and the four collider-identified contact tests pass, and Stage 4 names at least one collision-free pre-grasp for the existing can.

## Evidence that stays in force

- The CPU cube-drop positive control passed for raw PhysX events and Isaac Lab force readings. See `dataset/task_scene/reports/physx_contact_positive_control.json`.
- The tested CUDA raw callback returned no events while the cube settled and the Isaac Lab force was about 23.5 N. That empty callback is not evidence of no contact. See `dataset/task_scene/reports/physx_contact_positive_control_run1.json`.
- The Isaac Sim ContactSensor wrapper failed to create its sensor prim. It is not a qualified sensor path.
- Robot/can diagnosis found contacts with the lower-arm servo and the wrist mesh before the intended finger-pad colliders. See `dataset/task_scene/reports/so_arm101_zero_contact_diagnosis.json`.
- The 0.108 m convex-hull depth is filled concavity. The new pad audit found inward source faces 0.099 m and 0.077 m inside the jaw hulls, so those faces are not the collider surface. See `dataset/task_scene/reports/so_arm101_pad_surface_audit_v1.json`.
- The 110.2 mm aperture and the 55.5 mm projected can width remain provisional.
- The four pad-contact tests were not run.
- No physical grasp or lift has been demonstrated. Reachability from the default base at the origin did not solve a can pre-grasp.

## Source reports

- Stage 0 and the scene manifest: `dataset/task_scene/scenes/pick_can/scene_manifest.json`
- Stage 1: `dataset/task_scene/reports/robot_collision_cleanup.json`
- Object-only bridge: `docs/task_scene_offline_bridge_report.md` and `dataset/task_scene/reports/offline_bridge_trajectory.json`
- Collision approximation audit: `dataset/task_scene/reports/so_arm101_collision_approximation_audit.json`
- Historical Stage 2 preflight: `dataset/task_scene/reports/so_arm101_preflight.json`
- Narrative of the earlier grasp cycle: `docs/so_arm101_grasp_implementation_report.md`
- This cycle: `docs/task_scene_pipeline_cycle_report.md`
