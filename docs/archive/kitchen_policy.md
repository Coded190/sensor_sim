# Kitchen policy loop

Entry point: `scripts/policy/time_wrist_polarization.py`.

Call chain:

1. `time_wrist_polarization.py` creates one `run_id`.
2. `time_loop.run_frames` steps frames 1 through 8.
3. `pose_snapshot.build_snapshot` writes the joint positions, link matrices, T pose, room camera, and wrist camera.
4. `mitsuba_step.apply_snapshot` writes the arm, the T, and the wrist sensor. The first frame loads the scene once. Later frames update instance `to_world` through `scene.traverse()` and do not call `load_dict`. `scene_reloaded=false`.
5. `mitsuba_step.render_wrist` renders that loaded scene and denoises it. The T is aluminum (`conductor`, material `Al`), lifted 3 cm off the floor and tilted 60 degrees so the wrist ray is off the surface normal. A face-on plate reflects unpolarized light, and a glass plate at this angle focuses the kitchen lights into Stokes fireflies. OptiX denoises RGB and S0 only. S1, S2, and S3 are the raw integrator values. A link cube that crosses the first 15 cm of the wrist ray is moved out of the frame; the gripper-frame proxy otherwise sits 2 cm in front of the lens.
6. `polarization_image.polarization_panels` builds wrist RGB, DoLP, AoLP, S1, S2, and S3 from that image.
7. `observation_sync.release` returns the Isaac room RGB and those wrist products together, or returns no observation.
8. `polarization_video` writes the seven-panel PNG and, after frame 8, the mp4.

## Rates

These are SmolVLA's published SO-101 settings. This script does not call the model.

- Physics rate: 120 Hz (`dt = 1/120` s).
- Control rate: 30 joint commands per second.
- Synchronous model call rate: `30 / 50 = 0.6` network calls per second. One observation is due every `50 / 30 = 1.67` s.

`observation_seconds` is the wall clock from the end of the physics step to the joint return. The median uses frames 2 through 8. Frame 1 is startup. The mp4 plays at 2 frames per second. That playback rate is not the capture rate.

## Panels

DoLP is `sqrt(S1^2 + S2^2) / S0` when `S0 > 1e-4`, else 0. AoLP is `0.5 * atan2(S2, S1)`, stored as 0 when DoLP is under 0.05 or S0 is under `1e-4`. S0, S1, S2, and S3 in those formulas are the arithmetic mean of the R, G, and B copies. Wrist RGB is the three S0 copies times `2**3`, then the sRGB transfer. S1, S2, and S3 share one display scale, the 99th percentile of their absolute values, floored at `1e-4`. Zero is mid-gray. S3's sign is `STOKES_FRAME` in `convention.py`.

## Logs

Stdout lines look like `event=mitsuba_wrist run_id=... frame_index=3 step=mitsuba_wrist status=succeeded`. The same fields are in `reports/policy/runs/<run_id>/steps.jsonl`. A `started` line with no later end line for that step and frame means the process died inside the step. `reason` is one of the codes in `step_log.REASONS`.

## Room RGB

`--isaac` opens the preserved kitchen USD, steps physics on CPU, and grabs `camera_0_0` at 1 path-tracing sample. Without that flag the room slot is a stand-in array, logged as `event=room_rgb_source source=stand_in`, and the wrist products still come from Mitsuba. The two captures are still released together.

## What this run does not do

It does not load SmolVLA, write a training set, or render the room camera in Mitsuba. The mp4 is encoded with ffmpeg.
