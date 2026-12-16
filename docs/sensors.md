# Sensors: fast and physical methods

Each sensor has two versions, and both measure the same Isaac snapshot from the same wrist view:

- **Physical** aims to be physically grounded. It uses 32 spp Mitsuba renders and the VisionSIM sensor emulators.
- **Fast** is a cheaper approximation of the same measurement. It uses the same 32 spp renders and simple sensor models, so the two versions differ in the sensor model and not in render noise. Until 2026-12-13 the fast renders had 1 spp.

The code is in `sensors/measurements.py` (which sensor reads which render), `sensors/methods.py`, `sensors/emulated.py` and `sensors/polarization.py`.

## Where the code comes from

Isaac renders no sensor. It supplies poses: PhysX joint angles go through our forward kinematics at 500 Hz, 25 ticks per control step. Every image is a Mitsuba render of the exported scene bundle. VisionSIM supplies three sensor emulators, which read our renders and poses.

| Sensor | Physical | Fast |
|---|---|---|
| RGB | Mitsuba path tracer, then our camera model | Mitsuba path tracer |
| Stereo | two Mitsuba renders, then our camera model | two Mitsuba renders |
| Polarization | Mitsuba Stokes integrator | our Fresnel formula on Mitsuba colour and normals |
| iToF | Mitsuba depth, albedo and normals, then VisionSIM `simulate_measurements`, then our pixel noise | our phase formula on Mitsuba depth |
| Events | Mitsuba frame, then VisionSIM v2e | our threshold formula on a Mitsuba frame |
| IMU | Isaac poses, then VisionSIM `emulate_imu` | finite differences of Isaac poses |

The emulators do not depend on the renderer, and VisionSIM cannot load USD, so both stacks keep one renderer. Rendering some sensors elsewhere would mix sensor differences with lighting and material differences.

`scripts/checks/blender_depth_check.py` compares five wrist views with Blender's Cycles, the renderer that VisionSIM drives, on the original kitchen1 file (2026-12-13, Blender 5.0.1, arm and T hidden). Before the depth fix below, Mitsuba's distance was 10.1 mm short at the image centre and 14.1 mm over the corners in every view. Now the medians agree within 0.001 mm, and at most 1.7 % of the pixels of a view differ by more than 5 mm, at edges and on distant slanted surfaces. Brightness does not match, because Blender's counter is glossy and ours is matte.

## Changes of 2026-12-13 (layout 5)

A second check against the papers and the source found these errors. Results with `input_layout` 4 or older contain them, including the finished `grid-one-seed` grid. Only conditions that read RGB and the IMU alone are unaffected.

| Error | Fix | Measured in kitchen1 |
|---|---|---|
| Mitsuba starts each ray 10 mm in front of the lens, and the depth output counts from there. Both iToF versions read 10–15 mm short | `lens_distance` adds the missing part | median distance in the first view 0.207 → 0.218 m |
| Physical iToF ignored the surface angle | VisionSIM gets albedo × cos θ | the median cos θ was 0.55 in one view, so its return was about 1.8 times too bright |
| The render noise of two frames fired events whenever the view moved | OptiX denoises the event frames | error per pixel against 4096 spp, at three steps: 0.17 → 0.03, 0.11 → 0.01, 0.21 → 0.02 events |
| Fast events compared only the last two frames, so slow changes never fired | each pixel keeps the level of its last event | ten +10 % steps: 0 → 4 events |
| v2e's shot noise was 5 Hz, its low-light setting | 1 Hz, the v2e paper's default | static image: 0.20 → 0.04 events per pixel and step |
| Event brightness was the mean of R, G and B | Rec. 709 luminance, as v2e specifies | — |

Over 60 steps of the scripted push (fake physics, 256 px film, 32 spp), events per pixel and step went from 0.204 to 0.085 (fast) and from 0.437 to 0.116 (physical). An event render takes 85 ms instead of 75–81 ms (medians, on a GPU shared with another job).

## Renders per snapshot

Each render runs once per snapshot. `grab_jobs` lists them.

| Job | Camera | spp | Read by |
|---|---|---|---|
| `polarization` | Stokes scene, centre view, OptiX-denoised, EXR written | 32 | physical polarization |
| `rgb` | path scene (path + depth + albedo + shading-normal AOVs), centre view | 32 | physical RGB, physical iToF (depth, albedo, normals) |
| `stereo_left`, `stereo_right` | path scene, view shifted 35 mm forward (hand −X) and ±9 mm along hand Y, the image's horizontal axis | 32 | physical stereo |
| `events` | path scene, centre view, fixed seed, luminance from an OptiX-denoised copy | 32 | physical events |
| `fast_rgb` | path scene + shading-normal AOV, centre view | 32 | fast RGB, fast polarization (normals), fast iToF (depth) |
| `fast_stereo_left`, `fast_stereo_right` | as physical stereo | 32 | fast stereo |
| `fast_events` | as physical events | 32 | fast events |

The event renders keep a fixed seed. Fresh Monte Carlo noise in every frame looks like brightness change and fires events: at 1 spp, 59% of the pixels of a static frame fired. The fixed seed only protects a static view, so these renders are also denoised, guided by albedo and normals. Denoised frames fire slightly too few events: 0.142, 0.001 and 0.009 per pixel at the three steps above, against 0.157, 0.009 and 0.020 at 4096 spp.

## Methods

| Sensor | Version | Method (`definition`) | What it computes | Reference | Status |
|---|---|---|---|---|---|
| RGB | physical | `mitsuba_path_rgb_noisy` | 32 spp path-traced radiance, linear, no denoise, read through the camera model below | Poisson–Gaussian sensor model (EMVA 1288) | Changed 2026-12-11. Before, RGB was the RGB channels of the denoised Stokes render, so it was charged that whole render. Camera noise added 2026-12-11; the old name `mitsuba_path_rgb` is the clean render |
| RGB | fast | `path_rgb` | The same 32 spp path-traced radiance, without the camera model | — | Correct as a noise-free camera |
| Polarization | physical | `mitsuba_stokes` | Spectral polarized path tracing; S0–S3 share raw path samples. OptiX denoises only the beauty RGB channels | Mitsuba 3 polarized rendering | Changed 2026-12-16. Earlier renders denoised S0 alone among Stokes channels. Recollect before comparing policies across this change |
| Polarization | fast | `fresnel_diffuse_from_normals` | S0 = mean RGB. DoLP from the diffuse Fresnel model at the view angle (index 1.5). AoLP = the normal projected onto the image. S3 = 0 | Atkinson & Hancock 2006 | Fixed 2026-12-11. Before, S1 and S2 were horizontal and vertical luma gradients, an edge image with no polarization physics |
| Stereo | physical | `mitsuba_stereo_pair_noisy` | Two 32 spp renders with an 18 mm baseline and separate seeds, each eye read through the camera model below | Poisson–Gaussian sensor model (EMVA 1288) | Correct (raw stereo images, no matching). Camera noise added 2026-12-11; the old name `mitsuba_stereo_pair` is the clean pair |
| Stereo | fast | `path_stereo_pair` | The same pair without the camera model | — | Correct |
| iToF | physical | `visionsim_simulate_measurements_noisy` | Distance from the lens and albedo × cos θ from the `rgb` render go into VisionSIM: a 20 MHz continuous-wave sinusoid, 4 taps at 0°/90°/180°/270°, 1/d² falloff, ambient 0.05. The phase is decoded by least squares (`decode_sinusoid`) | Gupta et al. 2018; standard 4-phase CW-ToF | Fixed 2026-12-11. The old codes (constant modulation, one-hot references) gave 4 identical taps, so the decoded phase was 0 at every pixel. The 0.035 mm agreement reported then compared the decoded depth with the rendered depth it was made from, so it could not show that the rendered depth was 10–15 mm short. Fixed 2026-12-13 with the surface angle |
| iToF | fast | `idealized_depth` | Distance from the lens; phase = 2fd/c mod 1 | — | Correct as an ideal (noise-free, no multipath) sensor since the depth fix of 2026-12-13 |
| Events | physical | `visionsim_generate_events` | VisionSIM v2e on the denoised linear luminance ×255, one frame per snapshot, 1 Hz shot noise, emulator state kept per episode | Hu, Liu & Delbruck 2021 (v2e) | Fixed 2026-12-11. v2e expects 0–255 input; we passed radiance 0–1, which falls in v2e's linear segment. A +50% brightness step then fired 0.24 events per pixel, the same as the shot noise. With ×255 it fires 2.0. Event binning is now vectorized |
| Events | fast | `ideal_log_contrast` | Per pixel, floor(\|lin_log(255·I) − reference\| / 0.2) ON or OFF events. The reference is the pixel's level at its last event. No noise, filter or mismatch | Mueggler et al. 2017; Rebecq et al. 2018 (ESIM) | Fixed 2026-12-11. Before, it was one 0.05 threshold on the linear brightness difference, a different contrast law and threshold from the physical sensor |
| IMU | physical | `visionsim_emulate_imu` | Specific force (gravity included) and angular velocity in the hand frame from the pose history, plus white noise and random-walk bias (Leutenegger et al. noise parameters) | Crassidis 2006; Forster et al. 2015 | Correct |
| IMU | fast | `ideal_kinematics_quantized` | Noise-free specific force `R^T (a − g)` and angular velocity from the last three poses, rounded to 0.05 | Groves; same frame as VisionSIM | Fixed 2026-12-11. Before, it was world-frame acceleration with no gravity and zero angular velocity, so it disagreed with the physical IMU by about 9.8 m/s² |

## Camera model (physical RGB and stereo)

`sensors/camera_noise.py` reads each physical RGB and stereo film as a small global-shutter wrist camera would. The parameters are assumed typical values, not measured on a specific sensor.

| Stage | Value |
|---|---|
| Full well | 10,000 e⁻ |
| Read noise | 2 e⁻ RMS, Gaussian |
| Shot noise | Poisson in electrons |
| ADC | 10 bit across the full well, clipped at saturation |
| Exposure | Fixed per episode from its first RGB frame: the 99th-percentile luminance (Rec. 709 weights) maps to 80 % of full well. Both stereo eyes share it |
| Seed | `SeedSequence([episode seed, physics step, eye])` with eye 0 = RGB, 1 = left, 2 = right |

The event emulator and the IMU are seeded per episode too, from `SeedSequence([episode seed, 3])` and `SeedSequence([episode seed, 2])`. v2e applies its seed through NumPy's global `np.random.seed`, so its noise replays only while nothing else draws from the global generator between its calls.

The output is converted back to radiance units, so downstream tensors keep their scale. Polarization and events read their own clean renders. iToF has its own pixel model below. Fast RGB and stereo have no camera noise: they stay the ideal sensor.

### Perceptual challenges

`sensors.challenge` changes the scene for a whole run, and `eval.challenge` only for an eval (`scenes/challenges.py`). The physics does not change, so a seed gives the same start pose.

| Challenge | Change | What the sensors keep (seen in renders of one view) |
|---|---|---|
| `camouflage` | The T is matte, in the counter's colour | RGB keeps only shading and shadows; iToF and events still show the T |
| `dim` | Every light × 0.005, and the camera exposure is limited to 2000 e⁻ per radiance unit (assumed) | Physical RGB and stereo get about 3 e⁻ per film pixel and are very noisy. Events show only noise. iToF is unchanged, because it brings its own light |

Below the exposure limit, analog gain makes up the difference: shot and read noise stay, and the signal is not rounded away. Polarization has no sensor noise, so its result in `dim` is too good.

## iToF pixel model (physical)

`CameraNoise.itof` applies Poisson shot noise, Gaussian read noise, full-well clipping and quantization to the four taps, before they are averaged to policy pixels. Added 2026-12-12. The values are assumed, not measured on a part.

| Parameter | Value |
|---|---|
| Full well | 100,000 e⁻ per tap |
| Read noise | 20 e⁻ RMS |
| ADC | 12 bit |
| Exposure | Set anew for every frame, and shared by the four taps. The median pixel's brightest tap fills 25 % of the full well. The return falls with 1/d² and changes about 20 times during the approach, so one fixed exposure would be too dark at the start or saturate at contact |
| Saturated pixels | The fingers and the hand saturate. Where all four taps clip, I/A, Q/A and the amplitude are 0 |

## Policy inputs

`sensors/policy_inputs.py` turns each version's measurements into one layout per modality. Fast and physical go through the same function, so the encoder sees the same channels and value range, and the only difference between the two is the measurement. Every map is resized to 128 × 128 first (box average on an integer-multiple film).

| Modality | Channels | Physical source | Fast source |
|---|---|---|---|
| RGB | linear R, G, B | camera-model film | clean film |
| Polarization | DoLP, S1/S0, S2/S0 | Mitsuba Stokes, averaged per policy pixel before the ratios | Fresnel diffuse Stokes |
| Stereo | left R, G, B and right R, G, B | camera-model films | clean films |
| iToF | I/A, Q/A, log amplitude in [0, 1] | first-harmonic fit of the 4 taps | ideal phase, constant 1 |
| Events | log(1 + positive count), log(1 + negative count) | v2e packet binned on the event grid | thresholded change since each pixel's last event |
| IMU | 6-vector | VisionSIM emulation | finite differences, quantized |

S3 is dropped because fast S3 is always 0, so it would only tell the network which version it reads. Events have no time channel for the same reason: fast events are counts without timestamps (and physical timestamps are coarse, see open issue 4). Pixels with S0 ≤ 1e-4 have zero polarization channels. The policies standardize every channel with statistics of their own training set.

`LAYOUT_VERSION` in that file numbers these layouts. Collect writes it into the demos and training into the checkpoint. Training refuses demos, and eval refuses checkpoints, with another number, unless the condition reads only RGB and the IMU, which have not changed.

**iToF amplitude.** The channel is `0.5 + log10(A / A₀) / 8`, clipped to [0, 1]. A₀ = 0.25 is the tap amplitude of an albedo-1 surface at 1 m. Until 2026-12-12 it was A divided by the frame's maximum. The hand is the nearest surface, at the top edge of the view, and its 1/d² return left 99 % of the rest of the frame below 0.00075. Its distance was given here as 0.33 mm. That was the depth from the near clip plane; from the lens it is about 12 mm, and the brightest return is about 400 times the median one, not a million times.

**Stereo rig.** The two eyes are 18 mm apart (the baseline of a RealSense D405, a common wrist camera) along the image's horizontal axis, 35 mm in front of the RGB lens. Until 2026-12-12 they were 65 mm apart along the image's vertical axis, and the gripper blocked most of the right eye's view. At the RGB lens position a finger blocks one side of each eye, with either baseline. The forward mount is an assumption, chosen so that nothing blocks the T. It also means that the stereo condition adds a second viewpoint, not only disparity.

## Lighting

The scene bundles carry no lights, only a constant white environment of radiance 1. The old fixed ceiling panel at (14.4, 5.95, 2.2) m lit none of the three setups. Since 2026-12-12 each room has `data/scenes/<room>/lighting.json`, which `sensor-sim scenes light` writes and `sensors/mitsuba/backend.py` applies. Fast and physical renders use the same lights.

- **Placement.** One downward 1 × 1 m area light over the middle of the base, T and goal. It sits 5 cm below the lowest surface above the setup, and at most 1.6 m above the counter.
- **Calibration.** The command renders a fixed view near the wrist camera's, once with only the environment and once with only the panel. Rendering is linear in each light's radiance, so it then solves for both radiances:
  - mean luminance 0.30;
  - the environment gives 30 % of it;
  - the 99th percentile stays at or below 0.9.
- **Why the absolute level matters.** Fast RGB and the event emulators read linear radiance, where 1.0 maps to 255. The physical camera re-exposes each episode anyway.

| Room | Environment radiance | Panel radiance | Panel height | Wrist-view mean luminance, before → after | Pixels above 1, before → after |
|---|---|---|---|---|---|
| kitchen1 | 0.75 | 3.85 | 1.61 m (ceiling 1.68 m) | 0.12 → 0.30 | 0 → 0 |
| diningroom | 0.21 | 3.73 | 2.38 m | 0.43 → 0.30 | 0 → 0 |
| ultramodern | 8.81 | 3.66 | 1.89 m | 0.01 → 0.30 | 0 → 0 |

All three rooms were exported again with true normals and recalibrated by 2026-12-13 (`docs/scene-setup.md`).

## Open issues (not changed)

These limit how far the physical results can be trusted. Each one changes what the policy sees, so each needs its own decision.

1. **Physical polarization covers only the T in kitchen1 (the T was fixed on 2026-12-12).** The room is matte, and Mitsuba's `diffuse` BSDF depolarizes, so the counter and the arm read exactly 0.
   - **The T is half diffuse orange, half smooth copper.** The copper mirrors the ceiling and the cabinets, and that reflection carries the polarization.
   - **Cause of the missing T.** Until 2026-12-12 only the T's front face polarized. The room bundle's vertex normals were wrong: on the cabinet fronts (`mesh_28` in that bundle) they were more than 60° off the face for 87 % of the area. The ceiling rendered black and the cabinets nearly black, so the T's top mirrored darkness. Commit b6fea36 flat-shaded the room (`room_face_normals`) and recalibrated the lights. kitchen1 was then exported again with true normals, and `room_face_normals` is off. The two versions give the same RGB within a tenth of the render noise (21 poses), so their results can be mixed.
   - **Measured after b6fea36.** 78 frames of six held-out demos, 32 spp on a 256 film, read at 128 × 128: 95 % of the T's pixels have DoLP > 0.005 (worst frame 90 %). Over the whole image, 4.1 % of pixels have DoLP > 0.02, against 0.8 % before. No frame is blank and no pixel is non-finite. The T's top is weak, about 0.02, because the camera sees it nearly head-on.
   - **Runs before b6fea36 are not comparable.** The fix also changes RGB, stereo and events, because the room reflects more light. Demos, checkpoints and evals made with the old scene must not be mixed with new ones. Nothing in the code refuses such a mix.
   - **Non-finite pixels.** The wrong normals also caused the non-finite Stokes pixels that polarizing plastic on the T gave: 60 % of pixels with them, 0 % with flat shading.
   - **Glossy surfaces tried, then reverted on request.** A glossy counter, cabinet fronts and floor (`pplastic`) gave DoLP > 0.05 on 10–27 % of pixels. They cost 1 s more per physical stack at 32 spp on a 512 film. `data/scenes/kitchen1/materials.json` keeps those settings under `_glossy_option`.
   - **The fast stack still differs, by decision (2026-12-13).** This gap compares materials, not sensor fidelity: in one view the physical DoLP is 0 at the 90th percentile and the fast median is 0.056. On polarizing plastic the two agree (0.094 and 0.096 at 60°), so the fast formula and its signs are right. The fast stack computes polarization from Fresnel and surface normals on every surface, as if all of them were plastic. On the T's front face the fast angle is about 90° from the physical one, which fits diffuse light against a mirror reflection.
   - **Other rooms.** The room exporter wrote these normals in all three rooms. It is fixed, and all three rooms were exported again (`docs/scene-setup.md`).
2. **Physical polarization reports S3.** Division-of-focal-plane polarization cameras such as the Sony IMX250MZR have only linear analyzers (0°, 45°, 90°, 135°) and cannot measure S3. Fix: emulate the four analyzer images (`I_θ = ½(S0 + S1 cos 2θ + S2 sin 2θ)`), their mosaic and their noise, then recover S0–S2 and set S3 to 0.
3. **The camera model has no sRGB tone curve, demosaicing or lens effects.** Physical RGB and stereo now carry shot noise, read noise, saturation and 10-bit quantization (see Camera model). The policy still reads linear radiance, and the Monte Carlo noise of the 32 spp render sits under the sensor noise. The polarization camera has no sensor noise yet.
4. **v2e gets one frame per snapshot.** v2e expects frames about 1 ms apart, or interpolated frames; its 30 Hz photoreceptor filter warns when the gap is 50–200 ms. Event timestamps within a snapshot are therefore coarse. A 1 cm move shifts the image by about 8 pixels of a 256 px film, while ESIM samples at under 1 pixel, so events appear at the old and new place of an edge and not between them. Fix: render sub-frames. This costs more time per snapshot.
5. **iToF has no multipath.** VisionSIM's `simulate_measurements` is the direct-light model, and albedo is the visible-light albedo rather than near-infrared reflectance. Multipath needs a transient render. Shot and read noise were added on 2026-12-12.
6. **Resolved 2026-12-11: the iToF policy tensor differed between versions.** Physical sent the 4 normalized taps and fast sent depth. Both now send I/A, Q/A and an amplitude; see Policy inputs.
7. **The policies were trained on the old definitions.** The ACT, Diffusion and SmolVLA checkpoints in the profile run saw the old RGB, events, IMU and polarization inputs. Timing is unaffected; task success needs retraining.
8. **iToF noise depends on assumed values.** On four recorded kitchen1 views, depth per policy pixel is off by 6–8 mm in the median (measured, unsaturated pixels); the noise-free sensor was off by 0.1 mm. The fingers saturate on 25–37 % of the pixels. It scales with 1/frequency and about 1/√(full well).
9. **In stream mode, Diffusion's two observation steps are 8 control steps apart.** Training uses consecutive steps, and stream mode adds an observation only when the policy replans. The grid uses sync mode, which adds every step. Fix this before comparing Diffusion in stream mode.
10. **Fixed 2026-12-13: physical events stopped in quiet scenes.** After 100 frames without signal in one episode, v2e returned early: no shot noise, and its clock stood still until the next signal, when every pixel fired at once. In the one-seed push-T grid this affects only `dim`: 341 of 6250 demo steps (325 empty, 16 bursts), all after step 100. The normal, held-out and `camouflage` demos have no such step.
11. **Events in `dim` depend on an assumed exposure.** Radiance 1.0 maps to 255 on v2e's scale, and v2e is linear below 20. At 0.005 of the light every surface falls in the linear part, so contrast no longer reaches the threshold: fast events are empty in 88 % of the demo steps. Real event cameras respond logarithmically over a much wider range, so `dim` does not show that event cameras fail in low light.
12. **v2e flattens dark pixels.** Its curve is linear below 20/255, to hide the 8-bit noise of real video. Our renders do not have that noise, and 22 % of one kitchen1 view lies below 20/255, so its contrast is understated.
13. **The IMU noise is VisionSIM's default.** It is 3–4 times the values in Table I of the paper VisionSIM links (Leutenegger et al. 2013): gyro 1.2e-3 against 4.0e-4, accelerometer 8e-3 against 2.0e-3.
14. **`disparity_mae` in the report is not a disparity.** It is the difference of the left-right brightness differences of the two versions.
