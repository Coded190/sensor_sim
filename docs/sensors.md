# Sensors: approximate and physical methods

Each sensor has two versions, and both measure the same Isaac snapshot from the same wrist view:

- **Physical** aims to be physically grounded. It uses 32 spp Mitsuba renders, the VisionSIM sensor emulators and detector models whose parameters come from named parts where a data sheet gives them (`sensors/hardware.py`).
- **Approximate** gives the same quantities from an analytic function of renderer ground truth, without detector effects. It uses the same 32 spp renders, so the two versions differ in the sensor model and not in render noise. Until 2026-12-13 its renders had 1 spp.

**Renamed 2026-12-18.** The approximate stack was called `fast` until then. It is not faster to render, because both stacks render at the same spp. Configs, command lines and run files that say `fast` still load (`sensor_sim/stacks.py`). The sensor method audit that led to the changes below is `docs/experiments/2026-12-17-visionsim-rl/sensor-method-audit.md`; `METHOD_TIERS` in `sensors/methods.py` records each definition's render, sensor-model and temporal tier.

The code is in `sensors/measurements.py` (which sensor reads which render), `sensors/methods.py`, `sensors/emulated.py` and `sensors/polarization.py`.

## Where the code comes from

Isaac renders no sensor. It supplies poses: PhysX joint angles go through our forward kinematics at 500 Hz, 25 ticks per control step. Every image is a Mitsuba render of the exported scene bundle. VisionSIM supplies three sensor emulators, which read our renders and poses.

| Sensor | Physical | Approximate |
|---|---|---|
| RGB | Mitsuba path tracer, then our camera model | Mitsuba path tracer |
| Stereo | two Mitsuba renders, then our camera model; OpenCV SGM disparity for the report only | two Mitsuba renders; the same SGM check |
| Polarization | Mitsuba Stokes integrator, room in polarizing plastic, then the IMX250MZR analyzer mosaic and noise, demosaiced to S0–S2 | our Fresnel formula on Mitsuba colour and normals |
| iToF | Mitsuba first-hit samples, 4 × 4 per pixel, then VisionSIM `simulate_measurements` per sample, taps averaged per pixel, then our pixel noise and saturation invalidation | our phase and 1/d² amplitude formula on Mitsuba depth, albedo and normals |
| Events | Mitsuba frame, then VisionSIM v2e with every parameter set explicitly | our threshold formula on a Mitsuba frame |
| IMU | Isaac poses, then VisionSIM `emulate_imu` with BMI088 noise densities, then the BMI088 ADC | finite differences of Isaac poses, no noise or rounding |

The emulators do not depend on the renderer, and VisionSIM cannot load USD, so both stacks keep one renderer. Rendering some sensors elsewhere would mix sensor differences with lighting and material differences.

`scripts/checks/blender_depth_check.py` compares five wrist views with Blender's Cycles, the renderer that VisionSIM drives, on the original kitchen1 file (2026-12-13, Blender 5.0.1, arm and T hidden). Before the depth fix below, Mitsuba's distance was 10.1 mm short at the image centre and 14.1 mm over the corners in every view. Now the medians agree within 0.001 mm, and at most 1.7 % of the pixels of a view differ by more than 5 mm, at edges and on distant slanted surfaces. Brightness does not match, because Blender's counter is glossy and ours is matte.

## Changes of 2026-12-18 (layout 8, sensor method audit Phase C)

Phase C adds the physics that was missing. Every experiment config in `configs/experiments/` pins the old behaviour: `event_subframes: 1`, `event_response: linlog`, `itof_model: samples`, `itof_frequencies_mhz: [20]`, `camera_pixels: film`, `rgb_exposure_ms: 0.0`, `imu_model: visionsim` and `arm_material: diffuse`. A new config gets the new defaults. The measurements are in the sensor fixes report (`/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md`).

| Change | Before | After | Checked |
|---|---|---|---|
| C2: event sub-frames and log response | one frame per snapshot; v2e's video curve on 255 I | adaptive ESIM sub-frames at interpolated poses: halve the interval until no lit pixel (radiance ≥ 0.01) moves its log level by more than 0.1, at most 16 renders (`sensors.event_subframes: 0`, `event_subframes_max`). Both stacks read ln(255 max(I, F)), F = 3e-3 × the scene's light scale (1e-4 until the issue 16 fix); v2e runs in HDR mode with its intensity fix (`third_party/visionsim-v2e-hdr-intensity.patch`) | 20 recorded Push-T steps against 1,024 frames, lit pixels: median count error 0.35 at one frame, 0.20 adaptive (14.2 renders on average), 0 renders on still steps. Dark pixels fire more as frames are added (issue 16) |
| C1: phasor iToF | VisionSIM taps per first-hit sample at 20 MHz, direct light | `mitsuba_phasor_itof_dual_noisy`: a Dr.Jit path tracer to an emitter on the camera's front face (10 mm ahead of the lens, 10 mm to the side, assumed), depth 3, 16 spp, phasor sums at 100 and 120 MHz, VisionSIM's tap model, unwrapped over 7.49 m; disagreeing, shadowed or saturated pixels invalid (`sensors/itof_phasor.py`). Frozen with `dr.freeze`: 10 ms per snapshot | plane within 1.5 % of VisionSIM; corner one-bounce phasor within 1 % of quadrature; unwrapping exact; offset shadow (`tests/test_itof_phasor.py`). kitchen1: 41–45 % valid (30 % saturated gripper, 23 % shadowed, 3–4 % unwrap failures) |
| C3: sensor pixel blocks | one sensor pixel per film pixel, 10-bit linear, no mosaic | each film pixel averages the real pixels the resize averages (`sensors.camera_pixels: sensor`): 100 D405 pixels behind an RGGB mosaic with 8-bit sRGB output; 366 IMX250MZR pixels, a quarter per analyzer | kitchen1 DoLP: render 0.051–0.054; old film-scale mosaic 0.22–0.26 without noise; sensor blocks 0.057–0.061 with noise, error 0.007–0.008 (`tests/test_dofp.py`) |
| C3: RGB exposure | instant | 4 renders over 10 ms before the snapshot (assumed exposure), averaged (`sensors.rgb_exposure_ms`, `rgb_exposure_subframes`); at the session spp, because a recorded graph replays one spp | a moving edge blurs by speed × exposure (`tests/test_temporal_exposure.py`) |
| C4: BMI088 output stage | noise and bias only | per-episode scale, cross-axis, alignment, offsets and g-sensitivity from the data sheet (typical value = 1σ, assumed), then first-order filters at 145 Hz (accelerometer) and 47 Hz (gyroscope) at 400 Hz output (`sensors/imu_model.py`, `sensors.imu_model`) | filter gain; error spreads; 10 min stationary Allan deviation (`tests/test_imu_model.py`). Gyroscope 0.17 °/s rms against the data sheet's 0.1 °/s (issue 17) |
| C5: cheap approximate render tier | — | `sensors.approximate_render: cheap`: depth 2, 4 spp, OptiX-denoised colour, own scene; definitions gain `_cheap`. Default stays `matched` | kitchen1, 9 steps, against 1,024 spp: matched 10.0 ms, 18.2 dB; cheap 7.1 ms, 14.6 dB, 33 % too dark |
| Arm links polarize | `diffuse` | `pplastic` like the room (`sensors.arm_material`) | `tests/test_room_plastic.py`; readback counts the arm BSDFs |
| Event log floor at the render's noise floor | ln(255 max(I, 1e-4)) | ln(255 max(I, 3e-3 × light scale)) in both stacks (`methods.event_floor`); `dim` scales it by 0.005 | 20 recorded kitchen1 steps at 256 sub-frames: dark-pixel share of events 86 % → 10 %, growth from 16 to 256 sub-frames 2.66× → 1.19×, lit-pixel events unchanged (issue 16) |

Lights were not recalibrated for `pplastic`: on each room's calibration view the mean luminance changed by −6 % (kitchen1), 0 % (diningroom) and +24 % (ultramodern), with no new clipping. Cost on kitchen1 (128 px, 32 spp, 30 replayed steps): 0.48 s per paired step, of which events 0.21 s, each exposed RGB or stereo camera 0.046 s, polarization 0.040 s, iToF 0.013 s.

## Changes of 2026-12-18 (layout 7, sensor method audit Phase B)

Phase B gives each effect one physical model. Results with `input_layout` 6 or older rendered a matte room at the old path depths, read polarization without a camera, and kept saturated iToF pixels. Every experiment config in `configs/experiments/` pins `room_material: diffuse` and `max_depth: 0`, so it still renders as it did. A new config gets the new defaults.

| Change | Before | After | Checked |
|---|---|---|---|
| B1: room surfaces polarize | Mitsuba `diffuse` depolarizes, so the counter, cabinets and walls read DoLP 0 | every innermost `diffuse` room BSDF becomes `pplastic` (GGX, α 0.4, index 1.5, same diffuse colour) at load (`sensors.room_material`, `diffuse` = old room). The arm is not converted | flat plane, α 0.01, 20/40/60/70°: diffuse DoLP equals Atkinson–Hancock within 0.0004 and specular DoLP equals Fresnel within 0.0004; their AoLP are 90° apart; rolled camera 0/30/60°: physical and approximate AoLP agree (`tests/test_room_plastic.py`) |
| B2: physical polarization through a camera | ideal Stokes S0–S2 | `mitsuba_stokes_dofp_noisy`: the four analyzer images `I_θ = ½(S0 + d(S1 cos 2θ + S2 sin 2θ))`, extinction ratio 300 (d = 0.993), the 2 × 2 mosaic 90/45 over 135/0, Poisson–Gaussian noise at 10,538 e⁻ full well, 2.1 e⁻ read noise and 12 bit (Sony IMX250MZR), bilinear demosaic, then S0 = ½ΣI, S1 = I0 − I90, S2 = I45 − I135 (`sensors/dofp.py`). `sensors.polarization_sensor: ideal` keeps `mitsuba_stokes_s012` | Malus's law; a uniform patch is recovered up to d; an edge gives false polarization; noise 0.74–0.76 of the two-pixel shot noise; unpolarized DoLP floor 0.0072 (`tests/test_dofp.py`) |
| B3: one path depth | RGB unbounded, Stokes 8 | 8 for every render (`render.max_depth`) | kitchen1, 2 views, 1024 spp against unbounded: depth 8 loses ≤ 0.01 % of luminance, depth 4 loses 1.2 %, depth 2 loses 14 %. One 32 spp render has 9.2–9.7 % noise. DoLP changes ≤ 0.0005 at any depth ≥ 2 |
| Saturated iToF pixels invalid | the fingers saturated (taps up to about 80× full well) and decoded wrong depths | a pixel with any tap at full well is invalid: all four taps 0, phase 0, `valid` false. This is the Azure Kinect convention (invalid = 0 for a saturated IR signal). No HDR, because the AF0130's HDR mode is not public | kitchen1, 6 steps: 37.7–37.8 % of pixels invalid against 36.9–37.1 % nearer than 10 cm; scene pixels: median error 13.0–14.4 mm, 7.6–12.5 % off by more than 5 cm |
| iToF read noise from a part | 20 e⁻ (assumed) | 6 e⁻, the onsemi AF0130 bound with on-chip memory. Full well and ADC are still assumed | registry `constant` check |
| Disparity metric | none (`pair_difference_mae` is not a disparity) | OpenCV StereoSGBM on each version's pair against f·B/Z from the left eye's distance: `disparity_epe_physical_px`, `disparity_epe_approximate_px` (`sensors/disparity.py`) | textured plane shifted 6 and 11.5 px: EPE 0.001 and 0.17 px, 99 % matched (`tests/test_disparity.py`) |
| `phase_mae` wraps | absolute difference in cycles | circular difference over pixels valid in both versions (issue 15) | kitchen1: 0.18 cycles before the wrap fix and the iToF invalidation, 0.003–0.006 after |

Cost on kitchen1 (128 px, 32 spp, 6 steps after the first): polarization render 29–46 ms, DoFP encode 1.7 ms, iToF encode 30.7 ms, 0.16–0.17 s per step for both stacks. pplastic is not energy conserving the way `diffuse` is: mean S0 in one view went from 0.61 to 0.55, so the lights were not recalibrated for it.

## Changes of 2026-12-18 (layout 6, sensor method audit Phase A)

Results with `input_layout` 5 or older use the old IMU, iToF and polarization inputs. RGB, stereo and events did not change.

| Change | Before | After | Checked |
|---|---|---|---|
| IMU rounding moved to the physical stack | approximate rounded to 0.05; physical did not round | physical saturates at ±24 g and ±2000 °/s and rounds to 7.18e-3 m/s² and 1.065e-3 rad/s (BMI088); approximate is exact | `test_imu_adc_rounds_to_the_bmi088_lsb_and_saturates` |
| IMU noise from a data sheet | VisionSIM defaults: 8e-3 m/(s² √Hz), 1.2e-3 rad/(s √Hz) | BMI088: 2.26e-3 m/(s² √Hz) (230 µg/√Hz at ±24 g), 2.44e-4 rad/(s √Hz) (0.014 °/s/√Hz). Bias random walk still assumed | stationary 4 s: per-sample σ within 5 % of density/√dt after the ADC |
| `pose_dt` required | a missing value meant 2 ms (physical) and 50 ms (approximate) | every packet carries it; the fake simulator sets 2 ms | a packet without it raises `pose_dt_missing` |
| VisionSIM parameters explicit | v2e and `emulate_imu` used library defaults for most arguments | `event_emulator_settings` and `imu_settings` pass every argument; the event log lists each value | registry `constant` checks |
| Approximate iToF amplitude | constant 1 | `albedo × cos θ / d²` in the tap unit | equals the noise-free physical tap amplitude within 0.2 % (0.05–2.5 m); kitchen1, 4 steps: median ratio 1.000 on interior pixels |
| Physical iToF mixes returns inside a pixel | VisionSIM on the pixel-averaged depth: an edge pixel decoded to the mean depth | own first-hit render, 4 × 4 samples per pixel, taps per sample averaged per pixel (`sensors.itof_subpixels`, 0 = old model) | two-depth pixel equals the analytic phasor sum within 1 mm. kitchen1, 4 steps, tap noise off: the old model decodes every pixel to its mean depth (within 0.09 mm); the new decode differs from the mean depth by more than 1 cm on 2.0–2.6 % of pixels and by more than 5 cm on 1.9–2.0 %, all at depth edges, by up to 1.8 m |
| S3 dropped | physical reported S0–S3; approximate S3 = 0 | both report S0–S2 (`polarization.LINEAR_STOKES`); `stokes_mae` averages S1 and S2 | — |
| `disparity_mae` renamed | named as a disparity | `pair_difference_mae` (old run files are read under the new name) | — |

The iToF render costs 28–35 ms per snapshot on kitchen1 at 128 px after its first frame, about the same as the RGB render (28 ms). The first frame records the graph (2.2 s), as every render does.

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

Each render runs once per snapshot. `grab_jobs` lists them. Every render stops at path depth 8 since 2026-12-18 (before: RGB unbounded, Stokes 8). Phase B added no render: the disparity check reads the left eye's distance from the stereo render it already makes.

| Job | Camera | spp | Read by |
|---|---|---|---|
| `polarization` | Stokes scene (room in `pplastic`), centre view, OptiX-denoised, EXR written | 32 | physical polarization |
| `rgb` | path scene (path + depth + albedo + shading-normal AOVs), centre view | 32 | physical RGB; physical iToF only when `sensors.itof_subpixels` is 0 |
| `itof` | Since C1: the phasor tracer on the path scene, centre view, depth 3 (`itof_model: samples`: first-hit AOVs, film 4× per axis) | 16 | physical iToF |
| exposure frames | Since C3: `rgb`, `stereo_left` and `stereo_right` again at 3 earlier poses within the 10 ms exposure | 32 | physical RGB and stereo |
| event sub-frames | Since C2: `events` at interpolated poses, 0–16 per snapshot | 32 | both event stacks |
| `stereo_left`, `stereo_right` | path scene, view shifted 35 mm forward (hand −X) and ±9 mm along hand Y, the image's horizontal axis | 32 | physical stereo |
| `events` | path scene, centre view, fixed seed, luminance from an OptiX-denoised copy | 32 | physical events |
| `approximate_rgb` | path scene + shading-normal AOV, centre view | 32 | approximate RGB, approximate polarization (normals), approximate iToF (depth, albedo, normals) |
| `approximate_stereo_left`, `approximate_stereo_right` | as physical stereo | 32 | approximate stereo |
| `approximate_events` | as physical events | 32 | approximate events |

The event renders keep a fixed seed. Fresh Monte Carlo noise in every frame looks like brightness change and fires events: at 1 spp, 59% of the pixels of a static frame fired. The fixed seed only protects a static view, so these renders are also denoised, guided by albedo and normals. Denoised frames fire slightly too few events: 0.142, 0.001 and 0.009 per pixel at the three steps above, against 0.157, 0.009 and 0.020 at 4096 spp.

## Methods

| Sensor | Version | Method (`definition`) | What it computes | Reference | Status |
|---|---|---|---|---|---|
| RGB | physical | `mitsuba_path_rgb_d405_exposed_noisy` | Since 2026-12-18 (C3): 4 renders of 32 spp over a 10 ms exposure, averaged; each film pixel read as 100 D405 pixels behind an RGGB mosaic with shot and read noise and 8-bit sRGB output. Before: one 32 spp render through the camera model below (`mitsuba_path_rgb_noisy`, still the name with `camera_pixels: film` and no exposure) | Poisson–Gaussian sensor model (EMVA 1288) | Changed 2026-12-11. Before, RGB was the RGB channels of the denoised Stokes render, so it was charged that whole render. Camera noise added 2026-12-11; the old name `mitsuba_path_rgb` is the clean render |
| RGB | approximate | `path_rgb` | The same 32 spp path-traced radiance, without the camera model | — | Correct as a noise-free camera |
| Polarization | physical | `mitsuba_stokes_dofp_fullres_noisy` | Since C3 each film pixel holds 366 IMX250MZR pixels, a quarter behind each analyzer, so the mosaic falls below a film pixel (`mitsuba_stokes_dofp_noisy` with `camera_pixels: film`). Spectral polarized path tracing with the room and arm in `pplastic`, reduced to monochrome S0–S2, then the IMX250MZR division-of-focal-plane camera: four analyzers at extinction ratio 300, 2 × 2 mosaic, Poisson–Gaussian noise, 12 bit, bilinear demosaic. OptiX denoises only the beauty RGB channels | Mitsuba 3 polarized rendering; Sony IMX250MZR; LUCID EMVA 1288 data | New 2026-12-18 (Phase B). `polarization_sensor: ideal` gives `mitsuba_stokes_s012`, the ideal Stokes camera (S3 dropped in Phase A; was `mitsuba_stokes`) |
| Polarization | approximate | `fresnel_diffuse_from_normals` | S0 = mean RGB. DoLP from the diffuse Fresnel model at the view angle (index 1.5). AoLP = the normal projected onto the image. No S3 | Atkinson & Hancock 2006 | Fixed 2026-12-11. Before, S1 and S2 were horizontal and vertical luma gradients. Since B1 the room is polarizing plastic too, so both stacks model a dielectric; the formula keeps only the diffuse term (open issue 1) |
| Stereo | physical | `mitsuba_stereo_pair_d405_exposed_noisy` | Two 32 spp renders with an 18 mm baseline and separate seeds, each eye exposed and read as physical RGB (C3) | Poisson–Gaussian sensor model (EMVA 1288) | Correct (raw stereo images). Camera noise added 2026-12-11; the old name `mitsuba_stereo_pair` is the clean pair. Since 2026-12-18 the report adds an SGM disparity error |
| Stereo | approximate | `path_stereo_pair` | The same pair without the camera model | — | Correct |
| iToF | physical | `mitsuba_phasor_itof_dual_noisy` | Since C1: phasor path tracing to an emitter on the camera face at 100 and 120 MHz, depth 3, 16 spp, VisionSIM's tap model, tap noise per frequency, unwrapped over 7.49 m; shadowed, saturated or disagreeing pixels invalid | Gupta et al. 2018; Jongenelen et al. 2010; onsemi AF0130 | New 2026-12-18 (Phase C) |
| iToF | physical, `itof_model: samples` | `visionsim_direct_itof_subpixel_noisy` | Since 2026-12-18: 4 × 4 first-hit samples per pixel from the `itof` render; VisionSIM's taps per sample, averaged per pixel, so an edge pixel holds both returns (a flying pixel), then the tap noise below; saturated pixels invalid. Still direct light only, visible albedo | Gupta et al. 2018; Lange & Seitz 2001 | New 2026-12-18 |
| iToF | physical, `itof_subpixels: 0` | `visionsim_simulate_measurements_noisy` | Distance from the lens and albedo × cos θ from the `rgb` render go into VisionSIM: a 20 MHz continuous-wave sinusoid, 4 taps at 0°/90°/180°/270°, 1/d² falloff, ambient 0.05. The phase is decoded by least squares (`decode_sinusoid`) | Gupta et al. 2018; standard 4-phase CW-ToF | Fixed 2026-12-11. The old codes (constant modulation, one-hot references) gave 4 identical taps, so the decoded phase was 0 at every pixel. The 0.035 mm agreement reported then compared the decoded depth with the rendered depth it was made from, so it could not show that the rendered depth was 10–15 mm short. Fixed 2026-12-13 with the surface angle |
| iToF | approximate | `ideal_phase_amplitude` | Distance from the lens; phase = 2fd/c mod 1; amplitude = 0.25 × albedo × cos θ / d² (the noise-free tap amplitude) | — | Amplitude added 2026-12-18 (was `idealized_depth`, amplitude constant 1). Pixel-mean depth, so edges stay at the mean depth |
| Events | physical | `visionsim_generate_events_hdr` | Since C2: v2e in HDR mode on ln(255 I), fed the adaptive sub-frames and the snapshot frame. Before (`visionsim_generate_events`, `event_response: linlog`): VisionSIM v2e on the denoised linear luminance ×255, one frame per snapshot, emulator state kept per episode. Thresholds 0.2 ± 0.03, 30 Hz cutoff, 0.1 Hz leak, no refractory period, 1 Hz shot noise, all passed explicitly since 2026-12-18 | Hu, Liu & Delbruck 2021 (v2e) | Fixed 2026-12-11. v2e expects 0–255 input; we passed radiance 0–1, which falls in v2e's linear segment. A +50% brightness step then fired 0.24 events per pixel, the same as the shot noise. With ×255 it fires 2.0. Event binning is now vectorized |
| Events | approximate | `ideal_log_contrast_hdr` | Since C2: per pixel and per sub-frame, floor(\|ln(255·I) − reference\| / 0.2) ON or OFF events (`ideal_log_contrast` with lin_log before). Per pixel, floor(\|lin_log(255·I) − reference\| / 0.2) ON or OFF events. The reference is the pixel's level at its last event. No noise, filter or mismatch | Mueggler et al. 2017; Rebecq et al. 2018 (ESIM) | Fixed 2026-12-11. Before, it was one 0.05 threshold on the linear brightness difference, a different contrast law and threshold from the physical sensor |
| IMU | physical | `visionsim_emulate_imu_bmi088_output` | Since C4: as below, then the BMI088's per-episode fixed errors and its 145 Hz / 47 Hz filters at 400 Hz output (`imu_model: visionsim` keeps `visionsim_emulate_imu_bmi088`). Specific force (gravity included) and angular velocity in the hand frame from the pose history, plus white noise at the BMI088 densities and random-walk bias (VisionSIM default, assumed), then saturation and one-LSB rounding (±24 g in 7.18e-3 m/s², ±2000 °/s in 1.065e-3 rad/s) | Crassidis 2006; Bosch BST-BMI088-DS001-13 | New 2026-12-18 (was `visionsim_emulate_imu`, VisionSIM default noise, no ADC) |
| IMU | approximate | `ideal_kinematics` | Noise-free specific force `R^T (a − g)` and angular velocity from the last three poses, not rounded | Groves; same frame as VisionSIM | Rounding removed 2026-12-18 (was `ideal_kinematics_quantized`, 0.05). Fixed 2026-12-11: before, world-frame acceleration with no gravity |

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

The output is converted back to radiance units, so downstream tensors keep their scale. Events read their own clean render. Polarization has its own camera since 2026-12-18 (IMX250MZR: 10,538 e⁻ full well, 2.1 e⁻ read noise, 12 bit, exposure per episode with its 99th percentile at 80 % of full well, seed stream 4). iToF has its own pixel model below. Approximate RGB and stereo have no camera noise: they stay the ideal sensor.

### Perceptual challenges

`sensors.challenge` changes the scene for a whole run, and `eval.challenge` only for an eval (`scenes/challenges.py`). The physics does not change, so a seed gives the same start pose.

| Challenge | Change | What the sensors keep (seen in renders of one view) |
|---|---|---|
| `camouflage` | The T is matte, in the counter's colour | RGB keeps only shading and shadows; iToF and events still show the T |
| `dim` | Every light × 0.005, and the camera exposure is limited to 2000 e⁻ per radiance unit (assumed) | Physical RGB and stereo get about 3 e⁻ per film pixel and are very noisy. Events show only noise. iToF is unchanged, because it brings its own light |

Below the exposure limit, analog gain makes up the difference: shot and read noise stay, and the signal is not rounded away. Polarization had no sensor noise until 2026-12-18, so its earlier `dim` results are too good.

## iToF pixel model (physical)

`CameraNoise.itof` applies Poisson shot noise, Gaussian read noise, full-well clipping and quantization to the four taps, before they are averaged to policy pixels. Added 2026-12-12. The read noise is the onsemi AF0130 bound since 2026-12-18; the other values are assumed.

| Parameter | Value |
|---|---|
| Full well | 100,000 e⁻ per tap |
| Read noise | 6 e⁻ RMS (AF0130, on-chip memory; 20 e⁻ until 2026-12-18) |
| ADC | 12 bit |
| Exposure | Set anew for every frame, and shared by the four taps. The median pixel's brightest tap fills 25 % of the full well. The return falls with 1/d² and changes about 20 times during the approach, so one fixed exposure would be too dark at the start or saturate at contact |
| Saturated pixels | A pixel is invalid when any tap reaches full well: all four taps are set to 0, so I/A, Q/A and the amplitude are 0 and `valid` is false (Azure Kinect convention). Until 2026-12-18 only pixels where all four taps clipped were 0, and partly clipped fingers decoded wrong depths |

## Policy inputs

`sensors/policy_inputs.py` turns each version's measurements into one layout per modality. Approximate and physical go through the same function, so the encoder sees the same channels and value range, and the only difference between the two is the measurement. Every map is resized to 128 × 128 first (box average on an integer-multiple film).

| Modality | Channels | Physical source | Approximate source |
|---|---|---|---|
| RGB | linear R, G, B | camera-model film | clean film |
| Polarization | DoLP, S1/S0, S2/S0 | demosaiced IMX250MZR Stokes, averaged per policy pixel before the ratios | Fresnel diffuse Stokes |
| Stereo | left R, G, B and right R, G, B | camera-model films | clean films |
| iToF | I/A, Q/A, log amplitude in [0, 1] | first-harmonic fit of the 4 taps | ideal phase and ideal amplitude (constant 1 until layout 6) |
| Events | log(1 + positive count), log(1 + negative count) | v2e packet binned on the event grid | thresholded change since each pixel's last event |
| IMU | 6-vector | VisionSIM emulation, BMI088 ADC | finite differences, not rounded |

Neither version measures S3 (a division-of-focal-plane camera cannot), so the layout has no S3 channel. Events have no time channel so that the layout does not tell the network which version it reads: approximate events are counts without timestamps (and physical timestamps are coarse, see open issue 4). Pixels with S0 ≤ 1e-4 have zero polarization channels. The policies standardize every channel with statistics of their own training set.

`LAYOUT_VERSION` in that file numbers these layouts. Collect writes it into the demos and training into the checkpoint. Training refuses demos, and eval refuses checkpoints, with another number, unless the condition reads only RGB and the IMU, which have not changed.

**iToF amplitude.** The channel is `0.5 + log10(A / A₀) / 8`, clipped to [0, 1]. A₀ = 0.25 is the tap amplitude of an albedo-1 surface at 1 m. Until 2026-12-12 it was A divided by the frame's maximum. The hand is the nearest surface, at the top edge of the view, and its 1/d² return left 99 % of the rest of the frame below 0.00075. Its distance was given here as 0.33 mm. That was the depth from the near clip plane; from the lens it is about 12 mm, and the brightest return is about 400 times the median one, not a million times.

**Stereo rig.** The two eyes are 18 mm apart (the baseline of a RealSense D405, a common wrist camera) along the image's horizontal axis, 35 mm in front of the RGB lens. Until 2026-12-12 they were 65 mm apart along the image's vertical axis, and the gripper blocked most of the right eye's view. At the RGB lens position a finger blocks one side of each eye, with either baseline. The forward mount is an assumption, chosen so that nothing blocks the T. It also means that the stereo condition adds a second viewpoint, not only disparity.

## Lighting

The scene bundles carry no lights, only a constant white environment of radiance 1. The old fixed ceiling panel at (14.4, 5.95, 2.2) m lit none of the three setups. Since 2026-12-12 each room has `data/scenes/<room>/lighting.json`, which `sensor-sim scenes light` writes and `sensors/mitsuba/backend.py` applies. Approximate and physical renders use the same lights.

- **Placement.** One downward 1 × 1 m area light over the middle of the base, T and goal. It sits 5 cm below the lowest surface above the setup, and at most 1.6 m above the counter.
- **Calibration.** The command renders a fixed view near the wrist camera's, once with only the environment and once with only the panel. Rendering is linear in each light's radiance, so it then solves for both radiances:
  - mean luminance 0.30;
  - the environment gives 30 % of it;
  - the 99th percentile stays at or below 0.9.
- **Why the absolute level matters.** Approximate RGB and the event emulators read linear radiance, where 1.0 maps to 255. The physical camera re-exposes each episode anyway.

| Room | Environment radiance | Panel radiance | Panel height | Wrist-view mean luminance, before → after | Pixels above 1, before → after |
|---|---|---|---|---|---|
| kitchen1 | 0.75 | 3.85 | 1.61 m (ceiling 1.68 m) | 0.12 → 0.30 | 0 → 0 |
| diningroom | 0.21 | 3.73 | 2.38 m | 0.43 → 0.30 | 0 → 0 |
| ultramodern | 8.81 | 3.66 | 1.89 m | 0.01 → 0.30 | 0 → 0 |

All three rooms were exported again with true normals and recalibrated by 2026-12-13 (`docs/scene-setup.md`).

## Open issues

These limit how far the physical results can be trusted. Each one changes what the policy sees, so each needs its own decision. Issues 2, 13 and 14 were resolved and issue 5 in part on 2026-12-18 (layout 6). Issues 1 (mostly), 8 and 15 were resolved later that day in Phase B (layout 7), and issue 3 in part. The numbering is kept.

1. **Mostly resolved 2026-12-18 (Phase B1): physical polarization covered only the T in kitchen1.** The room was matte, and Mitsuba's `diffuse` BSDF depolarizes, so the counter and the arm read exactly 0. The room now renders as `pplastic`. kitchen1, step 4, ideal camera: physical DoLP median 0.0054, p90 0.031, p99 0.075, against 0 in the matte room. What remains:
   - **The approximate formula overstates DoLP.** On the same view it gives median 0.052 and p90 0.16, about 10 times the physical value. Under broad light the specular term, polarized at 90° to the diffuse term, partly cancels it. Where physical DoLP > 0.05, 49 % of pixels are within 15° of the approximate AoLP and 31 % are more than 60° off: diffuse-dominated against specular-dominated pixels. The approximate stack keeps only the diffuse term by design.
   - **The camera's noise floor exceeds most of the signal.** Through the IMX250MZR model, median DoLP is 0.086 in the plastic room and 0.039 in the matte room; dark gripper pixels read DoLP > 0.2 and p99 is 1.44. A real DoFP camera behaves the same way at these light levels unless it averages frames or exposes longer.
   - **The arm stays `diffuse`.** Its links are added after the room loads and are not converted.
   The history below describes the matte room.
   - **The T is half diffuse orange, half smooth copper.** The copper mirrors the ceiling and the cabinets, and that reflection carries the polarization.
   - **Cause of the missing T.** Until 2026-12-12 only the T's front face polarized. The room bundle's vertex normals were wrong: on the cabinet fronts (`mesh_28` in that bundle) they were more than 60° off the face for 87 % of the area. The ceiling rendered black and the cabinets nearly black, so the T's top mirrored darkness. Commit b6fea36 flat-shaded the room (`room_face_normals`) and recalibrated the lights. kitchen1 was then exported again with true normals, and `room_face_normals` is off. The two versions give the same RGB within a tenth of the render noise (21 poses), so their results can be mixed.
   - **Measured after b6fea36.** 78 frames of six held-out demos, 32 spp on a 256 film, read at 128 × 128: 95 % of the T's pixels have DoLP > 0.005 (worst frame 90 %). Over the whole image, 4.1 % of pixels have DoLP > 0.02, against 0.8 % before. No frame is blank and no pixel is non-finite. The T's top is weak, about 0.02, because the camera sees it nearly head-on.
   - **Runs before b6fea36 are not comparable.** The fix also changes RGB, stereo and events, because the room reflects more light. Demos, checkpoints and evals made with the old scene must not be mixed with new ones. Nothing in the code refuses such a mix.
   - **Non-finite pixels.** The wrong normals also caused the non-finite Stokes pixels that polarizing plastic on the T gave: 60 % of pixels with them, 0 % with flat shading.
   - **Glossy surfaces tried, then reverted on request.** A glossy counter, cabinet fronts and floor (`pplastic`) gave DoLP > 0.05 on 10–27 % of pixels. They cost 1 s more per physical stack at 32 spp on a 512 film. `data/scenes/kitchen1/materials.json` keeps those settings under `_glossy_option`.
   - **The approximate stack (then called fast) still differs, by decision (2026-12-13).** This gap compares materials, not sensor fidelity: in one view the physical DoLP is 0 at the 90th percentile and the approximate median is 0.056. On polarizing plastic the two agree (0.094 and 0.096 at 60°), so the approximate formula and its signs are right. The approximate stack computes polarization from Fresnel and surface normals on every surface, as if all of them were plastic. On the T's front face the approximate angle is about 90° from the physical one, which fits diffuse light against a mirror reflection.
   - **Other rooms.** The room exporter wrote these normals in all three rooms. It is fixed, and all three rooms were exported again (`docs/scene-setup.md`).
2. **Resolved 2026-12-18: physical polarization reported S3 and had no camera.** Division-of-focal-plane cameras such as the Sony IMX250MZR have only linear analyzers (0°, 45°, 90°, 135°) and cannot measure S3. Both stacks report S0–S2 (Phase A). Phase B2 added the four analyzer images, extinction ratio, mosaic, noise and demosaic (`sensors/dofp.py`). Still assumed: which corner of the 2 × 2 cell holds 90°, and no diattenuation correction in the demosaic.
3. **Mostly resolved 2026-12-18 (C3): the camera model had no sRGB tone curve or demosaicing.** RGB and stereo now read D405 pixel blocks behind a Bayer mosaic with 8-bit sRGB output, and a 10 ms exposure blur (assumed exposure). Lens effects are still not modelled. Before: Physical RGB and stereo now carry shot noise, read noise, saturation and 10-bit quantization (see Camera model). The policy still reads linear radiance, and the Monte Carlo noise of the 32 spp render sits under the sensor noise. The polarization camera has its own noise model since 2026-12-18.
4. **Resolved 2026-12-18 (C2): v2e got one frame per snapshot.** Adaptive ESIM sub-frames now render between snapshots (up to 16). Before: v2e expects frames about 1 ms apart, or interpolated frames; its 30 Hz photoreceptor filter warns when the gap is 50–200 ms. Event timestamps within a snapshot are therefore coarse. A 1 cm move shifts the image by about 8 pixels of a 256 px film, while ESIM samples at under 1 pixel, so events appear at the old and new place of an edge and not between them. Fix: render sub-frames. This costs more time per snapshot.
5. **Mostly resolved 2026-12-18 (C1): iToF had no multipath.** The phasor tracer adds one indirect bounce, shadows from the offset emitter and 100/120 MHz. Albedo is still the visible-light albedo. Before: VisionSIM's `simulate_measurements` is the direct-light model, and albedo is the visible-light albedo rather than near-infrared reflectance. Multipath needs a transient render (Phase C1). Shot and read noise were added on 2026-12-12. Mixed pixels were fixed on 2026-12-18: the taps of 4 × 4 first-hit samples are summed per pixel.
6. **Resolved 2026-12-11: the iToF policy tensor differed between versions.** Physical sent the 4 normalized taps and fast sent depth. Both now send I/A, Q/A and an amplitude; see Policy inputs.
7. **The policies were trained on the old definitions.** The ACT, Diffusion and SmolVLA checkpoints in the profile run saw the old RGB, events, IMU and polarization inputs. Timing is unaffected; task success needs retraining.
8. **iToF noise depends on assumed values.** On four recorded kitchen1 views, depth per policy pixel is off by 6–8 mm in the median (measured, unsaturated pixels); the noise-free sensor was off by 0.1 mm. The fingers saturate on 25–37 % of the pixels. It scales with 1/frequency and about 1/√(full well). Confirmed 2026-12-18 on a scripted kitchen1 reach (4 steps, 128 px): the gripper fills 37–40 % of the frame at 1.2–3 cm, its taps reach about 80× full well because the exposure puts the median pixel at 25 % (`itof_e_per_unit`), and 40–47 % of pixels decode more than 5 cm off, in both the old and the sub-pixel model. A real sensor would also saturate this close unless it uses several exposures. **Resolved 2026-12-18 (Phase B):** saturated pixels are invalid, all taps 0, as the Azure Kinect reports them. Real CW-ToF cameras with HDR merge two exposures and still report invalid where both saturate; the AF0130's HDR behaviour is not public, so it is not modelled. The read noise is now the AF0130's 6 e⁻; full well and exposure stay assumed.
9. **In stream mode, Diffusion's two observation steps are 8 control steps apart.** Training uses consecutive steps, and stream mode adds an observation only when the policy replans. The grid uses sync mode, which adds every step. Fix this before comparing Diffusion in stream mode.
10. **Fixed 2026-12-13: physical events stopped in quiet scenes.** After 100 frames without signal in one episode, v2e returned early: no shot noise, and its clock stood still until the next signal, when every pixel fired at once. In the one-seed push-T grid this affects only `dim`: 341 of 6250 demo steps (325 empty, 16 bursts), all after step 100. The normal, held-out and `camouflage` demos have no such step.
11. **Partly resolved 2026-12-18 (C2): events in `dim` depended on an assumed exposure.** The log response is scale-invariant above its floor, and the floor scales with the light (issue 16), so `dim` no longer empties the event stream through v2e's linear segment. Before: Radiance 1.0 maps to 255 on v2e's scale, and v2e is linear below 20. At 0.005 of the light every surface falls in the linear part, so contrast no longer reaches the threshold: fast events are empty in 88 % of the demo steps. Real event cameras respond logarithmically over a much wider range, so `dim` does not show that event cameras fail in low light.
12. **Resolved 2026-12-18 (C2): v2e flattened dark pixels.** Both stacks now read ln radiance. Before: Its curve is linear below 20/255, to hide the 8-bit noise of real video. Our renders do not have that noise, and 22 % of one kitchen1 view lies below 20/255, so its contrast is understated.
13. **Resolved 2026-12-18: the IMU noise was VisionSIM's default.** It now comes from the BMI088 data sheet. Before: It is 3–4 times the values in Table I of the paper VisionSIM links (Leutenegger et al. 2013): gyro 1.2e-3 against 4.0e-4, accelerometer 8e-3 against 2.0e-3.
14. **Resolved 2026-12-18: `disparity_mae` in the report was not a disparity.** It is the difference of the left-right brightness differences of the two versions, now named `pair_difference_mae`. Since Phase B, OpenCV StereoSGBM reports `disparity_epe_physical_px` and `disparity_epe_approximate_px` against f·B/Z. On fake-kinematics kitchen1 views the EPE is 3.6–6.0 px with 20–37 % matched: the view is a grey surface whose only texture is per-eye Monte Carlo noise. The metric itself recovers a textured plane within 0.17 px.
15. **Resolved 2026-12-18 (Phase B): `phase_mae` did not wrap.** It is the mean of |physical phase − approximate phase| in cycles, so a pixel near 0 m that noise pushes across the wrap (0.001 against 0.999) counts as almost a full cycle. On kitchen1 it reads 0.18 cycles in both the old and the new iToF model. It now uses the circular difference over pixels valid in both versions: 0.003–0.006 cycles on kitchen1.
16. **Resolved 2026-12-18: dark pixels fired more events as sub-frames were added (C2).** On 20 recorded steps, pixels below radiance 0.01 gave 38 % of the ideal pixel's events at one frame per step, 59 % at 16 and 89 % at 1,024. On a step where the hand moved 0.07 mm, every event came from pixels below 0.001: render jitter between poses, amplified by the log response. The adaptive sub-frames ignore those pixels when choosing renders, but the pixels still fire. Fix: the log floor rose from 1e-4 to 3e-3, the radiance where render jitter between adjacent sub-frames (99th percentile of the log change, 256 sub-frames) falls from half a threshold (0.10 at 1e-3–3e-3) to 0.04 (3e-3–1e-2). On the same 20 steps, dark pixels now give 10 % of the ideal pixel's events instead of 86 %, events grow 1.19× from 16 to 256 sub-frames instead of 2.66×, and lit pixels keep every event; 1e-2 would drop up to 8 % of lit events. Jitter is relative to brightness, so the floor scales with the scene's light (0.005 in `dim`). Not chosen: v2e's intensity-dependent bandwidth in the approximate pixel, which would put a detector effect in the approximate stack, and accepting, which keeps events that carry no scene change and grow with the render count.
17. **Decided 2026-12-18: the gyroscope reads 0.17 °/s rms through its 47 Hz filter, against the BMI088's 0.1 °/s (C4).** √2 is the noise convention: VisionSIM draws density/√dt (two-sided), while the data sheet's 0.014 °/s/√Hz × √47 Hz = 0.096 °/s is one-sided. The first-order filter's noise bandwidth adds 1.2. Dividing the densities by √2 would match the data sheet. Decision: keep VisionSIM's convention, so the physical gyroscope is about 1.7× noisier than the data sheet's typical value; state this wherever IMU noise is compared with the part.
