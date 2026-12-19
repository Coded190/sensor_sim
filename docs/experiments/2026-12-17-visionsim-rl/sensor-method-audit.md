# Sensor method audit: approximate versus physically grounded

Branch `sensor-method-audit`, 2026-12-18. The audit sections below describe the code at 041a932, before Phase A. The status section records what has changed since.

[December 17 meeting answers](meeting-answers.md) · [Progress log](progress.md) · [Sensor reference](../../sensors.md) · [Sensor fixes report for the next meeting](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md) · [Sensor reference on the branch](../../../../sensor_sim-sensor-method-audit/docs/sensors.md)

## Status (updated 2026-12-18)

**Phases A, B and C are done** in the worktree `/home/cmoore/sensor_sim-sensor-method-audit` (branch `sensor-method-audit`). Commits there: `73ea2bf` records main's uncommitted base, `d1f8409` is Phase A, `81d7960` is Phase B, `32b6c88` is Phase C, `779c01c` holds decisions 11 and 12. Main is unchanged at `041a932`. Before the audit can close: `make smoke` on the branch and the merge, under the conditions in [Before closing](#before-closing-the-audit). Results, figures and the next-step table are in the [sensor fixes report](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md).

| # | Item | Status | Where | Evidence |
|---|---|---|---|---|
| A1 | R, S and T tiers per method | Done: `METHOD_TIERS` covers every definition a measurement can carry; unknown names raise. The registry and sensors.md do not yet read from it | [methods.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/methods.py#L44) | `test_every_definition_a_measurement_can_carry_has_three_fidelity_tiers` |
| A2 | IMU rounding moved to physical | Done. Physical: BMI088 ADC, ±24 g in 7.18e-3 m/s² and ±2000 °/s in 1.065e-3 rad/s, BMI088 noise densities. Approximate: exact. Definitions `visionsim_emulate_imu_bmi088` and `ideal_kinematics` | [methods.py:imu_adc](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/methods.py#L285), [hardware.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/hardware.py) | Stationary σ within 1.3 % (accel) and 2.3 % (gyro) of density/√dt |
| A3 | `pose_dt` required | Done; the fake simulator sets 2 ms | [measurements.py:_pose_dt](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/measurements.py#L203) | A packet without it raises `pose_dt_missing` |
| A4 | Every v2e and IMU argument explicit | Done; the event log lists each value | [methods.py:event_emulator_settings](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/methods.py#L110), [imu_settings](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/methods.py#L273) | Registry constant checks |
| A5 | Approximate iToF amplitude | Done: 0.25 × albedo × cos θ / d². Definition `ideal_phase_amplitude` | [methods.py:ideal_itof_amplitude](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/methods.py#L187) | kitchen1: median physical/approximate amplitude 1.000–1.0005 on interior pixels |
| A6 | `disparity_mae` | Renamed `pair_difference_mae`; old run files are read under the new name. The SGM disparity error is deferred: it needs OpenCV as a new dependency | [measurements.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/measurements.py#L505) | Golden report test |
| — | Rename `fast` → `approximate` | Done across code, configs, scripts and tests; `fast` still loads | [stacks.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/stacks.py) | `tests/test_stacks.py` |
| — | S3 dropped | Done in both stacks; `polarization_mae` averages S1 and S2. Definition `mitsuba_stokes_s012` | [polarization.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/polarization.py#L24) | — |
| C1 (part) | Physical iToF mixed pixels | Done for direct light: own first-hit render, 4 × 4 samples per pixel, VisionSIM taps per sample averaged per pixel (`sensors.itof_subpixels`, 0 = old). Definition `visionsim_direct_itof_subpixel_noisy`. 28–36 ms per snapshot. Multipath, shadows from an offset light and NIR are still missing | [backend.py:render_itof_samples](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/mitsuba/backend.py#L815), [emulated.py:itof_subpixel_taps](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/emulated.py#L94) | Two-depth pixel equals the analytic phasor sum within 1 mm; kitchen1 decode moves on 1.9–2.0 % of pixels (edges) by more than 5 cm |
| B1 | Room in polarizing plastic | Done: every innermost `diffuse` room BSDF becomes `pplastic` (GGX, α 0.4, η 1.5, same colour) at load; `sensors.room_material`, default `pplastic`. The arm stays `diffuse` | [backend.py:apply_room_material](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/mitsuba/backend.py) | Plane, 20–70°: diffuse DoLP within 0.0004 of Atkinson–Hancock, specular within 0.0004 of Fresnel, AoLP 90° apart; kitchen1 physical DoLP median 0 → 0.0054 |
| B2 | IMX250MZR DoFP camera as physical default | Done: four analyzers at extinction ratio 300, 2 × 2 mosaic, Poisson–Gaussian noise (10,538 e⁻, 2.1 e⁻, 12 bit), bilinear demosaic, S0–S2. Definition `mitsuba_stokes_dofp_noisy`; `polarization_sensor: ideal` keeps the ideal camera | [dofp.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/dofp.py) | Uniform patch recovered within d = 0.993; unpolarized DoLP floor 0.0072; noise 0.74–0.76 of two-pixel shot noise |
| B3 | One path depth | Done: 8 for every render (was RGB unbounded, Stokes 8) | `render.max_depth` in the registry | kitchen1 at 1024 spp: depth 8 loses ≤ 0.01 % of luminance; one 32 spp render has 9.2–9.7 % noise |
| B+ | Saturated iToF pixels, AF0130 read noise | Done: any tap at full well makes the pixel invalid (all taps 0), the Azure Kinect convention; read noise 6 e⁻ | [camera_noise.py:invalidate_saturated](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/camera_noise.py) | kitchen1: 37.7–37.8 % invalid against 36.9–37.1 % nearer than 10 cm; scene median error 13.0–14.4 mm |
| A6b | SGM disparity error | Done with OpenCV StereoSGBM (`opencv-python-headless` 5.1, new dependency): `disparity_epe_physical_px`, `disparity_epe_approximate_px` | [disparity.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/disparity.py) | Textured plane: EPE 0.001 and 0.17 px; kitchen1 fake views 3.6–6.0 px (textureless) |
| — | `phase_mae` wrap (issue 15) | Done: circular difference over pixels valid in both versions | measurements.py | kitchen1: 0.003–0.006 cycles |
| C2 | Event sub-frames, log response | Done: adaptive ESIM sub-frames at interpolated poses, at most 16 renders, chosen on lit pixels (radiance ≥ 0.01); both stacks read ln radiance; v2e in HDR mode with its intensity fix (new VisionSIM patch). Definitions `visionsim_generate_events_hdr`, `ideal_log_contrast_hdr` | [temporal.py:esim_subframes](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/temporal.py), [measurements.py:finalize_pair](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/measurements.py) | 20 recorded steps against 1,024 frames, lit pixels: median count error 0.35 at one frame, 0.20 adaptive (14.2 renders on average), 0 renders on still steps |
| C1 | Phasor iToF | Done: Dr.Jit path tracer to an emitter on the camera face, depth 3, 16 spp, 100 + 120 MHz, unwrapped over 7.49 m; shadowed, saturated or disagreeing pixels invalid; `dr.freeze` brings it to 10 ms per snapshot. Definition `mitsuba_phasor_itof_dual_noisy` | [itof_phasor.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/itof_phasor.py), [backend.py:trace_itof_phasor](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/mitsuba/backend.py) | Plane within 1.5 % of VisionSIM; corner one-bounce phasor within 1 % of quadrature; kitchen1 41–45 % valid |
| C3 | Sensor pixel blocks, Bayer, sRGB, RGB exposure | Done: a film pixel averages 100 D405 pixels (RGGB, 8-bit sRGB) or 366 IMX250MZR pixels; physical RGB and stereo average 4 renders over 10 ms (assumed). Definitions `mitsuba_path_rgb_d405_exposed_noisy`, `mitsuba_stereo_pair_d405_exposed_noisy`, `mitsuba_stokes_dofp_fullres_noisy` | [camera_noise.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/camera_noise.py), [dofp.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/dofp.py) | kitchen1 DoLP: render 0.051–0.054, old film-scale mosaic 0.22–0.26 noise-free, sensor blocks 0.057–0.061 with noise; moving edge blurs by speed × exposure |
| C4 | BMI088 output stage | Done: per-episode scale, cross-axis, alignment, offsets, g-sensitivity; 145 Hz / 47 Hz first-order filters at 400 Hz output. Definition `visionsim_emulate_imu_bmi088_output` | [imu_model.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/imu_model.py) | 10 min Allan deviation within 20 %; gyroscope 0.17 °/s rms against the data sheet's 0.1 °/s (open) |
| C5 | Cheap approximate render tier | Done as an option (`approximate_render: cheap`), not the default: depth 2, 4 spp, denoised, definitions with `_cheap` | [wrist.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/mitsuba/wrist.py) | kitchen1: 7.1 ms and 14.6 dB against matched 10.0 ms and 18.2 dB; 33 % too dark |
| — | Arm in polarizing plastic | Done: `sensors.arm_material`, default `pplastic` | [backend.py:apply_arm_material](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/mitsuba/backend.py) | `tests/test_room_plastic.py`; readback counts arm BSDFs |

`LAYOUT_VERSION` is 8 after Phase C: every modality changed. Experiment configs also pin `event_subframes: 1`, `event_response: linlog`, `itof_model: samples`, `itof_frequencies_mhz: [20]`, `camera_pixels: film`, `rgb_exposure_ms: 0.0`, `imu_model: visionsim` and `arm_material: diffuse`. After Phase C: `make test` selection 551 passed, 31 deselected; GPU suite with the control17 replay bank 28 passed; `make check-patches`, Ruff and Pyright clean; kitchen1 end-to-end replay of 30 steps with no readback mismatch, 0.48 s per paired step. Not run: `make smoke` (Isaac Sim).

`LAYOUT_VERSION` was 7 after Phase B: every image, polarization and iToF changed (6 after Phase A: IMU and iToF). Experiment configs pin `room_material: diffuse` and `max_depth: 0` to keep their old renders. After Phase B: `make test` selection 536 passed, 29 deselected; GPU suite with the control17 replay bank 26 passed; `make check-patches`, Ruff and Pyright clean. Not run: `make smoke` (Isaac Sim). After Phase A: 523 passed, 25 deselected.

**Found while doing Phase C.**
- The film-scale DoFP mosaic of Phase B created false DoLP at every edge: 0.22–0.26 noise-free on kitchen1 against 0.051–0.054 in the render. Most of the Phase B "noise floor" was this. Sensor pixel blocks remove it.
- A 4,096-frame event reference is dominated by near-black pixels: render jitter between poses fires events through the log response. Dark-pixel events grew with sub-frames (38 % → 59 % of the ideal pixel's events from 1 to 16 frames). Resolved by decision 11.
- The wrist camera's lens point lies inside the hand mesh; camera rays escape only through the 10 mm near clip. An iToF emitter at the lens was dark; it now sits on the camera face.
- A recorded Mitsuba graph replays one spp; rendering a scene at a second spp aborted Dr.Jit.
- The gyroscope noise convention differs from the data sheet by √2 (VisionSIM two-sided, BMI088 one-sided). Kept by decision 12.
- `pplastic` changes calibration-view luminance by −6 % (kitchen1), 0 % (diningroom) and +24 % (ultramodern); lights not recalibrated.

**Found while doing Phase B.**
- The approximate polarization formula overstates DoLP about tenfold on kitchen1 (median 0.052 against 0.0054 physical, ideal camera). Specular polarization, at 90° to the diffuse part, partly cancels it under broad light; the formula keeps only the diffuse term.
- Through the IMX250MZR model the noise floor exceeds most of the signal: median DoLP 0.086 in the plastic room and 0.039 in the matte room, which has none.
- `pplastic` darkens the scene: mean physical RGB 0.54 → 0.49. The lights were not recalibrated.
- The fake-kinematics kitchen1 view is too textureless for SGM (20–37 % matched); disparity must be read on demo views with the T in sight.

**Found while doing Phase A.**
- The noisy physical iToF decodes 40–47 % of kitchen1 pixels more than 5 cm off. The gripper (1.2–3 cm, 37–40 % of the frame) saturates at about 80× full well under the median-pixel exposure. [sensors.md issue 8](../../../../sensor_sim-sensor-method-audit/docs/sensors.md#open-issues) already recorded finger saturation; handled in Phase B by invalidation.
- `phase_mae` subtracted phases without wrapping; fixed in Phase B ([issue 15](../../../../sensor_sim-sensor-method-audit/docs/sensors.md#open-issues)).
- Correction to the iToF verdict below: the old model's edge pixel is not a single clean depth. It decodes the mean of the depths it covers, which is itself an in-between value. A real pixel weights each return by its amplitude (1/d²), so near objects dominate. Both are "flying" values; only the second is physical.

## Summary

1. **The labels "fast" and "physical" vary two things at once.** Each modality varies a different one. A sensor has three fidelity axes:
   - **render (R):** the light transport and scene the image is made from;
   - **sensor model (S):** the detector non-idealities;
   - **temporal sampling (T):** how often the world is sampled between observations.

   In RGB, stereo, events, iToF and IMU, fast and physical share the same render and differ only in S. In polarization they differ in R and S, and they model different physical effects. No modality varies T. "Fast" RGB, stereo and events are therefore no cheaper to render (measured 9.6 vs 11.1 ms for RGB, smoke run, [phase 1](phase-1-system-and-parameters.md)).
2. **VisionSIM is the right sensor layer, but we run it outside the conditions its authors require.** By its own paper ([arXiv 2611.08368](https://arxiv.org/abs/2611.08368)), VisionSIM is "physically grounded" only in its sensor layer: "We first render the clean scene, and then apply physical non-idealities." It expects inputs that carry the physics:
   - events need frames at about 4 kHz;
   - RGB needs many summed sub-frames to form motion blur;
   - iToF needs depth and albedo, and the paper states its model "misses the multipath."

   We feed v2e one frame per 50 ms snapshot, and we feed iToF a visible-light albedo. Our physical events and iToF are therefore noisy approximations, not physically grounded measurements.
3. **Physical RGB and stereo do not use VisionSIM.** They use our own Poisson–Gaussian model ([camera_noise.py](../../../src/sensor_sim/sensors/camera_noise.py)). VisionSIM ships an RGB emulator ([rgb.py](../../../third_party/visionsim/visionsim/emulate/rgb.py)) that adds motion blur and an sRGB curve, but nothing calls it. Physical polarization uses no VisionSIM code either: it is Mitsuba's polarized path tracer, with no sensor model by default.
4. **Four placement errors**, where an effect sits in the wrong stack or the stacks model different physics:
   - Fast polarization models diffuse polarization that physical cannot produce, because Mitsuba's `diffuse` BSDF depolarizes. Physical models specular polarization that fast ignores.
   - Fast IMU quantizes to 0.05 (m/s² and rad/s); physical does not quantize at all. Quantization is a sensor effect, so it belongs in physical.
   - Fast iToF sends a constant amplitude; physical sends a 1/d² amplitude. That is a difference in information, not only in fidelity.
   - Physical polarization reports S3. A real division-of-focal-plane camera cannot measure it. The policy already drops S3.
5. **What is right.**
   - IMU: both stacks use the same specific-force convention (`R^T (a − g)`, 9.8 m/s² at rest). VisionSIM's noise model is the standard one.
   - Stereo eyes are distinct viewpoints, 18 mm apart.
   - Physical polarization is real polarized transport.
   - The fast event and fast iToF formulas are correct ideal sensors.

## How the literature splits approximate from grounded

The working definition this audit uses:

- An **approximate** measurement applies an analytic function to renderer ground truth (depth, normals, clean radiance) at the observation instant.
- A **physically grounded** measurement has two requirements:
  - the render carries the quantity the sensor physically integrates: light from its own illuminator, polarization state, or radiance over its exposure or between events;
  - a detector model with documented parameters converts that quantity into the output.

| Sensor | Approximate (literature) | Physically grounded (literature) | Key sources |
|---|---|---|---|
| RGB | Raster or direct-light render; ideal linear radiance; additive Gaussian noise | Converged global illumination. Exposure integral over sub-frames (motion blur). Poisson shot noise plus Gaussian read noise. Full well, gain, ADC. Bayer mosaic and demosaic, response curve or tone curve | VisionSIM paper §RGB (Hasinoff 2010; Grossberg & Nayar 2004); [Wei et al. 2020](https://arxiv.org/abs/2003.12751v2); EMVA 1288; [DiffPhysCam](https://arxiv.org/pdf/2508.08831) |
| Stereo | Two clean renders, or disparity = fB/Z from depth | Passive: two renders through the RGB camera model, synchronized and calibrated, then on-board matching if the product outputs depth. Active (D415/D435): IR pattern projection, IR light transport, then SGM matching | [Zhang et al., T-RO 2023](https://arxiv.org/abs/2201.11924) (SAPIEN [StereoDepthSensor](https://sapien.ucsd.edu/docs/2.2/tutorial/rendering/depth_sensor.html)); [RaSim](https://ar5iv.labs.arxiv.org/html/2404.03962) |
| Polarization | Fresnel formulas on normals with an assumed index (shape-from-polarization models) | Mueller-matrix path tracing with polarization-aware BSDFs, including polarized diffuse (pBRDF). Then a DoFP sensor: four analyzer images, extinction ratio, 2×2 mosaic, noise, demosaic, S0–S2 only | [Atkinson & Hancock 2006](https://eprints.whiterose.ac.uk/1998/1/hancocker14.pdf); Baek et al. 2018 (Mitsuba `pplastic`); [Mitsuba polarization](https://mitsuba.readthedocs.io/en/latest/src/key_topics/polarization.html); [Qiu et al., DoFP demosaicking](https://core.ac.uk/works/275352918) |
| iToF | Depth → phase = 2fd/c (with or without noise). Direct-only correlation on depth and albedo (Gupta 2018) | Active illumination rendered from the camera. Path-length-resolved transport correlated with the modulation code, so multipath, mixed pixels and BRDF follow from the render. NIR reflectance. Then a tap noise model | VisionSIM paper §iToF (Lange & Seitz 2001; Gupta 2018); [mitransient](https://arxiv.org/abs/2510.25660); [DeepToF, Marco 2017](https://arxiv.org/pdf/1805.09305); [Su et al. 2018](https://www.cs.princeton.edu/~fheide/papers/EndToEndTOF.pdf); [iToF2dToF](https://arxiv.org/pdf/2103.07087v3); Meister et al. 2013 |
| Events | Frame differencing of log intensity between two frames | Level crossings on densely sampled log radiance: ESIM's adaptive rendering, or v2e/VisionSIM on frames interpolated to kHz. Pixel model: threshold mismatch, photoreceptor bandwidth, leak, shot noise, refractory period | [ESIM, Rebecq 2018](https://proceedings.mlr.press/v87/rebecq18a.html); [v2e, Hu 2021](https://openaccess.thecvf.com/content/CVPR2021W/EventVision/papers/Hu_v2e_From_Video_Frames_to_Realistic_DVS_Events_CVPRW_2021_paper.pdf); [EVIS (Isaac Sim)](https://arxiv.org/pdf/2607.08098); [Stoffregen 2020](https://arxiv.org/pdf/2003.09078) |
| IMU | Finite differences of poses, noise-free | Specific force and angular rate at the mount, sampled at the IMU's rate. White noise plus bias random walk (Allan and Kalibr parameters). Scale factor, misalignment, saturation, quantization, band-limiting filter | Crassidis 2006; Forster 2015; Leutenegger 2015 (all VisionSIM refs); [Kalibr / Aria IMU noise model](https://facebookresearch.github.io/projectaria_tools/docs/tech_insights/imu_noise_model) |

## Per-sensor audit

R, S and T are the axes defined in the Summary.

### RGB

| | Fast `path_rgb` | Physical `mitsuba_path_rgb_noisy` |
|---|---|---|
| Render | Mitsuba `path`, 32 spp, unbounded depth, `cuda_ad_rgb` | Same film settings, separate render call |
| Sensor | None (ideal linear radiance) | Poisson–Gaussian: 10,000 e⁻ well, 2 e⁻ read, 10 bit, per-episode exposure. All assumed values |
| Code | [measurements.py:fast_from_products](../../../src/sensor_sim/sensors/measurements.py#L396), [backend.py:rgb_integrator](../../../src/sensor_sim/sensors/mitsuba/backend.py#L664) | [camera_noise.py:CameraNoise](../../../src/sensor_sim/sensors/camera_noise.py#L98), [measurements.py:measurements_from_products](../../../src/sensor_sim/sensors/measurements.py#L235) |

**Verdict:** the grouping is right for S, and both stacks are approximate in R. Physical is missing:
- motion blur (T);
- Bayer mosaic and demosaic;
- a response or tone curve.

Fast is not cheaper, because only S differs. Under the default `sensors.max_depth = 0`, RGB renders use unbounded depth and the Stokes render uses depth 8, so physical RGB and polarization differ in transport (I-11).

### Stereo

| | Fast `path_stereo_pair` | Physical `mitsuba_stereo_pair_noisy` |
|---|---|---|
| Render | Two renders 18 mm apart, 35 mm ahead of the RGB lens | Same |
| Sensor | None | Independent camera noise per eye, shared exposure |
| Code | [emulated.py:stereo_offsets](../../../src/sensor_sim/sensors/emulated.py#L13), [measurements.py:grab_jobs](../../../src/sensor_sim/sensors/measurements.py#L625) | same + [camera_noise.py](../../../src/sensor_sim/sensors/camera_noise.py) |

**Verdict:** the grouping is consistent, and the viewpoints are distinct (verified in code). Physical adds only noise. There is no calibration error, no synchronization offset and no disparity product. The D405 baseline suggests a passive stereo camera, where two renders are the right raw input; this is to be verified against the datasheet. The report metric `disparity_mae` is not a disparity ([sensors.md issue 14](../../sensors.md#open-issues-not-changed)).

### Polarization

| | Fast `fresnel_diffuse_from_normals` | Physical `mitsuba_stokes` |
|---|---|---|
| Render | Reuses `fast_rgb` colour and shading normals | Separate render: `stokes` integrator over `path`, depth 8, `cuda_ad_spectral_polarized` |
| Physics | Diffuse-reflection DoLP (Atkinson & Hancock eq. 3), n = 1.5 on every surface, AoLP = projected normal, S3 = 0 | Mueller transport. Polarizes only through conductor, dielectric and `pplastic` surfaces. Mitsuba's `diffuse` (the whole room) depolarizes |
| Sensor | None | None by default. Opt-in `analyzer_gain`: four analyzers and noise, no mosaic, no extinction ratio |
| Code | [polarization.py:fresnel_diffuse_stokes](../../../src/sensor_sim/sensors/polarization.py#L66) | [scene_dict.py:build_scene_dict](../../../src/sensor_sim/sensors/mitsuba/scene_dict.py#L211), [polarization.py:stokes_from_film](../../../src/sensor_sim/sensors/polarization.py#L11), [analyzer.py](../../../src/sensor_sim/sensors/analyzer.py) |

**Verdict: this is the largest inconsistency.** Fast is not an approximation of physical. Each stack models an effect the other omits:
- Fast has diffuse polarization, which real paint and plastic show.
- Physical has specular and metal polarization.

In one view, physical DoLP is 0 at the 90th percentile and the fast median is 0.056 ([sensors.md issue 1](../../sensors.md#open-issues-not-changed)). The gap is a material choice, not sensor fidelity. Mitsuba's own `pplastic` documentation confirms that real diffuse polarization exists and is "comparatively weak and has its orientation flipped by 90 degrees" ([pplastic.cpp](../../../third_party/mitsuba3/src/bsdfs/pplastic.cpp)).

Other polarization notes:
- `thindielectric`, `roughdielectric` and `roughplastic` are not polarization-aware in Mitsuba. [light_units.py](../../../src/sensor_sim/sensors/mitsuba/light_units.py#L190) already flags them.
- The `film-control-*` challenge ([film_control.py](../../../src/sensor_sim/sensors/film_control.py)) paints 60 % DoLP onto the T. It is not physics and must never be reported as physical polarization.

### iToF

| | Fast `idealized_depth` | Physical `visionsim_simulate_measurements_noisy` |
|---|---|---|
| Render | Lens-distance AOV of `fast_rgb` | Lens-distance, albedo and normal AOVs of `rgb` (no own render) |
| Physics | Phase = 2fd/c mod 1 at 20 MHz. Amplitude constant 1 | VisionSIM direct correlation model (Gupta 2018): 4-tap sinusoid, albedo × cos θ / d², ambient 0.05 (assumed) |
| Sensor | None | Shot and read noise, 100,000 e⁻ well, 12 bit, per-frame exposure (assumed) |
| Code | [methods.py:homodyne_phase](../../../src/sensor_sim/sensors/methods.py#L123) | [emulated.py:itof_taps](../../../src/sensor_sim/sensors/emulated.py#L47), [simulation.py:simulate_measurements](../../../third_party/visionsim/visionsim/emulate/itof/simulation.py#L57), [camera_noise.py:CameraNoise.itof](../../../src/sensor_sim/sensors/camera_noise.py#L127) |

**Verdict:** both stacks are geometric depth-to-phase conversions. Stage 2.4 of the spec asks us to keep these separate from simulated active illumination. Physical adds radiometry and noise, but no light from its own source enters the render. Specifically:
- No multipath. The opt-in [temporal.py:indirect](../../../src/sensor_sim/sensors/temporal.py#L36) is a visible-patch heuristic with no occlusion.
- Visible albedo, not NIR reflectance.
- A Lambertian cos θ in place of the BSDF.
- No illuminator offset, so no illuminator shadows.
- **Mixed pixels are computed wrongly.** The depth AOV averages distance within a pixel before the phase is computed. A real pixel sums the complex phasors of each return. At edges this gives one mean depth where a real sensor gives a flying pixel.

The physical label overstates the method. It is a "noisy direct iToF approximation."

### Events

| | Fast `ideal_log_contrast` | Physical `visionsim_generate_events` |
|---|---|---|
| Render | Own fixed-seed, denoised luminance render | Same |
| Temporal | One frame per snapshot (control step) | Same. `event_subframes` defaults to 1; pose-interpolated sub-frames are opt-in |
| Pixel | Ideal level crossing on v2e's `lin_log(255·I)`, threshold 0.2 | v2e: thresholds 0.2 ± 0.03, 30 Hz photoreceptor low-pass, 0.1 Hz leak, 1 Hz shot noise, refractory 0 |
| Code | [methods.py:ideal_event_counts](../../../src/sensor_sim/sensors/methods.py#L79), [emulated.py:fast_events](../../../src/sensor_sim/sensors/emulated.py#L123) | [stream.py:_live_events](../../../src/sensor_sim/sensors/stream.py#L393), [emulator.py:EventEmulator](../../../third_party/visionsim/visionsim/emulate/dvs/v2e/emulator.py#L25) |

**Verdict:** S is grouped correctly: fast is v2e's core without noise. In T, both stacks are frame-differencing approximations.
- VisionSIM itself runs v2e at 4 kHz, with a frame rate chosen to keep the 95th-percentile optical flow at "a few pixels". We step it at 50 ms, where a 1 cm hand move shifts an edge about 8 px of a 256 px film ([sensors.md issue 4](../../sensors.md#open-issues-not-changed)).
- The photoreceptor filter, the refractory period and the timestamps cannot behave physically at that step.
- The ×255 exposure and v2e's linear segment below 20 (`EVENT_DN_PER_RADIANCE`) are video-input artefacts. They understate contrast in dark regions (issues 11–12). v2e has an `hdr` mode for log-encoded input, which suits linear HDR renders better.
- The OptiX denoising of event frames is a necessary but non-physical step.

### IMU

| | Fast `ideal_kinematics_quantized` | Physical `visionsim_emulate_imu` |
|---|---|---|
| Input | Last three hand poses (FK of PhysX joints, 500 Hz) | All poses since the last control step (25 at 2 ms), cubic pose spline |
| Physics | `R^T (a − g)` by backward difference, rotation-vector gyro | Same convention, spline derivatives |
| Sensor | Rounded to 0.05 in m/s² and rad/s | White noise plus bias random walk (Crassidis). VisionSIM defaults, 3–4× Leutenegger Table I (issue 13). No quantization |
| Output | Last sample | Last sample. Bias carried across steps |
| Code | [methods.py:ideal_imu](../../../src/sensor_sim/sensors/methods.py#L174), [methods.py:quantize](../../../src/sensor_sim/sensors/methods.py#L199) | [stream.py:_live_imu](../../../src/sensor_sim/sensors/stream.py#L410), [imu.py:emulate_imu](../../../third_party/visionsim/visionsim/emulate/imu.py#L103) |

**Verdict:** the grouping is right, and VisionSIM's model is the standard grounded baseline. Measured today, with noise off and 25 poses at 2 ms:

| Input | VisionSIM end-sample error | Fast error | Per-sample noise σ (VisionSIM defaults, 500 Hz) |
|---|---|---|---|
| Constant acceleration | 0 | 0 | — |
| Constant yaw rate | 0 | 0 | — |
| 5 Hz, 1 cm oscillation | 0.027 m/s² | 0.062 m/s² | 0.18 m/s² |

The estimator difference is therefore not a confound. Four problems remain:
- **Quantization is in the wrong stack** (0.05 rad/s is also coarse).
- **The policy sees one 2 ms sample.** That is decimation without an anti-alias filter: contact vibration aliases into the reading.
- **No scale, misalignment, saturation or mounting lever arm.**
- **The `dt` defaults differ when a packet has no `pose_dt`:** physical assumes 2 ms and fast assumes 50 ms ([measurements.py:344](../../../src/sensor_sim/sensors/measurements.py#L344) vs [:446](../../../src/sensor_sim/sensors/measurements.py#L446)). The fake simulator omits `pose_dt`, so in fake-simulator runs (CPU tests) the fast acceleration is 625× too small. Isaac, including `make smoke`, always sets it.

## Classification table

Status uses the categories of spec §4.

| Sensor | Fast is… | Physical is… | Correct group today? | Status |
|---|---|---|---|---|
| RGB | Ideal sensor on GI render | Approximate camera model on the same render | Yes for S; no R or T difference | Existing, verified |
| Stereo | Ideal pair | Pair plus noise | Yes | Existing, verified |
| Polarization | Diffuse-Fresnel formula | Specular Mueller transport, ideal Stokes | **No: different physics** | Existing, verified mismatch |
| iToF | Ideal geometric phase | Noisy direct geometric model | Partly: both are geometric | Existing; "physical" overstated |
| Events | Ideal level crossing, 20 Hz | v2e pixel at 20 Hz | Yes for S; both approximate in T | Existing; T is out of spec for v2e |
| IMU | Ideal kinematics plus quantization | Kinematics plus noise | Quantization misplaced | Existing, verified |

## Plan

The plan keeps the existing stacks reproducible. Each change gets a new definition string, and any change to what a policy sees bumps `LAYOUT_VERSION`. Results under the old definitions stay valid for what they measured. Every new parameter goes into `configs/registry/` and passes `tests/test_registry.py`.

### Phase A: correct the labels and placements (low cost, no new physics)

| # | Change | Files | Test |
|---|---|---|---|
| A1 | Record R, S and T tiers for every method in a new `METHODS` table in methods.py. The registry and docs/sensors.md read from it. Rename the iToF physical description to "direct iToF approximation with tap noise" | [methods.py](../../../src/sensor_sim/sensors/methods.py), [sensors.md](../../sensors.md), `configs/registry/sensor_parameters.yaml` | Registry test checks that every definition has three tiers |
| A2 | Move IMU quantization from fast to physical, with a real LSB (for example the BMI088 datasheet: 16 bit over ±24 g). Fast becomes noise-free and unquantized | [methods.py:quantize](../../../src/sensor_sim/sensors/methods.py#L199), [measurements.py](../../../src/sensor_sim/sensors/measurements.py#L446), [stream.py:_live_imu](../../../src/sensor_sim/sensors/stream.py#L410) | Stationary IMU: fast reads exactly `(0, 0, 9.8)` in the world-up axis; physical noise matches the configured density within 5 % |
| A3 | Make `pose_dt` required. Raise when it is missing, and set it in [fake.py](../../../src/sensor_sim/sim/fake.py) | measurements.py, fake.py | Fake and Isaac packets give the same IMU for the same poses |
| A4 | Pass every v2e and IMU parameter explicitly from the registry (I-16) | [stream.py](../../../src/sensor_sim/sensors/stream.py#L393) | Readback lists each value |
| A5 | Give fast iToF the ideal amplitude: albedo × cos θ / d², noise-free. The two stacks then carry the same information | [measurements.py:fast_from_products](../../../src/sensor_sim/sensors/measurements.py#L396), [policy_inputs.py](../../../src/sensor_sim/sensors/policy_inputs.py#L84) | Fast and physical amplitude agree at high signal |
| A6 | Rename `disparity_mae` to `pair_difference_mae`. Add true disparity EPE from `disparity_from_depth` against SGM (OpenCV) | measurements.py, report code | Known-depth plane: EPE < 0.5 px clean |

### Phase B: one physical model per effect (decisions needed)

| # | Change | Files | Test |
|---|---|---|---|
| B1 | **Polarization materials, one assumption for both stacks.** Option (a), recommended: room dielectrics become `pplastic` with their albedo, roughness 0.3–0.5 and n = 1.5. Physical then has both diffuse and specular polarization, and fast keeps its diffuse formula as the approximation. Option (b): fast gets a per-pixel material mask and sets DoLP = 0 where the physical BSDF depolarizes. Option (a) changes RGB too and costs about 1 s per physical stack at 512 px, 32 spp (measured earlier with `_glossy_option`) | [backend.py:apply_material_overrides](../../../src/sensor_sim/sensors/mitsuba/backend.py#L159), `data/scenes/kitchen1/materials.json`, [polarization.py](../../../src/sensor_sim/sensors/polarization.py) | Controlled-plane scene: DoLP against Atkinson & Hancock at 0–80° view (diffuse, pplastic) and Fresnel (specular); AoLP rotates 90° between the two |
| B2 | Make the DoFP polarization sensor the physical default: four analyzer images, extinction ratio (assumed 300:1, to be verified on a datasheet), 2×2 mosaic, Poisson–Gaussian noise, bilinear demosaic, S0–S2 only | [analyzer.py](../../../src/sensor_sim/sensors/analyzer.py), measurements.py | Uniform polarized patch: recovered DoLP bias and σ match the analytic values; S3 is absent |
| B3 | Set one default path depth for all integrators (I-11), chosen by a convergence test | [backend.py:rgb_integrator](../../../src/sensor_sim/sensors/mitsuba/backend.py#L664), [scene_dict.py](../../../src/sensor_sim/sensors/mitsuba/scene_dict.py#L211), presets | S0 of the Stokes render matches RGB luminance within MC noise |

### Phase C: grounded physics where it is missing (engineering)

| # | Change | Cost and risk | Test |
|---|---|---|---|
| C1 | **Phasor iToF integrator.** A Mitsuba Python integrator with a point emitter at the lens. It accumulates `L·cos(2πfℓ/c)` and `L·sin(2πfℓ/c)` over path length ℓ. Depth 2 gives direct light with correct mixed pixels, shadows and BRDF; depth > 2 adds multipath. The taps follow analytically from the phasor for a sinusoidal code, then go through the existing tap noise. Alternative: [mitransient](https://github.com/diegoroyo/mitransient) `transient_path`, then correlate (slower and more memory) | One extra render per snapshot. Validate the custom integrator against mitransient | Corner scene: multipath depth bias matches transient correlation within 1 mm. At depth 2, matches VisionSIM on flat interiors |
| C2 | **Event temporal sampling.** Choose `event_subframes` per snapshot so the 95th-percentile flow between sub-frames stays at or below 1 px (flow from depth and poses), or subdivide ESIM-style until the maximum change in log I is below half the threshold. Feed v2e with `hdr=True` and log radiance | K extra renders per snapshot; measure K on recorded Push-T trajectories first | Against a 4096-sub-frame reference on 20 recorded steps: event count error and timestamp error fall as K grows. Report the K at which they plateau |
| C3 | **RGB exposure integral.** Average the same sub-frames as C2 over the exposure (VisionSIM's method), then add Bayer, demosaic and an sRGB curve in the physical camera, or call `emulate_rgb_from_sequence` | Shares C2's renders | Moving edge: blur width equals speed × exposure |
| C4 | **IMU at its own rate.** Return the mean, or the full sequence of 25 samples, over the control interval through a first-order low-pass at the datasheet ODR. Add scale factor, misalignment and saturation from a named datasheet. Optional: read the Isaac Lab `Imu` sensor as ground truth instead of double-differentiated FK | Cheap | Allan deviation of a 10 min stationary sim matches the configured density and random walk |
| C5 | **Make fast actually fast.** Add a render tier to the fast stack: direct-only (`max_depth 2`) at low spp with denoise, or Isaac RTX raster. This is a new R tier, not a replacement for today's fast stack | New stack name | Cost per frame, and PSNR against the 1024 spp reference |

### Order and what it invalidates

1. **Phase A first.** A2, A3 and A5 change policy inputs for IMU and iToF, so bump `LAYOUT_VERSION` once for all three. Other sensors keep their demos and checkpoints. Estimated effort: 1–2 days.
2. **Then decide B1, and run B2–B3.** These change polarization and, under option (a), every RGB-family film. Recollect demos after them.
3. **Phase C next, starting with C2.** The physical event result is the claim most at risk: [D09](meeting-answers.md) asks why events help. Then C1, because the multipath claim is otherwise unsupported. C3–C5 come last.

Each item ends with a short validation, as spec §4 and §11.3 ask, before any training run uses it.

## Decisions

Asked here on 2026-12-18 and answered the same day:

1. **Polarization materials (B1):** option (a). Matte room surfaces become `pplastic`.
2. **Renaming:** keep `physical`; rename `fast` to `approximate`. Done in Phase A.
3. **Target hardware:** one named part per sensor, as recommended: Bosch BMI088 (IMU, applied), Intel RealSense D405 (RGB and stereo; no EMVA data, so noise stays assumed), Sony IMX250MZR (polarization, for B2), onsemi AF0130 (iToF, for Phase B), v2e defaults (events, assumed). Values in [hardware.py](../../../../sensor_sim-sensor-method-audit/src/sensor_sim/sensors/hardware.py) and the [report](/mnt/hologram/projects/sensor-sim/results/visionsim-rl-fidelity/experiment/meeting-2026-12-17/sensor-fixes/sensor-fixes-report.md#parts).
4. **Phase C budget:** approved. Events and iToF may each add at least one render per snapshot.

5. **Saturated gripper in iToF** (asked with Phase B): take the recommended action after a web search. Done: invalid pixels, all taps 0, as the [Azure Kinect](https://learn.microsoft.com/ro-ro/azure/kinect-dk/depth-camera) reports saturated IR. HDR is not modelled because the AF0130's HDR details are not public.
6. **OpenCV for the disparity check:** added (`opencv-python-headless` 5.1.0.95 in `uv.lock`).
7. **Polarization frame averaging** (asked with Phase C): no temporal averaging. Each film pixel averages the real IMX250MZR pixels behind it instead (C3).
8. **Lights under `pplastic`:** not recalibrated (measured −6 %, 0 %, +24 % on the three calibration views; no new clipping).
9. **Arm material:** `pplastic`, like the room (painted dielectric; no Panda finish data found).
10. **iToF frequency:** 100 + 120 MHz, the AF0130's dual-frequency mode, unwrapped over 7.49 m (C1).
11. **Dark-pixel events:** the recommended option, a higher log floor. `EVENT_LOG_FLOOR` rose from 1e-4 to 3e-3, the render's measured noise floor, scaled with the scene's light (`dim`: × 0.005). Measured on 20 kitchen1 steps at 256 sub-frames: dark-pixel share 86 % → 10 %, growth from 16 to 256 sub-frames 2.66× → 1.19×, lit-pixel events unchanged. Intensity-dependent bandwidth was not chosen, because it is a detector effect and the approximate stack has none. Accepting was not chosen, because those events carry no scene change.
12. **Gyroscope noise:** keep VisionSIM's convention, 0.17 °/s rms against the data sheet's 0.1 °/s.

## Before closing the audit

Measured on 2026-12-18 unless marked:

- **Not yet run:** `make smoke` (Isaac Sim, 80 steps in kitchen1) on the branch, for Phases B and C. The GPU was held by two other jobs at the time.
- **Merge mechanics:** main's checkout holds work from after the 09:12 base (6 tracked files, new ACT scripts). Committed on top of `73ea2bf`, it merges with the branch without conflicts (`git merge-tree` simulation; nothing in main was changed). Committed on `041a932` instead, it gives 17 conflicts.
- **Data:** main is at layout 5, the branch at 8. `require_layout` refuses other layouts in training and evaluation, so the merge retires main's current demos and checkpoints (357 layout-5 and 29 layout-7 records in `act18` and `rq1-p1-20261216`). Merge between experiment waves.
- **Running jobs:** do not merge while jobs run from main's checkout; many sensor modules are imported inside functions.
- **Assumed, not blockers:** iToF emitter 10 mm beside the lens, RGB exposure 10 ms, typical data-sheet values as 1σ, arm roughness 0.4 and index 1.5. They are recorded in the registry as assumptions.
- **After layout-8 demos exist:** disparity EPE on recorded views, and the policy results.

## Checked after the audit (2026-12-18)

- **The D405 is passive.** Intel's product page and data sheet list no IR projector; its imagers have an IR-cut filter, baseline 18 mm. Two renders through the camera model are the right raw input. The imager part was not checked.
- **DoFP cameras cannot measure S3.** The IMX250MZR has 0°, 45°, 90° and 135° linear analyzers, so it measures S0–S2. Full-Stokes cameras need retarders or metasurfaces (Rubin et al., Science 2019, arXiv 1803.03384). S3 was dropped.
- **`pplastic` against Baek et al. 2018** ([author PDF](https://vclab.kaist.ac.kr/siggraphasia2018p2/polarization_author.pdf); [pplastic.cpp](../../../third_party/mitsuba3/src/bsdfs/pplastic.cpp) read in full). The structure matches: specular D·G/(4 cos θi) times the Fresnel reflection Mueller matrix at the half-vector angle (Baek eq. 5), and diffuse as Fresnel transmission in, depolarizer, Fresnel transmission out, times cos θo/π (eq. 2). Differences: Mitsuba defaults to Beckmann where Baek uses GGX (set `distribution: ggx`); one scalar η where Baek fits one per colour channel; the specular weight is fixed at 1 where Baek fits ks; Mitsuba's documentation calls the model "not energy conserving". Good enough for B1 with GGX; not a fitted material.

## Not verified here
- The Mitsuba documentation for the `stokes` integrator's S1/S2 reference axis was read only in summary. Our fast stack's signs were checked earlier against `pplastic` (0.094 vs 0.096 DoLP at 60°, [sensors.md issue 1](../../sensors.md#open-issues-not-changed)).
- EVIS (arXiv 2607.08098) is a recent preprint. Code availability was not checked.

Commands run for the original audit: source reading of the files linked above, and one IMU check (script in the session scratchpad; it calls `emulate_imu` with all noise set to 0 and `methods.ideal_imu`, on three synthetic trajectories). Phase A checks are listed in the status section.
