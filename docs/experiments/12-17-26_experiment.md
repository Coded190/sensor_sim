# VisionSim-RL: Simulation Fidelity, Computational Efficiency, and Robot Policy Performance

## 1. Project Context

We are developing VisionSim-RL, a modular simulation framework connecting
robot learning environments, physically based sensor simulation, and robot
policies.

The existing project incorporates some combination of:

- NVIDIA Isaac Sim and Isaac Lab for robot physics and interaction.
- Mitsuba 3 for physically based and polarized rendering.
- VisionSIM for computational sensor simulation.
- Blender and Infinigen for scene generation.
- ACT, Diffusion Policy, and SmolVLA for robot policy evaluation.
- A Kitchen 1 environment containing a Push-T manipulation task.

The current sensor modalities include:

1. RGB
2. Stereo
3. Polarization
4. Indirect Time-of-Flight (iToF)
5. Event camera
6. IMU

Verify all of these against the actual repository before proceeding.
Some implementations may have changed since the previous experiments.

This work is intended to support a robotics research publication,
including our ongoing RSS 2027 research efforts.

## 2. Primary Research Objective

We want to understand which physical effects are necessary for successful
robot learning and how to automatically select simulation configurations
that balance physical fidelity, computational cost, and downstream robot
policy performance.

Our existing distinction between "fast" and "physical" sensor simulation
is insufficient.

For example, the current RGB and stereo implementations may only differ
in their noise models while sharing the same underlying rendering process.
This would explain their similar computational costs.

We want to transition toward a configurable simulation framework where
individual physical effects can be enabled, disabled, approximated, or
adjusted independently whenever technically feasible.

The eventual goal is to develop an algorithm that automatically selects
appropriate rendering and sensor parameters given:

- Scene geometry.
- Material properties.
- Lighting conditions.
- Robot task.
- Robot policy.
- Sensor modalities.
- Computational resources.
- Observation frequency requirements.
- Desired task performance.

The algorithm controlling simulation parameters is separate from the
robot policy controlling robot actions.

## 3. Proposed Research Questions

Use the following as working research questions. Refine them based on
repository findings and relevant literature.

RQ1: Physical Fidelity

Which rendering and sensor-modeling effects significantly influence
downstream robot policy performance, and under what scene and task
conditions?

RQ2: Computational Efficiency

What is the Pareto frontier between simulation fidelity, computational
cost, and downstream robot policy performance?

RQ3: Automatic Configuration

Can we automatically select simulation parameters that minimize
computational cost while maintaining a target level of robot policy
performance?

RQ4: Generalization

How well do simulation configurations optimized for one scene, task,
sensor combination, or robot policy transfer to different conditions?

RQ5: Practical Utility

Under realistic hardware constraints, when does the additional
computational cost of physically based sensor simulation become justified
by improvements in robot learning or task performance?

These questions are provisional. Identify overlaps and recommend a
smaller, coherent set suitable for a research paper.

---

# 4. General Agent Instructions

Begin by inspecting the existing repository, documentation, experiment
artifacts, configuration files, and available hardware.

Do not assume that previous implementation descriptions are accurate.

Do not immediately rewrite the existing simulation framework.

Preserve working implementations, existing experiment results, and
previously validated functionality.

Reuse existing abstractions and experimental infrastructure where
possible.

Develop a detailed implementation plan based on the actual repository
before making substantial architectural changes.

Proceed autonomously through the stages below when feasible.

For each stage:

1. Inspect the existing implementation.
2. Identify missing functionality and problems.
3. Propose an implementation approach.
4. Implement the necessary changes.
5. Execute appropriate validation tests.
6. Document results and limitations.
7. Record remaining work.

Maintain a distinction between:

- Existing and verified functionality.
- Existing but unverified functionality.
- Newly implemented functionality.
- Proposed functionality.
- Unsupported functionality.
- Experimental or approximate functionality.

Never report estimated performance as measured performance.

Never claim that a physical effect is simulated without verifying the
underlying implementation.

Document units, coordinate systems, timing assumptions, hardware,
software versions, and experimental configurations.

Use small validation experiments before launching expensive training or
rendering sweeps.

Avoid modifying unrelated project components.

---

# STAGE 0 — Repository Audit and Experimental Baseline

Priority: Critical

## Objective

Establish an accurate understanding of the current system before
extending it.

## Tasks

### 0.1 Inspect the repository

Identify:

- Main simulation entry points.
- Isaac Sim and Isaac Lab integration.
- Mitsuba rendering implementation.
- VisionSIM integration.
- Blender and Infinigen integration.
- Scene conversion and synchronization.
- Robot state synchronization.
- Camera calibration and coordinate transformations.
- Sensor model implementations.
- Policy training and inference implementations.
- Expert demonstration generation.
- Dataset collection.
- Profiling infrastructure.
- Evaluation scripts.
- Existing reports and experiment results.
- Configuration management.
- Available tests.

Create an architecture diagram or equivalent dependency description
showing the complete path from simulation state to sensor measurement,
policy inference, robot action, and subsequent simulation state.

### 0.2 Audit the existing sensor implementations

For every modality, document:

- Input data.
- Rendering backend.
- Physical model.
- Mathematical operations.
- Intermediate representations.
- Output tensors.
- Tensor dimensions.
- Units.
- Normalization.
- Temporal dependencies.
- Noise model.
- Configurable parameters.
- Current default values.
- Current approximations.
- Known limitations.
- Relevant source files and functions.

Specifically determine whether each sensor is generated through an
independent physical forward model, a shared rendering pass, a geometric
approximation, or a postprocessing operation.

Identify whether VisionSIM is actually invoked for each modality.

Identify whether multiple modalities share intermediate buffers or
rendered measurements.

### 0.3 Audit fast versus physical implementations

Create a table with the following columns:

| Modality |
| Fast implementation |
| Physical implementation |
| Shared operations |
| Physical effects added |
| Physical effects omitted |
| Rendering backend |
| Expected cost difference |
| Measured cost difference |
| Source references |
| Validation status |

Investigate why some fast and physical implementations currently have
similar runtimes.

Verify the actual differences in the code.

### 0.4 Establish a reproducible baseline

Record:

- Repository commit.
- Operating system.
- GPU model and count.
- Available GPU memory.
- CPU model and thread count.
- CUDA and driver versions.
- Isaac Sim version.
- Isaac Lab version.
- Mitsuba and Dr.Jit versions.
- Blender version.
- Python environment.
- Sensor resolution.
- Rendering configuration.
- Robot configuration.
- Scene configuration.
- Policy configuration.
- Random seeds.

Preserve the existing Kitchen 1 Push-T setup as the initial development
baseline.

## Deliverables

- Repository audit report.
- System architecture diagram.
- Sensor implementation audit.
- Fast versus physical comparison table.
- Reproducible baseline configuration.
- List of verified issues and implementation gaps.

## Acceptance criteria

Every existing sensor and major pipeline component can be traced to its
implementation.

The baseline experiment can be reproduced, or its exact blockers are
documented.

---

# STAGE 1 — Comprehensive Rendering Parameter Space

Priority: Highest

## Objective

Identify the configurable rendering parameters that may influence
physical fidelity, computational efficiency, and downstream policy
performance.

This is the most important deliverable for the next research meeting.

Start with the rendering backends currently available in the repository.
Also investigate relevant capabilities of other candidate backends.

Potential backends include:

- Mitsuba 3.
- Isaac Sim native rendering.
- Blender Cycles.
- Blender EEVEE.
- Existing VisionSIM rendering backends.

Do not assume these backends expose equivalent controls.

## 1.1 Rendering methods

Investigate available implementations of:

- Rasterization.
- Ray tracing.
- Path tracing.
- Hybrid rendering.
- Direct illumination rendering.
- Spectral rendering.
- Polarized rendering.

Document how each backend implements its rendering method.

## 1.2 Light transport parameters

Investigate:

- Maximum path depth.
- Number of light bounces.
- Direct illumination.
- Indirect illumination.
- Global illumination.
- Russian roulette depth.
- Multiple importance sampling.
- Shadow rays.
- Secondary reflections.
- Refraction.
- Transmission.
- Caustics.
- Volumetric scattering.
- Subsurface scattering.
- Interreflection.
- Multipath effects.
- Light source sampling.

## 1.3 Sampling and image generation

Investigate:

- Samples per pixel.
- Adaptive sampling.
- Sampling strategy.
- Pixel reconstruction filters.
- Image resolution.
- Supersampling.
- Anti-aliasing.
- Denoising.
- Temporal accumulation.
- Render precision.
- Wavelength sampling.
- Spectral versus RGB transport.
- Polarized versus unpolarized transport.

## 1.4 Material and geometry parameters

Investigate:

- BRDF and BSDF selection.
- Diffuse reflectance.
- Specular reflectance.
- Surface roughness.
- Metallic properties.
- Real and complex refractive indices.
- Dielectric materials.
- Conductors.
- Depolarizing materials.
- Polarization-preserving materials.
- Texture resolution.
- Normal maps.
- Displacement maps.
- Mesh complexity.
- Geometry simplification.
- Material simplification.

Separate modifications to the actual simulated scene from approximations
used to render the same scene.

Changing an object's physical material may change the experimental task
or observation distribution and must be identified as a separate factor.

## 1.5 Lighting parameters

Investigate:

- Number of light sources.
- Light source type.
- Light intensity.
- Light spectrum.
- Light direction.
- Environment maps.
- Environment map resolution.
- Soft and hard shadows.
- Ambient illumination.
- Ambient occlusion.
- Dynamic lighting.
- Indirect lighting approximations.

## 1.6 Camera and optical parameters

Investigate:

- Focal length.
- Field of view.
- Aperture.
- Exposure.
- Depth of field.
- Motion blur.
- Lens distortion.
- Vignetting.
- Rolling shutter.
- Global shutter.
- Optical blur.
- Sensor response.

## 1.7 Create a rendering parameter registry

For every identified parameter, record:

- Unique identifier.
- Human-readable name.
- Description.
- Physical meaning.
- Parameter category.
- Supported rendering backends.
- Current implementation status.
- Source file and function.
- Data type.
- Units.
- Default value.
- Supported range.
- Candidate experimental values.
- Whether the parameter is tunable at runtime.
- Whether it requires scene rebuilding.
- Whether it requires renderer reinitialization.
- Dependencies.
- Incompatible settings.
- Affected sensor modalities.
- Expected computational impact.
- Expected physical impact.
- Expected downstream task relevance.
- Validation method.
- Supporting documentation or literature.

Classify parameters correctly as:

- Continuous.
- Integer-valued.
- Ordinal.
- Categorical.
- Binary.

For example, samples per pixel and maximum bounce count are integer-valued
parameters, while rendering backend selection is categorical.

Separate the complete inventory from a smaller recommended search space.

Do not expose parameters as functional if they are only placeholders.

## Deliverables

- Comprehensive rendering parameter table in CSV or spreadsheet format.
- Human-readable rendering parameter documentation.
- Machine-readable parameter registry in YAML or JSON.
- Backend capability matrix.
- Recommended initial parameter subset.
- Dependency and compatibility documentation.
- Estimated search space size.

## Acceptance criteria

We can answer:

1. What rendering parameters exist?
2. Which parameters are currently configurable?
3. Which backend supports each parameter?
4. Which physical effects does each parameter control?
5. Which parameters are worth investigating first?
6. What engineering work is required to expose missing controls?

---

# STAGE 2 — Comprehensive Sensor Parameter Space

Priority: Highest

## Objective

Develop a corresponding parameter registry for each sensor modality.

Distinguish renderer-level physical effects from sensor-level physical
effects.

Investigate the following candidate parameters. Verify whether each is
supported, meaningful, and independently configurable.

## 2.1 RGB

- Exposure time.
- Sensor gain.
- Photon shot noise.
- Read noise.
- Dark current.
- Gaussian noise.
- Quantization.
- Bit depth.
- Dynamic range.
- Saturation.
- Color response.
- White balance.
- Gamma correction.
- Tone mapping.
- Bayer filtering.
- Demosaicing.
- Optical distortion.
- Motion blur.
- Rolling shutter.
- Temporal noise.

## 2.2 Stereo

- Stereo baseline.
- Camera intrinsics.
- Relative camera extrinsics.
- Left and right exposure.
- Independent sensor noise.
- Correlated sensor noise.
- Rectification.
- Calibration errors.
- Occlusion.
- Disparity resolution.
- Stereo matching algorithm.
- Subpixel accuracy.
- Correspondence uncertainty.
- Temporal synchronization.

Verify that stereo images are rendered from distinct camera viewpoints.

Clearly separate rendered stereo pairs, ground-truth disparity, and
disparity estimated through stereo matching.

## 2.3 Polarization

- Polarized light transport.
- Number of polarized light bounces.
- Material polarization behavior.
- Fresnel effects.
- Surface roughness.
- Refractive index.
- Depolarization.
- Stokes vector generation.
- Polarizer orientation.
- Analyzer angles.
- Polarizer extinction ratio.
- Micro-polarizer sampling.
- Polarization sensor noise.
- Wavelength dependence.
- Polarization demosaicing.
- DoLP computation.
- AoLP computation.
- Low-intensity validity thresholds.

Investigate physical polarized path tracing versus approximate
polarization generation methods.

Verify whether the existing materials produce meaningful polarization
measurements.

## 2.4 Indirect Time-of-Flight

- Modulation frequency.
- Multiple modulation frequencies.
- Integration time.
- Phase offsets.
- Number of correlation samples.
- Active illumination power.
- Ambient illumination.
- Amplitude.
- Phase noise.
- Photon shot noise.
- Multipath interference.
- Phase wrapping.
- Unambiguous range.
- Reflectance dependence.
- Flying pixels.
- Mixed pixels.
- Saturation.
- Depth reconstruction.
- Calibration errors.

Distinguish geometric depth-to-phase conversion from physically simulated
active illumination and light transport.

## 2.5 Event Camera

- Positive contrast threshold.
- Negative contrast threshold.
- Threshold variation.
- Log intensity response.
- Temporal sampling rate.
- Timestamp resolution.
- Refractory period.
- Background activity.
- Sensor noise.
- Event latency.
- Intensity interpolation.
- Motion interpolation.
- Event accumulation window.
- Event representation.
- Event voxelization.
- Polarity handling.

Distinguish frame differencing approximations from asynchronous event
generation.

Determine whether the underlying temporal sampling is sufficient to
capture motion between policy observations.

## 2.6 IMU

- Accelerometer sampling frequency.
- Gyroscope sampling frequency.
- Accelerometer noise density.
- Gyroscope noise density.
- Constant bias.
- Bias random walk.
- Scale factor errors.
- Axis misalignment.
- Quantization.
- Saturation.
- Gravity compensation.
- Sensor mounting transform.
- Timestamp uncertainty.
- Integration method.
- Finite-difference approximation.
- Filtering.

Verify the coordinate system and specific-force conventions.

## 2.7 Shared temporal parameters

- Physics frequency.
- Robot control frequency.
- Policy inference frequency.
- Sensor acquisition frequency.
- Observation delivery frequency.
- Exposure interval.
- Measurement latency.
- Synchronization method.
- Asynchronous versus synchronous operation.
- Measurement age.
- Observation buffering.
- Dropped measurements.

## Deliverables

- Comprehensive sensor parameter registry.
- Separate parameter tables for all six modalities.
- Sensor physics and approximation comparison.
- Rendering-to-sensor dependency matrix.
- Supported versus unsupported capability matrix.
- Recommended initial search space.
- List of missing physical effects.

## Acceptance criteria

Every sensor has a documented forward model, configurable parameter
inventory, physical interpretation, and validation strategy.

---

# STAGE 3 — Profiling Audit and Runtime Correction

Priority: High

## Objective

Determine where computational time is actually spent and produce
trustworthy end-to-end profiling results.

## 3.1 Investigate scene update and resize

The existing profiling report contains a stage called "scene update /
resize" that appears unexpectedly expensive.

Determine:

- What operations are included.
- Whether resizing refers to images, buffers, tensors, scene objects,
  geometry, or another operation.
- Whether geometry is being reconstructed unnecessarily.
- Whether acceleration structures are being rebuilt.
- Whether buffers are repeatedly allocated.
- Whether scene data is being transferred between CPU and GPU.
- Whether unchanged objects are being updated.
- Whether synchronization waits are included in this stage.

Separate unrelated operations into individual profiling categories.

Do not optimize this stage until its behavior has been verified.

## 3.2 Implement detailed profiling

Where applicable, measure:

1. Physics stepping.
2. Robot state extraction.
3. Scene state extraction.
4. Coordinate transformations.
5. Scene updates.
6. Geometry updates.
7. Acceleration structure updates.
8. Camera updates.
9. Buffer allocation.
10. Image or tensor resizing.
11. Rendering.
12. Denoising.
13. GPU readback.
14. CPU-GPU transfers.
15. Sensor forward models.
16. Sensor postprocessing.
17. Tensor conversion.
18. Observation assembly.
19. Policy encoding.
20. Policy inference.
21. Action decoding.
22. Action execution.
23. File I/O.
24. End-to-end observation delivery.

Document which operations execute concurrently.

Measure GPU execution correctly using appropriate timing events,
synchronization, or backend-specific profiling tools.

Avoid accidentally attributing asynchronous GPU work to unrelated CPU
operations.

Use separate profiling runs when instrumentation introduces significant
overhead.

## 3.3 Benchmark configurations

Measure at minimum:

- RGB alone.
- Each additional individual modality.
- RGB plus each additional modality.
- All six modalities together where supported.
- Current fast configurations.
- Current physical configurations.
- File-based communication.
- Direct or in-memory communication where available.

For each configuration, report:

- Mean latency.
- Median latency.
- P95 latency.
- P99 latency when sample count is sufficient.
- Standard deviation.
- Throughput.
- GPU utilization.
- Peak GPU memory.
- CPU utilization.
- CPU memory.
- Number of samples.
- Warm-up procedure.

Use one workstation as the initial benchmarking platform.

Document whether rendering and policy inference share the same GPU.

Distinguish initialization, compilation, warm-up, steady-state latency,
and sustained throughput.

Explain why individual stage times may not sum to total wall-clock time.

## 3.4 Investigate optimization opportunities

After establishing accurate profiling, investigate:

- Persistent scenes.
- Incremental transform updates.
- Buffer reuse.
- Avoiding redundant allocations.
- Avoiding unnecessary image resizing.
- GPU-resident tensor exchange.
- Direct API communication.
- Shared rendering passes.
- Cached intermediate representations.
- Parallel sensor processing.
- Batched environments.
- Asynchronous execution.
- Reduced synchronization overhead.
- Disabling unnecessary differentiation.

Validate numerical and functional equivalence after each optimization.

## Deliverables

- Corrected profiling implementation.
- Detailed stage latency tables.
- Sequential versus concurrent execution diagram.
- Per-modality profiling results.
- Resource utilization report.
- Explanation of scene update and resize.
- Prioritized optimization recommendations.
- Before-and-after results for implemented optimizations.

---

# STAGE 4 — Isaac Sim Native RGB Comparison

Priority: High

## Objective

Establish a native rendering baseline for comparison against the external
Mitsuba sensing pipeline.

## Tasks

Investigate Isaac Sim's actual native rendering configuration, including
available rendering modes and their physical approximations.

Render the same Kitchen 1 scene using:

1. Isaac Sim native rendering.
2. Existing Mitsuba RGB rendering.
3. Higher-fidelity Mitsuba rendering where feasible.
4. Additional supported rendering backends if already integrated.

Match as closely as possible:

- Scene geometry.
- Object transforms.
- Robot joint positions.
- Camera extrinsics.
- Camera intrinsics.
- Image resolution.
- Materials.
- Lighting.
- Exposure.
- Color space.
- Tone mapping.

Record all unavoidable differences.

Verify spatial correspondence using known scene landmarks, depth,
segmentation, or projected geometry where available.

Compare:

- Side-by-side RGB images.
- Difference visualizations.
- Rendering latency.
- End-to-end observation latency.
- Throughput.
- GPU utilization.
- GPU memory.
- Image statistics.

Calculate PSNR, SSIM, and optionally LPIPS when the images are sufficiently
aligned and photometrically comparable.

Do not interpret these metrics as absolute physical accuracy when neither
renderer provides independently validated ground truth.

Measure native rendering separately from physics stepping and observation
delivery wherever possible.

## Deliverables

- Native Isaac Sim RGB benchmark.
- Matched-scene image comparison.
- Rendering configuration comparison.
- Runtime comparison table.
- Visual difference report.
- Documented scene correspondence limitations.

---

# STAGE 5 — Validate the Existing Robot Task and Sensors

Priority: High

## Objective

Ensure that existing downstream performance measurements are meaningful
before conducting large-scale experiments.

## 5.1 Expert policy validation

Verify that the expert or demonstration-generation policy can reliably
complete the Push-T task.

Inspect:

- Initial robot poses.
- Object pose randomization.
- Target pose randomization.
- Demonstration trajectory diversity.
- Contact behavior.
- Action diversity.
- Success conditions.
- Termination conditions.
- Failure conditions.
- Robot control limits.

The previous demonstration set may have contained excessive straight-line
pushing behavior.

Ensure the demonstrations require meaningful feedback and contain diverse
solutions.

Evaluate the expert across multiple seeds and report success rate,
completion time, and failure cases.

Document the achievable performance ceiling for the current task.

## 5.2 Polarization validation

The previous scene may have used depolarizing materials that produced
little or no polarization information.

Investigate:

- Material assignments.
- Polarized BSDF support.
- Surface roughness.
- Refractive indices.
- Lighting.
- Camera viewing angles.
- Stokes channel validity.
- DoLP and AoLP distributions.
- Invalid and low-intensity regions.

Create controlled scenes with known polarization behavior.

Verify that the output responds correctly to changes in material,
viewing angle, and illumination.

Avoid selecting unrealistic materials solely to improve policy results.

## 5.3 Event camera validation

Previous experiments suggested that event observations substantially
improved Push-T performance.

Investigate why this occurs given the relatively low policy observation
frequency.

Check:

- Underlying event simulation frequency.
- Event accumulation windows.
- Motion between observations.
- Event generation implementation.
- Event thresholding.
- Temporal alignment.
- Event representation.
- Noise.
- Data leakage.
- Future-frame usage.
- Ground-truth state leakage.
- Differences in model input capacity.
- Differences in training and evaluation conditions.

Perform controlled comparisons where feasible:

- RGB only.
- RGB plus previous RGB frames.
- RGB plus frame differences.
- RGB plus events.
- RGB plus temporally shuffled events.
- RGB plus zeroed event channels.

Determine whether the benefit is attributable to event-specific
information, temporal context, increased model capacity, or an artifact.

## 5.4 Validate remaining sensors

Stereo:

- Verify independent viewpoints.
- Verify disparity geometry.
- Verify occlusions.

iToF:

- Verify phase and depth relationships.
- Verify phase wrapping.
- Verify amplitude and noise behavior.

IMU:

- Verify stationary behavior.
- Verify gravity convention.
- Verify known translations and rotations.

RGB:

- Verify color processing.
- Verify noise statistics.
- Verify exposure response.

## 5.5 Policy evaluation fairness

Verify consistent:

- Training data.
- Training budgets.
- Initial conditions.
- Evaluation seeds.
- Action spaces.
- Observation history.
- Model capacity where feasible.
- Dataset splits.
- Normalization.
- Success criteria.

Document differences that cannot be controlled.

## Deliverables

- Expert validation report.
- Sensor correctness report.
- Polarization material audit.
- Event camera investigation.
- Controlled ablation results where feasible.
- Corrected experimental baseline.
- Representative success and failure videos.

---

# STAGE 6 — Training Cost and Practical Feasibility

Priority: High

## Objective

Translate rendering throughput into realistic data collection, training,
and evaluation time estimates.

## 6.1 Verify timing configuration

The previously discussed configuration was approximately:

- Physics frequency: 500 Hz.
- Physics steps per robot action: 25.
- Action duration: 50 ms.
- Robot control frequency: 20 Hz.
- Action chunk size: 8.
- Observation interval: 400 ms.
- Policy observation frequency: 2.5 Hz.
- Approximate ACT sensing budget: 390 ms.

Verify every value against the implementation.

The meeting referred to approximately 2 Hz, but the above values imply
2.5 Hz.

Determine whether observation generation and policy inference are
sequential, overlapping, or pipelined.

Distinguish simulated time from wall-clock time.

Do not assume the simulation must execute in real time during offline
training.

## 6.2 Estimate total rendering requirements

For ACT, Diffusion Policy, and SmolVLA, determine:

- Number of demonstrations.
- Average episode length.
- Number of observations per episode.
- Number of cameras.
- Number of unique rendered observations.
- Number of training iterations.
- Batch size.
- Number of epochs.
- Dataset reuse.
- Evaluation rollout requirements.
- Approximate convergence requirements.

Use existing experiment logs or published references.

Clearly separate measured values from assumed values.

Training iterations are not necessarily equivalent to unique rendered
frames.

Account for offline dataset reuse, online data generation, reinforcement
learning, and evaluation separately.

## 6.3 Develop a cost estimation tool

Implement a configurable calculator that accepts:

- Number of episodes.
- Episode duration.
- Observation frequency.
- Number of environments.
- Number of cameras.
- Sensor configuration.
- Rendering throughput.
- Policy inference latency.
- Training throughput.
- Available hardware.
- Parallelization efficiency.
- Evaluation requirements.

Produce:

- Total unique observations.
- Total rendering time.
- Total data collection time.
- Total training time.
- Total evaluation time.
- Total wall-clock time.
- GPU-hours.
- Estimated storage requirements.
- Real-time factor.
- Observation deadline miss rate where applicable.

Evaluate representative rendering rates:

- 1 Hz.
- 2 Hz.
- 2.5 Hz.
- 5 Hz.
- 10 Hz.
- 20 Hz.
- 30 Hz.
- 50 Hz.
- 100 Hz.

Use measured aggregate throughput when calculating parallel performance.
Do not assume linear scaling.

## Deliverables

- Reproducible training cost calculator.
- Per-policy observation requirement table.
- Rendering throughput versus training time chart.
- Hardware feasibility report.
- Recommended computational budgets.
- Explanation of realistic observation frequency requirements.

---

# STAGE 7 — Optimization and Learning Method Investigation

Priority: High for planning
Priority: Later for full implementation

## Objective

Identify methods for automatically selecting rendering and sensor
parameters.

Do not begin by implementing a complex reinforcement learning system.

First characterize the parameter space, objective functions, constraints,
evaluation cost, and available training data.

## 7.1 Formalize the optimization problem

Define:

x = rendering and sensor configuration
c = scene, task, sensor, policy, and hardware context
P(x,c) = downstream policy performance
C(x,c) = computational cost
F(x,c) = measurement fidelity
L(x,c) = observation latency

Investigate formulations such as:

Minimize C(x,c)

Subject to:

P(x,c) >= P_reference(c) - epsilon
L(x,c) <= observation_budget
F(x,c) >= minimum_required_fidelity

Also investigate multi-objective optimization:

- Maximize downstream task performance.
- Minimize rendering cost.
- Minimize latency.
- Preserve measurement fidelity.

Treat fidelity constraints as modality-specific where appropriate.

Investigate how to account for uncertainty in task success measurements.

## 7.2 Investigate candidate algorithms

Compare:

1. Manual parameter presets.
2. Random search.
3. Grid search.
4. Latin hypercube or Sobol sampling.
5. Coordinate descent.
6. Sensitivity analysis.
7. Bayesian optimization.
8. Multi-objective Bayesian optimization.
9. Evolutionary optimization, including NSGA-II.
10. Successive halving and Hyperband.
11. Contextual bandits.
12. Reinforcement learning.
13. Learned surrogate models.
14. Amortized configuration prediction.

For each method document:

- Supported parameter types.
- Compatibility with conditional parameters.
- Sample efficiency.
- Handling of noisy measurements.
- Multi-objective support.
- Computational overhead.
- Parallelization support.
- Ability to generalize across contexts.
- Available open-source implementations.
- Implementation difficulty.
- Relevant research papers.

Distinguish static configuration selection from dynamic configuration
selection during an episode.

If the decision is made once per scene or task, determine whether a
contextual bandit or Bayesian optimizer is more appropriate than RL.

If configuration changes influence future observations and robot actions,
investigate sequential optimization and RL.

## 7.3 Recommend an initial approach

Consider the following progression:

Phase A:
- Parameter inventory.
- Controlled one-at-a-time ablations.
- Small space-filling parameter samples.
- Sensitivity analysis.
- Random search baseline.

Phase B:
- Multi-objective Bayesian optimization.
- Pareto frontier estimation.
- Comparison against manual configurations.

Phase C:
- Train surrogate models using accumulated results.
- Predict computational cost and performance.
- Evaluate context-conditioned parameter selection.

Phase D:
- Investigate dynamic or learned configuration policies if justified
  by previous results.

Do not commit to this progression without evaluating alternatives.

## 7.4 Literature investigation

Search recent and foundational literature related to:

- Adaptive rendering.
- Task-aware rendering.
- Perception-aware rendering.
- Simulation fidelity optimization.
- Sensor simulation for robotics.
- Sim-to-real transfer.
- Automated domain randomization.
- Simulator parameter optimization.
- Multi-fidelity optimization.
- Robot policy learning with realistic sensors.
- Learned rendering configuration.
- Computational imaging co-design.

Prioritize primary papers, official repositories, and reproducible
implementations.

Identify existing work that may already solve portions of our proposed
research problem.

Document the closest competing methods, their limitations, and the
remaining research gap.

## Deliverables

- Mathematical problem formulation.
- Optimization method comparison table.
- Literature review with citations.
- Recommended baseline optimization algorithm.
- Recommended advanced algorithm.
- Estimated evaluation budget.
- Proposed implementation architecture.
- Research novelty and overlap assessment.

---

# STAGE 8 — Robot Policy Survey

Priority: High for survey
Priority: Low for additional model training

## Objective

Determine whether newer or more efficient robot policies should replace
or supplement our current baselines.

Retain ACT, Diffusion Policy, and SmolVLA initially.

Survey recent work from:

- RSS.
- CoRL.
- ICRA.
- IROS.
- NeurIPS.
- ICML.
- ICLR.
- Relevant computer vision conferences.
- Recent open-source robotics releases.

Investigate:

- Efficient imitation learning policies.
- Diffusion-based policies.
- Flow-matching policies.
- Vision-language-action models.
- World action models.
- Multimodal robot policies.
- Policies supporting non-RGB observations.
- Lightweight policies suitable for repeated experiments.

Include relevant candidates such as OpenPI models where publicly
available, along with newer alternatives discovered during the survey.

Verify model names, release dates, weight availability, and licensing
using primary sources.

Do not assume that a recently announced model is publicly usable.

Create a table containing:

- Model name.
- Publication year.
- Paper.
- Official repository.
- Architecture.
- Parameter count.
- Input modalities.
- Action representation.
- Observation history.
- Action chunk size.
- Supported embodiments.
- Pretrained weights.
- Training code availability.
- License.
- Inference latency.
- Hardware used for reported latency.
- GPU memory requirements.
- Fine-tuning requirements.
- Support for custom sensor encoders.
- Compatibility with our pipeline.
- Integration difficulty.

Clearly distinguish published latency from locally measured latency.

Recommend:

1. A lightweight baseline for large-scale parameter evaluation.
2. A representative modern robot policy.
3. A pretrained model for exploratory zero-shot evaluation.

Do not perform extensive training with new models during this stage.

## Deliverables

- Comprehensive robot policy comparison table.
- Ranked shortlist.
- Recommended policy selection.
- Integration difficulty assessment.
- Links to official papers and repositories.

---

# STAGE 9 — Benchmark, Scene, Task, and Dataset Survey

Priority: High for survey
Priority: Later for integration

## Objective

Identify appropriate benchmarks beyond the current Kitchen 1 Push-T
experiment.

Survey established robotics benchmarks and datasets, including relevant
candidates such as:

- Push-T.
- Robomimic.
- LIBERO.
- ManiSkill.
- RLBench.
- Meta-World.
- CALVIN.
- RoboCasa.
- BEHAVIOR.
- Isaac Lab manipulation environments.
- Other relevant recent robotics benchmarks.

Investigate additional benchmarks discovered in recent publications.

For each benchmark, document:

- Benchmark name.
- Paper.
- Official repository.
- Simulator.
- Number of scenes.
- Number of tasks.
- Robot embodiments.
- Task descriptions.
- Scene complexity.
- Available demonstrations.
- Expert policy availability.
- Available sensor modalities.
- Asset availability.
- Material quality.
- Lighting configurability.
- Physics compatibility.
- Isaac Sim compatibility.
- Mitsuba conversion feasibility.
- Licensing.
- Evaluation metrics.
- Integration difficulty.

Separate datasets containing prerecorded observations from interactive
environments that can generate new sensor measurements.

Prioritize environments where we can access geometry, materials,
lighting, camera parameters, and dynamic object states.

## 9.1 Identify tasks where advanced sensors may matter

Investigate candidate tasks involving:

- Transparent object manipulation.
- Reflective object manipulation.
- Textureless object manipulation.
- Low-light manipulation.
- Dynamic object tracking.
- High-speed manipulation.
- Occluded object localization.
- Precise insertion.
- Depth-sensitive grasping.
- Material recognition.
- Contact-rich manipulation.
- Robot motion estimation.

Create a task-to-sensor relevance matrix.

For each proposed task, document:

- Why RGB may be insufficient.
- Which additional sensor might help.
- Which physical effects are expected to matter.
- How the hypothesis could be tested.
- How task success would be measured.
- Potential confounding variables.

Treat these relationships as hypotheses until experimentally validated.

## 9.2 Recommend an expansion strategy

Continue using the existing Kitchen 1 Push-T task during infrastructure
development.

After the parameter space and evaluation framework are stable, recommend:

- Two additional scenes using the same task.
- Alternative objects or tasks within the existing scene.
- At least one task where additional sensing has a clear physical
  motivation.

Recommend the smallest experimental expansion that provides meaningful
evidence of generalization.

## Deliverables

- Benchmark comparison table.
- Dataset comparison table.
- Task-to-sensor relevance matrix.
- Ranked benchmark shortlist.
- Recommended additional scenes and tasks.
- Estimated integration effort.

---

# STAGE 10 — Pretrained Frontier Model Feasibility Test

Priority: Medium
Scope: Short exploratory experiment only

## Objective

Investigate whether a pretrained frontier model can reason about the
current manipulation task and unfamiliar sensor measurements without
extensive robot-specific training.

The meeting transcript refers to a model using names such as Astra,
Astro, or Ashra, and a computer-use tool referred to as ChatGPT Skydive.

The transcript may contain transcription errors.

First verify the exact products, model names, capabilities, access
requirements, and availability using official documentation.

Do not assume the named model is a dedicated robotics policy.

## Tasks

1. Determine whether the intended model supports image observations,
   computer interaction, structured actions, or robot control.

2. Determine whether it requires a GUI-based control interface.

3. Investigate whether a minimal interface can expose:
   - RGB observations.
   - Robot state.
   - Task instruction.
   - Discrete robot controls.
   - Continuous robot commands where supported.
   - Task reset.
   - Task success feedback.

4. Attempt a small simulated Push-T experiment if access and integration
   permit.

5. If feasible, compare:
   - RGB observation.
   - RGB plus visualized depth.
   - RGB plus visualized iToF measurements.
   - RGB plus another advanced sensor representation.

6. Record:
   - Task completion.
   - Number of actions.
   - Inference latency.
   - Failure modes.
   - Input representations.
   - Interaction requirements.
   - Estimated execution cost.

Distinguish a computer-use model operating a GUI from a native robot
policy consuming sensor tensors.

Keep all tests in simulation.

Do not launch costly API experiments or transmit private research data
to external services without authorization.

If access is unavailable, provide a feasibility report and proposed
integration design.

## Deliverables

- Verified model and tool identification.
- Integration feasibility report.
- Small proof-of-concept experiment if available.
- Representative screenshots or video.
- Recommendation on whether further investigation is worthwhile.

---

# STAGE 11 — Configurable Experimental Infrastructure

Priority: Begin after the parameter registries are established

## Objective

Develop reusable infrastructure for controlled rendering and sensor
experiments.

Adapt the following proposed structure to the existing repository
instead of duplicating functionality.

Suggested components:

- Rendering parameter registry.
- Sensor parameter registry.
- Backend adapter interface.
- Configuration validation.
- Experiment configuration generator.
- Experiment runner.
- Profiling collector.
- Sensor validation suite.
- Policy evaluation interface.
- Results storage.
- Pareto analysis.
- Report generation.

## 11.1 Configuration system

Support experiment configurations specifying:

- Scene.
- Robot.
- Task.
- Rendering backend.
- Rendering parameters.
- Sensor modalities.
- Sensor parameters.
- Robot policy.
- Policy checkpoint.
- Random seeds.
- Evaluation episodes.
- Hardware settings.
- Profiling settings.

Use a machine-readable configuration format.

Validate unsupported combinations before running experiments.

Prevent silent fallback to different rendering methods or parameter
values.

Ensure parameter changes actually reach the underlying renderer or
sensor implementation.

Record the effective configuration after initialization.

## 11.2 Experiment tracking

Each experiment should record:

- Unique experiment ID.
- Timestamp.
- Repository commit.
- Configuration hash.
- Hardware.
- Software versions.
- Random seeds.
- Effective rendering parameters.
- Effective sensor parameters.
- Policy checkpoint.
- Task metrics.
- Runtime measurements.
- Resource utilization.
- Failure information.
- Output artifact locations.

Support:

- Resuming interrupted experiments.
- Skipping completed configurations.
- Reproducing previous runs.
- Running small smoke tests.
- Exporting results to CSV or Parquet.
- Aggregating repeated trials.

## 11.3 Parameter verification

For each newly exposed parameter:

1. Verify it reaches the correct implementation.
2. Verify it causes the expected change in a controlled scene.
3. Measure its computational impact.
4. Verify unaffected components remain consistent.
5. Document situations where it has no observable effect.

Do not assume that changing a configuration value changes the rendered
output.

## Deliverables

- Configurable experiment runner.
- Machine-readable registries.
- Backend capability validation.
- Experiment manifest.
- Reproducible example configurations.
- Smoke tests.
- Results aggregation scripts.

---

# STAGE 12 — Initial Fidelity Ablation Experiments

Priority: After baseline validation

## Objective

Demonstrate the ability to systematically vary physical effects and
measure their computational and downstream consequences.

Start with a small experimental matrix.

## 12.1 Reference configuration

Establish a high-fidelity Mitsuba reference configuration.

Investigate convergence with respect to:

- Samples per pixel.
- Maximum path depth.
- Material models.
- Relevant physical effects.
- Sensor-specific simulation parameters.

Do not assume that the maximum available settings automatically provide
a valid reference.

Estimate numerical convergence and noise where feasible.

Label the reference as a high-fidelity simulation reference unless it
has been independently validated against real measurements.

## 12.2 Initial rendering experiments

Candidate experimental values:

Samples per pixel:
- 1, 4, 16, 64, 256, 1024.

Maximum path depth:
- 1, 2, 4, 8, 16.

Denoising:
- Enabled.
- Disabled.

Resolution:
- 128x128.
- 256x256.
- 512x512.

Rendering technique:
- Available rasterization implementation.
- Available ray tracing implementation.
- Available path tracing implementation.

These are candidate values. Adapt them to backend semantics, available
hardware, and practical execution time.

Do not execute the entire Cartesian product initially.

First perform controlled single-parameter ablations.

Then investigate important interactions.

## 12.3 Progressive fidelity reduction

Develop a sequence of representative configurations ranging from
high-fidelity path tracing to inexpensive rendering approximations.

Possible progression:

1. High-fidelity polarized or spectral path tracing where relevant.
2. Reduced samples per pixel.
3. Reduced path depth.
4. Simplified indirect illumination.
5. Simplified material response.
6. Simplified sensor physics.
7. Approximate rasterization-based rendering.

Document exactly which effects change between configurations.

Recognize that backend changes introduce multiple simultaneous
differences and must be analyzed separately from within-backend
ablations.

## 12.4 Downstream evaluation

Initially freeze:

- Scene.
- Task.
- Robot.
- Policy.
- Policy checkpoint.
- Evaluation seeds.
- Camera placement.
- Initial condition distribution.

Vary only the selected simulation parameters.

Measure:

- Task success rate.
- Task completion time.
- Final object pose error.
- Task progress.
- Number of actions.
- Failure rate.
- Observation latency.
- Rendering throughput.
- GPU memory.
- GPU utilization.
- Measurement fidelity.

Use paired evaluation seeds across configurations.

Report uncertainty using appropriate confidence intervals.

Treat small trial counts as screening experiments.

## Deliverables

- Initial controlled rendering ablations.
- Runtime versus fidelity plots.
- Runtime versus task performance plots.
- Initial Pareto frontier.
- Representative rendered observations.
- Interpretation of important parameters.
- Recommended next experiments.

---

# STAGE 13 — Distribution Shift and Generalization

Priority: Future research stage

## Objective

Separate sensitivity to observation distribution changes from the
actual benefit of training with additional physical fidelity.

## Experiment A: Frozen-policy evaluation

Train or select a fixed robot policy.

Evaluate it across multiple rendering configurations.

This measures robustness to changes in observation generation.

## Experiment B: Configuration-specific training

Train or fine-tune policies using selected rendering configurations.

Evaluate all policies on a common held-out reference environment.

This measures the effect of training fidelity on downstream performance.

## Experiment C: Cross-configuration transfer

Construct a train-versus-test configuration matrix.

Examples:

- Train low fidelity, evaluate low fidelity.
- Train low fidelity, evaluate high fidelity.
- Train high fidelity, evaluate low fidelity.
- Train high fidelity, evaluate high fidelity.
- Train optimized fidelity, evaluate high fidelity.
- Train randomized fidelity, evaluate high fidelity.

## Experiment D: Cross-scene generalization

Evaluate promising configurations on:

- Existing scene and task.
- Additional scenes.
- Different objects.
- Different lighting and materials.
- Different manipulation tasks.
- Additional robot policies.

Determine whether optimized configurations are specific to a particular
scene, task, sensor, or robot policy.

## Experiment E: Fixed computational budget

Compare configurations under:

- Equal numbers of training observations.
- Equal numbers of training updates.
- Equal wall-clock training budgets.
- Equal GPU-hour budgets.

This distinction is important because a faster simulator may generate
more training data even if individual observations are less realistic.

## Deliverables

- Cross-domain evaluation matrix.
- Distribution shift analysis.
- Generalization results.
- Equal-compute comparison.
- Recommendations for the final research evaluation.

---

# 5. Proposed Experimental Metrics

Use modality-appropriate metrics.

## Computational metrics

- Rendering latency.
- Sensor generation latency.
- End-to-end observation latency.
- Policy inference latency.
- Task execution latency.
- Throughput.
- GPU utilization.
- GPU memory.
- CPU utilization.
- GPU-hours.
- Real-time factor.
- Total training time.
- Observation deadline miss rate.

## Measurement metrics

RGB:
- PSNR.
- SSIM.
- LPIPS where appropriate.

Stereo:
- Disparity endpoint error.
- Bad-pixel rate.
- Depth error.

Polarization:
- Stokes error.
- DoLP error.
- Wrapped AoLP angular error.
- Valid measurement coverage.

iToF:
- Depth MAE and RMSE.
- Circular phase error.
- Amplitude error.
- Invalid measurement rate.

Event camera:
- Event count error.
- Temporal alignment.
- Polarity agreement.
- Spatiotemporal event correspondence.

IMU:
- Acceleration RMSE.
- Angular velocity RMSE.
- Bias.
- Drift.
- Temporal alignment.

## Robot policy metrics

- Task success rate.
- Task progress.
- Completion time.
- Final pose error.
- Number of actions.
- Failure categories.
- Intervention frequency where relevant.
- Training sample efficiency.
- Time to reach a target success rate.

Do not combine heterogeneous modality metrics into a single arbitrary
score without justification.

The primary downstream objective is successful robot task execution.

---

# 6. Expected Documentation and Artifacts

Adapt these paths to the existing repository organization.

Suggested documentation:

docs/research/
    repository_audit.md
    system_architecture.md
    sensor_implementation_audit.md
    rendering_parameter_space.md
    sensor_parameter_space.md
    backend_capabilities.md
    profiling_audit.md
    isaac_mitsuba_comparison.md
    sensor_validation.md
    training_cost_analysis.md
    optimization_methods.md
    policy_survey.md
    benchmark_survey.md
    literature_review.md
    experimental_design.md
    research_roadmap.md
    next_meeting_summary.md

Suggested parameter registries:

configs/registry/
    rendering_parameters.yaml
    sensor_parameters.yaml
    backend_capabilities.yaml
    parameter_constraints.yaml

Suggested tables:

reports/tables/
    rendering_parameters.csv
    sensor_parameters.csv
    backend_capabilities.csv
    fast_vs_physical.csv
    profiling_results.csv
    training_cost_estimates.csv
    optimization_methods.csv
    robot_policies.csv
    robot_benchmarks.csv
    task_sensor_relevance.csv

Suggested experiment outputs:

results/
    baseline/
    profiling/
    sensor_validation/
    isaac_comparison/
    fidelity_ablations/
    policy_evaluation/
    optimization/

Suggested figures:

reports/figures/
    architecture_overview
    rendering_backend_comparison
    profiling_breakdown
    sensor_visualizations
    training_time_vs_throughput
    fidelity_vs_runtime
    task_success_vs_runtime
    pareto_frontier

Maintain a central index linking all documents, tables, figures, and
experiment artifacts.

Make all generated figures suitable for research presentations where
possible.

---

# 7. Immediate Execution Priorities

Organize the work into the following milestones.

## Milestone 1: Understand the existing system

Complete:

- Stage 0.
- Stage 1.
- Stage 2.

Primary output:

A verified rendering and sensor parameter inventory.

## Milestone 2: Establish trustworthy experimental baselines

Complete:

- Stage 3.
- Stage 4.
- Stage 5.
- Stage 6.

Primary output:

Correct profiling, validated measurements, native rendering comparisons,
and realistic computational cost estimates.

## Milestone 3: Prepare the research direction

Complete the investigation portions of:

- Stage 7.
- Stage 8.
- Stage 9.
- Stage 10.

Primary output:

Optimization recommendations, literature assessment, policy survey,
benchmark survey, and pretrained model feasibility results.

These research tasks may proceed alongside repository investigation
when practical.

## Milestone 4: Implement experimental infrastructure

Begin:

- Stage 11.
- Small validation experiments from Stage 12.

Primary output:

A working configurable experiment runner and proof that important
parameters can be varied and evaluated correctly.

## Milestone 5: Conduct systematic research experiments

Continue:

- Stage 12.
- Stage 13.
- Selected optimization algorithm implementation.

Do not launch a large-scale experimental campaign until the parameter
space, task correctness, compute requirements, and experimental design
have been established.

---

# 8. Required Deliverables for the Next Research Meeting

Prioritize completing the following items before extensive additional
experimentation.

## Deliverable 1 — Rendering parameter space

A comprehensive table of rendering parameters, supported backends,
physical effects, parameter types, current implementation status, and
recommended experimental values.

## Deliverable 2 — Sensor parameter space

A comprehensive table covering all six sensor modalities and their
physical modeling parameters.

## Deliverable 3 — Optimization proposal

A mathematical formulation, candidate algorithm comparison, recommended
initial method, and explanation of how an eventual learned configuration
policy would work.

## Deliverable 4 — Profiling corrections

An explanation of scene update and resize, stage timing overlap,
per-modality computation, resource utilization, and performance
bottlenecks.

## Deliverable 5 — Native rendering comparison

Isaac Sim versus Mitsuba RGB observations and computational costs under
matched conditions.

## Deliverable 6 — Practical training cost estimates

An estimate of how long representative robot policies would take to
collect observations, train, and evaluate under different simulation
throughput assumptions.

## Deliverable 7 — Robot policy survey

A table of existing and recent open-source policies with their
capabilities, computational requirements, and suitability for this
project.

## Deliverable 8 — Benchmark survey

A table of available robot manipulation benchmarks, scenes, datasets,
and tasks with recommendations for future evaluation.

## Deliverable 9 — Baseline validation

An assessment of expert performance, polarization correctness, event
camera behavior, and the reliability of existing sensor ablations.

## Deliverable 10 — Pretrained model feasibility

A brief investigation and optional demonstration of the pretrained
frontier model discussed during the meeting.

## Deliverable 11 — Proposed experiment matrix

A concrete recommendation for:

- Which parameters to vary.
- Which parameters to freeze.
- Which robot policy to use.
- Which scenes and tasks to evaluate.
- Which sensor combinations to include.
- Which metrics to report.
- How many trials are needed.
- How much computation is required.

## Deliverable 12 — Meeting summary

Produce a concise, presentation-ready summary containing:

1. Research motivation and refined research questions.
2. Existing implementation findings.
3. Rendering parameter space.
4. Sensor parameter space.
5. Important physical effects.
6. Proposed optimization approach.
7. Corrected computational profiling.
8. Isaac Sim and Mitsuba comparison.
9. Training cost and feasibility.
10. Policy and benchmark recommendations.
11. Experimental validation findings.
12. Proposed next steps and decisions needed from collaborators.

---

# 9. Reporting Requirements

Before substantial implementation, produce an initial planning report
containing:

1. Current repository status.
2. Existing functionality that can be reused.
3. Missing functionality.
4. Confirmed implementation problems.
5. Proposed architecture changes.
6. Stage-by-stage implementation plan.
7. Dependencies between stages.
8. Estimated computational requirements.
9. Highest-value immediate experiments.
10. Risks and unresolved questions.

Then proceed with the highest-priority feasible work.

At the end of each milestone, provide:

- Completed tasks.
- Modified files.
- New files.
- Commands executed.
- Tests executed.
- Measured results.
- Failed tests.
- Remaining limitations.
- Unverified assumptions.
- Recommended next actions.

Maintain a persistent progress checklist so that another agent can
continue the project without losing context.

If hardware, software, model access, or external dependencies prevent a
specific experiment, document the blocker and continue independent work.

Do not manufacture results, unsupported capabilities, citations, or
hardware measurements.

The final objective is a reproducible research framework capable of
determining which simulation effects are worth their computational cost
for robot learning.