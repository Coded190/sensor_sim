"""Approximate and physical sensors, and the fidelity tiers each method sits at.

Physical RGB is a path-traced render of the wrist view read through a
Poisson-Gaussian camera model (``camera_noise``). Physical polarization is a
Mitsuba Stokes render read through a division-of-focal-plane camera (``dofp``,
Sony IMX250MZR): four analyzers in a mosaic, sensor noise, demosaicking, S0-S2. Physical stereo is two camera renders through the same camera model.
Physical iToF renders its own sub-pixel depth, albedo and normal samples and calls
VisionSIM per sample, so the taps of a pixel mix the returns it sees. Events and
IMU are VisionSIM calls; the IMU then goes through the BMI088 ADC (``hardware``).
``APPROXIMATE`` names the approximate simulator of the same sensor: the same information,
from an analytic function of renderer ground truth, without detector effects.
docs/sensors.md lists each method and its source."""

from __future__ import annotations

import numpy as np

from sensor_sim.sensors.base import STEREO_BASELINE_M, STEREO_FOCAL_PX

PHYSICAL = {
    "rgb": "mitsuba_path_rgb_d405_exposed_noisy",
    "polarization": "mitsuba_stokes_dofp_fullres_noisy",
    "stereo": "mitsuba_stereo_pair_d405_exposed_noisy",
    "itof": "mitsuba_phasor_itof_dual_noisy",
    "events": "visionsim_generate_events_hdr",
    "imu": "visionsim_emulate_imu_bmi088_output",
}


APPROXIMATE = {
    "rgb": "path_rgb",
    "polarization": "fresnel_diffuse_from_normals",
    "stereo": "path_stereo_pair",
    "itof": "ideal_phase_amplitude",
    "events": "ideal_log_contrast_hdr",
    "imu": "ideal_kinematics",
}


IDEAL_PHYSICAL_POLARIZATION = "mitsuba_stokes_s012"
"""Physical polarization with ``sensors.polarization_sensor: ideal``: the Stokes render, S0-S2, no camera."""

LEGACY_EVENTS = {"physical": "visionsim_generate_events", "approximate": "ideal_log_contrast"}
"""Events before 2026-12-18 (``sensors.event_response: linlog``): v2e's video curve on radiance × 255."""

SAMPLED_PHYSICAL_ITOF = "visionsim_direct_itof_subpixel_noisy"
"""Physical iToF with ``sensors.itof_model: samples`` (2026-12-18, Phase A): VisionSIM per first-hit sample."""

LEGACY_PHYSICAL_IMU = "visionsim_emulate_imu_bmi088"
"""Physical IMU with ``sensors.imu_model: visionsim`` (2026-12-18, Phase A): VisionSIM noise and bias, then the ADC."""

LEGACY_PHYSICAL_ITOF = "visionsim_simulate_measurements_noisy"
"""Physical iToF before 2026-12-18 (``sensors.itof_subpixels = 0``): VisionSIM on the pixel-averaged depth AOV."""


METHOD_TIERS = {
    # definition: (render R, sensor model S, temporal sampling T). See docs/experiments/2026-12-17-visionsim-rl/
    # sensor-method-audit.md. "gi" is the converged path-traced render both stacks share.
    "mitsuba_path_rgb_noisy": ("gi", "poisson_gaussian_camera", "instant"),
    "mitsuba_path_rgb": ("gi", "ideal", "instant"),
    "path_rgb": ("gi", "ideal", "instant"),
    "mitsuba_stokes_dofp_noisy": ("polarized_gi", "imx250mzr_dofp_noise", "instant"),
    "mitsuba_stokes_dofp": ("polarized_gi", "imx250mzr_dofp", "instant"),
    "mitsuba_stokes_s012": ("polarized_gi", "ideal_linear_stokes", "instant"),
    "mitsuba_stokes": ("polarized_gi", "ideal_full_stokes", "instant"),
    "fresnel_diffuse_from_normals": ("gi_normals", "analytic_diffuse_fresnel", "instant"),
    "mitsuba_stereo_pair_noisy": ("gi_pair", "poisson_gaussian_camera", "instant"),
    "mitsuba_stereo_pair": ("gi_pair", "ideal", "instant"),
    "path_stereo_pair": ("gi_pair", "ideal", "instant"),
    "mitsuba_phasor_itof_dual_noisy": ("phasor_multipath", "af0130_dual_frequency_noise", "instant"),
    "mitsuba_phasor_itof_dual": ("phasor_multipath", "af0130_dual_frequency", "instant"),
    "mitsuba_phasor_itof_noisy": ("phasor_multipath", "single_frequency_taps_noise", "instant"),
    "mitsuba_phasor_itof": ("phasor_multipath", "single_frequency_taps", "instant"),
    "visionsim_direct_itof_subpixel_noisy": ("first_hit_subpixel", "visionsim_direct_taps_noise", "instant"),
    "visionsim_direct_itof_subpixel": ("first_hit_subpixel", "visionsim_direct_taps", "instant"),
    "visionsim_simulate_measurements_noisy": ("first_hit_pixel_mean", "visionsim_direct_taps_noise", "instant"),
    "visionsim_simulate_measurements": ("first_hit_pixel_mean", "visionsim_direct_taps", "instant"),
    "ideal_phase_amplitude": ("first_hit_pixel_mean", "ideal_phasor", "instant"),
    "visionsim_generate_events_hdr": ("gi_denoised", "v2e_pixel_log", "esim_subframes"),
    "ideal_log_contrast_hdr": ("gi_denoised", "ideal_level_crossing_log", "esim_subframes"),
    "visionsim_generate_events": ("gi_denoised", "v2e_pixel", "control_step_frames"),
    "ideal_log_contrast": ("gi_denoised", "ideal_level_crossing", "control_step_frames"),
    "visionsim_emulate_imu_bmi088": ("pose_history", "visionsim_noise_bias_bmi088_adc", "last_sample"),
    "visionsim_emulate_imu_bmi088_output": (
        "pose_history",
        "visionsim_noise_bias_bmi088_errors_lowpass_adc",
        "last_sample",
    ),
    "ideal_kinematics": ("pose_history", "ideal", "last_sample"),
}
"""Every definition string a measurement can carry, with its fidelity tier on each axis."""


def camera_definition(base: str, *, sensor_pixels: bool, exposed: bool) -> str:
    """Physical RGB or stereo name (``mitsuba_path_rgb`` or ``mitsuba_stereo_pair``) for its camera options.

    ``_d405``: the film pixel is a block of D405 sensor pixels behind a Bayer mosaic, 8-bit sRGB out
    (``sensors.camera_pixels: sensor``). ``_exposed``: frames averaged over the exposure (``rgb_exposure_ms``).
    """
    return base + ("_d405" if sensor_pixels else "") + ("_exposed" if exposed else "")


CHEAP_SUFFIX = "_cheap"
"""Approximate definitions rendered at the cheap tier (``sensors.approximate_render: cheap``)."""

CHEAP_RENDER_TIER = "direct_4spp_denoised"


def _camera_tiers() -> dict[str, tuple[str, str, str]]:
    tiers = {}
    for base, render in (("mitsuba_path_rgb", "gi"), ("mitsuba_stereo_pair", "gi_pair")):
        for sensor_pixels in (False, True):
            for exposed in (False, True):
                name = camera_definition(base, sensor_pixels=sensor_pixels, exposed=exposed)
                camera = "d405_bayer_block_srgb8" if sensor_pixels else "poisson_gaussian_camera"
                temporal = "exposure_subframes" if exposed else "instant"
                tiers[name + "_noisy"] = (render, camera, temporal)
                tiers[name] = (render, "ideal", temporal)
    tiers["mitsuba_stokes_dofp_fullres_noisy"] = ("polarized_gi", "imx250mzr_dofp_sensor_block_noise", "instant")
    tiers["mitsuba_stokes_dofp_fullres"] = ("polarized_gi", "imx250mzr_dofp", "instant")
    return tiers


METHOD_TIERS.update(_camera_tiers())
for _name in (
    "path_rgb",
    "path_stereo_pair",
    "fresnel_diffuse_from_normals",
    "ideal_phase_amplitude",
    "ideal_log_contrast_hdr",
    "ideal_log_contrast",
):
    _render, _sensor, _temporal = METHOD_TIERS[_name]
    # Cheap approximate events read no sub-frames: those are rendered at the physical tier.
    _temporal = "control_step_frames" if _temporal == "esim_subframes" else _temporal
    METHOD_TIERS[_name + CHEAP_SUFFIX] = (CHEAP_RENDER_TIER, _sensor, _temporal)
del _name, _render, _sensor, _temporal


def method_tiers(definition: str) -> dict[str, str]:
    """``{"render", "sensor", "temporal"}`` of one definition string. Unknown definitions raise."""
    if definition not in METHOD_TIERS:
        raise KeyError(f"reason=unknown_method definition={definition}")
    render, sensor, temporal = METHOD_TIERS[definition]
    return {"render": render, "sensor": sensor, "temporal": temporal}


ITOF_HZ = 20e6


SPEED_OF_LIGHT = 299_792_458.0


EVENT_CONTRAST = 0.2
"""ON/OFF log-intensity threshold. The VisionSIM v2e default, so approximate and physical fire at the same contrast."""


EVENT_SHOT_NOISE_HZ = 1.0
"""Noise events per pixel and second of the physical camera, the v2e paper's default.

VisionSIM's default of 5 Hz stands for low light. v2e also needs rate × frame time well below 1;
at our 50 ms it is 0.05, against 0.25 at 5 Hz. Approximate events have no noise."""


EVENT_THRESHOLD_SIGMA = 0.03
"""Per-pixel threshold mismatch (standard deviation, log units). v2e default."""


EVENT_CUTOFF_HZ = 30.0
"""Photoreceptor low-pass cutoff. v2e default."""


EVENT_LEAK_HZ = 0.1
"""Leak events per pixel and second. v2e default."""


EVENT_REFRACTORY_S = 0.0
"""Refractory period. v2e default: none."""


def event_emulator_settings(seed: int | None, hdr: bool = False) -> dict:
    """Every ``EventEmulator`` argument the physical stack sets, so none falls back to a library default.

    ``hdr`` feeds v2e ``ln(255 I)`` (``event_input``) instead of 255 I through its video curve."""
    return {
        "pos_thres": EVENT_CONTRAST,
        "neg_thres": EVENT_CONTRAST,
        "sigma_thres": EVENT_THRESHOLD_SIGMA,
        "cutoff_hz": EVENT_CUTOFF_HZ,
        "leak_rate_hz": EVENT_LEAK_HZ,
        "refractory_period_s": EVENT_REFRACTORY_S,
        "shot_noise_rate_hz": EVENT_SHOT_NOISE_HZ,
        "hdr": bool(hdr),
        "seed": seed,
    }


EVENT_DN_PER_RADIANCE = 255.0
"""Assumed exposure: linear radiance 1.0 maps to 255 on the 0-255 scale v2e expects.

Our films peak near 1-2. v2e's ``lin_log`` is linear below 20 and logarithmic
above, so radiance 0-1 fed as is falls entirely in the linear segment and a
+50 % brightness step fires as few events as the shot noise."""


EVENT_LOG_FLOOR = 3e-3
"""Darkest radiance the log event pixel resolves (``event_response: log``), in both stacks: the render's noise floor,
40 dB below the calibrated mean of 0.3. Real DVS pixels respond over about 120 dB down to their dark current, but
the render cannot resolve that range. Measured (sensor fixes report, dark-pixel events), on 20 recorded kitchen1
Push-T steps at 256 sub-frames: the 99th percentile log change between adjacent sub-frames is 0.28 at radiance
1e-4-1e-3, 0.10 (half a threshold) at 1e-3-3e-3 and 0.04 at 3e-3-1e-2. With the earlier 1e-4, 86 % of the
ideal pixel's events came from pixels under 0.01 and the count grew 2.7x from 16 to 256 sub-frames. With 3e-3:
10 % and 1.19x, and every event of the lit pixels is kept. 1e-2 drops up to 8 % of lit events on one step.

Render jitter is relative to brightness, so the floor scales with the scene's light (``event_floor``): the ``dim``
challenge, whose lights are 0.005 of nominal, reads its events above 1.5e-5."""


def event_floor(light_scale: float = 1.0) -> float:
    """``EVENT_LOG_FLOOR`` for a scene whose every light is scaled by ``light_scale`` (``scenes.challenges``)."""
    return EVENT_LOG_FLOOR * float(light_scale)


EVENT_SUBFRAME_FLOOR = 0.01
"""Radiance below which a pixel does not steer the adaptive event sub-frames (``event_subframes: 0``). Measured
(sensor fixes report, C2): on recorded kitchen1 Push-T steps, every event of a 0.07 mm hand move came from pixels
under 0.001, where the log response turns render jitter between poses into level changes; 0.01 is a thirtieth of
the calibrated mean of 0.3. Since the log floor rose to 3e-3, those pixels fire 10 % of the events instead of
86 %. Scaled by the scene's light, as ``event_floor``."""

EVENT_RESPONSES = ("log", "linlog")
"""``log`` (default since 2026-12-18): ln(255 max(I, floor)), v2e in HDR mode. ``linlog``: v2e's video curve,
linear below 20 of 255, which flattened dark pixels (sensors.md issues 11-12)."""

EVENT_MAX_LOG_STEP = 0.5 * 0.2
"""Largest change of log level allowed between two event sub-frames: half the contrast threshold (ESIM, Rebecq et
al. 2018), so no pixel can cross a threshold twice between frames without a sub-frame seeing it."""

DVS_LINLOG_THRESHOLD = 20.0


def dvs_lin_log(intensity: np.ndarray) -> np.ndarray:
    """v2e's photoreceptor curve on the 0-255 scale: linear below 20, natural log above."""
    x = np.asarray(intensity, dtype=np.float64)
    slope = np.log(DVS_LINLOG_THRESHOLD) / DVS_LINLOG_THRESHOLD
    with np.errstate(divide="ignore"):
        logged = np.log(np.maximum(x, 1e-12))
    return np.where(x <= DVS_LINLOG_THRESHOLD, x * slope, logged)


def event_log_level(frame: np.ndarray, response: str = "linlog", floor: float | None = None) -> np.ndarray:
    """Log level the event pixels compare, from linear radiance (``EVENT_RESPONSES``).

    ``floor`` is the darkest radiance of the log response, ``EVENT_LOG_FLOOR`` when None (``event_floor``)."""
    scaled = np.asarray(frame, dtype=np.float64) * EVENT_DN_PER_RADIANCE
    if response == "log":
        darkest = EVENT_LOG_FLOOR if floor is None else float(floor)
        return np.log(np.maximum(scaled, darkest * EVENT_DN_PER_RADIANCE))
    if response != "linlog":
        raise ValueError(f"reason=event_response value={response}")
    return dvs_lin_log(scaled)


def event_input(frame: np.ndarray, response: str = "linlog", floor: float | None = None) -> np.ndarray:
    """The frame v2e reads: ln(255 I) as float32 in HDR mode, else 255 I for its own video curve."""
    if response == "log":
        return event_log_level(frame, "log", floor).astype(np.float32)
    return np.asarray(frame) * EVENT_DN_PER_RADIANCE


def ideal_event_counts(
    reference: np.ndarray,
    current: np.ndarray,
    contrast: float = EVENT_CONTRAST,
    response: str = "linlog",
    floor: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Noise-free event camera (ESIM, v2e): ON counts, OFF counts and each pixel's new reference.

    ``reference`` is the ``event_log_level`` at which each pixel last fired, and ``current`` is
    linear radiance. A pixel fires one event per ``contrast`` its level moved away from its
    reference, and the reference follows by that many steps. The rest stays, so slow changes
    add up until they fire. There is no low-pass filter, threshold mismatch, leak, or shot noise.
    """
    reference = np.asarray(reference, dtype=np.float64)
    delta = event_log_level(current, response, floor) - reference
    positive = np.floor(np.clip(delta, 0.0, None) / contrast)
    negative = np.floor(np.clip(-delta, 0.0, None) / contrast)
    return positive, negative, reference + (positive - negative) * contrast


def disparity_from_depth(
    distance_m: np.ndarray, focal_px: float = STEREO_FOCAL_PX, baseline_m: float = STEREO_BASELINE_M
) -> np.ndarray:
    """Perpendicular-depth approximation: disparity = baseline * focal / Z.

    ``distance_m`` is the Mitsuba ray distance. Nonpositive distances stay 0.
    """
    depth = np.asarray(distance_m, dtype=np.float64)
    disparity = np.zeros_like(depth)
    mask = depth > 1e-6
    disparity[mask] = baseline_m * float(focal_px) / depth[mask]
    return disparity


def homodyne_phase(distance_m: np.ndarray, frequency_hz: float = ITOF_HZ) -> np.ndarray:
    """Phase in [0, 1) of a round trip at ``frequency_hz``. One cycle is 1."""
    distance = np.asarray(distance_m, dtype=np.float64)
    cycles = (2.0 * float(frequency_hz) * distance) / SPEED_OF_LIGHT
    return np.mod(cycles, 1.0)


def ideal_itof_amplitude(distance_m: np.ndarray, albedo: np.ndarray, cosine: np.ndarray) -> np.ndarray:
    """Noise-free first-harmonic tap amplitude of a direct return: unit × albedo × cos θ / d².

    The same radiometry as the physical taps (VisionSIM ``simulate_measurements`` with the light at the
    lens), so both stacks carry phase and amplitude in one unit. ``ITOF_UNIT_AMPLITUDE`` is an albedo-1
    surface facing the lens at 1 m. A pixel that hit nothing (distance ≤ 0) returns 0.
    """
    from sensor_sim.sensors.policy_inputs import ITOF_UNIT_AMPLITUDE

    distance = np.asarray(distance_m, dtype=np.float64)
    signal = np.asarray(albedo, dtype=np.float64) * np.asarray(cosine, dtype=np.float64)
    amplitude = np.zeros_like(distance)
    hit = distance > 1e-9
    amplitude[hit] = ITOF_UNIT_AMPLITUDE * signal[hit] / distance[hit] ** 2
    return amplitude


def v2e_counts(luminance: np.ndarray, contrast: float = EVENT_CONTRAST) -> tuple[np.ndarray, np.ndarray]:
    """Positive and negative event counts. Log intensity must cross ``contrast``.

    ``luminance`` is T×H×W and must be positive. A pixel does not fire again
    until the log intensity has moved another ``contrast`` from the last event.
    """
    frames = np.asarray(luminance, dtype=np.float64)
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise ValueError(f"reason=luminance_sequence shape={frames.shape}")
    log_frames = np.log(np.clip(frames, 1e-8, None))
    positive = np.zeros(frames.shape[1:], dtype=np.float64)
    negative = np.zeros_like(positive)
    reference = log_frames[0]
    for frame in log_frames[1:]:
        delta = frame - reference
        up = np.floor(np.clip(delta, 0.0, None) / contrast)
        down = np.floor(np.clip(-delta, 0.0, None) / contrast)
        positive += up
        negative += down
        moved = (up + down) > 0
        reference = np.where(moved, reference + np.sign(delta) * (up + down) * contrast, reference)
    return positive, negative


def imu_from_positions(positions_m: np.ndarray, yaw_rad: np.ndarray, dt_s: float) -> np.ndarray:
    """6-vector: linear acceleration (m/s^2) and angular velocity (rad/s).

    Acceleration is the second difference of position. Angular velocity is the
    first difference of yaw, written into the z component.
    """
    position = np.asarray(positions_m, dtype=np.float64)
    yaw = np.asarray(yaw_rad, dtype=np.float64).reshape(-1)
    if position.shape[0] < 3 or yaw.shape[0] != position.shape[0]:
        raise ValueError(f"reason=imu_trajectory positions={position.shape} yaw={yaw.shape}")
    if dt_s <= 0.0:
        raise ValueError(f"reason=imu_dt dt_s={dt_s}")
    velocity = (position[1:] - position[:-1]) / dt_s
    acceleration = (velocity[1:] - velocity[:-1]) / dt_s
    angular = np.zeros(3, dtype=np.float64)
    angular[2] = float((yaw[-1] - yaw[0]) / ((yaw.shape[0] - 1) * dt_s))
    signal = np.concatenate([acceleration[-1], angular])
    return signal.astype(np.float32)


def ideal_imu(poses: np.ndarray, dt_s: float, gravity: np.ndarray | None = None) -> np.ndarray:
    """Noise-free IMU at the last pose: specific force and angular velocity in the sensor frame.

    Specific force is ``R^T (a_world - g)`` with ``g = (0, 0, -9.8)`` m/s^2, so a
    sensor at rest reads +9.8 along its world-up axis. Angular velocity is the
    rotation vector of ``R_prev^T R_last`` over ``dt_s``. VisionSIM's
    ``emulate_imu`` uses the same frame and gravity, then adds noise and bias.
    """
    from scipy.spatial.transform import Rotation

    pose = np.asarray(poses, dtype=np.float64)
    if pose.ndim != 3 or pose.shape[1:] != (4, 4) or pose.shape[0] < 3:
        raise ValueError(f"reason=imu_poses shape={pose.shape}")
    if dt_s <= 0.0:
        raise ValueError(f"reason=imu_dt dt_s={dt_s}")
    g = np.array([0.0, 0.0, -9.8]) if gravity is None else np.asarray(gravity, dtype=np.float64)
    position = pose[-3:, :3, 3]
    acceleration = (position[2] - 2.0 * position[1] + position[0]) / dt_s**2
    rotation = pose[-1, :3, :3]
    force = rotation.T @ (acceleration - g)
    relative = pose[-2, :3, :3].T @ rotation
    omega = Rotation.from_matrix(relative).as_rotvec() / dt_s
    return np.concatenate([force, omega]).astype(np.float32)


def imu_settings() -> dict:
    """Every noise argument of VisionSIM ``emulate_imu`` the physical stack sets (BMI088, ``hardware``)."""
    from sensor_sim.sensors import hardware

    return {
        "std_acc": hardware.IMU_ACC_NOISE_DENSITY,
        "std_gyro": hardware.IMU_GYRO_NOISE_DENSITY,
        "std_bias_acc": hardware.IMU_ACC_BIAS_WALK,
        "std_bias_gyro": hardware.IMU_GYRO_BIAS_WALK,
    }


def imu_adc(signal: np.ndarray) -> np.ndarray:
    """Physical IMU output stage: saturate at the BMI088 ranges, then round to one LSB.

    ``signal`` is ``[ax, ay, az, wx, wy, wz]`` in m/s² and rad/s. ±24 g in 7.18e-3 m/s² steps;
    ±2000 °/s in 1.065e-3 rad/s steps (data sheet tables 4 and 5).
    """
    from sensor_sim.sensors import hardware

    values = np.asarray(signal, dtype=np.float64).reshape(6)
    limit = np.array([hardware.IMU_ACC_LIMIT] * 3 + [hardware.IMU_GYRO_LIMIT] * 3)
    step = np.array([hardware.IMU_ACC_LSB] * 3 + [hardware.IMU_GYRO_LSB] * 3)
    counts = np.round(np.clip(values, -limit, limit) / step)
    return (counts * step).astype(np.float32)


def trajectory_from_expert(base_xyz: np.ndarray, expert: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions and yaw along the expert chunk, including the start pose."""
    cursor = np.asarray(base_xyz, dtype=np.float64).reshape(3).copy()
    yaw = 0.0
    positions = [cursor.copy()]
    yaws = [0.0]
    for action in np.asarray(expert, dtype=np.float64):
        cursor = cursor + action[:3]
        yaw = yaw + float(action[3])
        positions.append(cursor.copy())
        yaws.append(yaw)
    return np.stack(positions), np.asarray(yaws, dtype=np.float64)
