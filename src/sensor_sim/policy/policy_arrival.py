"""Policy-arrival time: one number per method, reduced from a per-frame trace.

``policy_arrival_seconds`` is the wall clock from the start of that method's
measurement until the measurement array and the regular room image and joint
state are in one observation and ``build_batch`` has returned.
``predict_action_chunk`` is not called.

The reported bar is the median of frames 2 through 8. Frame 1 is warmup.
A GPU-capable method that reports ``device=cpu`` raises ``WrongDevice`` before
a median is stored. Events, temporal RGB, IMU, and iToF have no GPU
implementation; they keep ``device=cpu`` and a real bar.

Entry points:

- ``scripts/archive/qualification/time_policy_arrival.py`` runs the methods.
- ``scripts/archive/qualification/plot_policy_arrival.py`` draws the two charts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sensor_sim.policy.observation_sync import release
from sensor_sim.policy.scene_artifacts import REFERENCE_BUDGET_S
from sensor_sim.policy.smolvla_batch import build_batch

ASIDE = "* CPU only. This method has no GPU implementation."
MEDIAN_DEFINITION = (
    "median of policy_arrival_seconds over frame_index 2 through 8. "
    "Frame 1 is startup and is excluded."
)
ARRIVAL_DEFINITION = (
    "wall clock from the start of the measurement until that method's arrays "
    "and the regular room image and joint state are in one observation and "
    "build_batch has returned. predict_action_chunk is not called."
)
BUDGET_DEFINITION = (
    "50/30 s. One synchronous SmolVLA call produces 50 actions and control "
    "is 30 commands per second, so a new observation is due every 50/30 s."
)


class WrongDevice(RuntimeError):
    """A method that has a GPU implementation ran on the CPU."""

    def __init__(self, method: str, expected: str, actual: str) -> None:
        self.method = method
        self.expected = expected
        self.actual = actual
        super().__init__(f"event=wrong_device method={method} expected={expected} actual={actual}")


class ArrivalError(RuntimeError):
    """The observation packet was not released as one object."""


@dataclass(frozen=True)
class MethodSpec:
    """What one bar needs, and whether a CPU run is the method or a failed GPU run."""

    name: str
    needs: tuple[str, ...]
    process: str
    gpu_accelerated: bool
    expected_device: str

    def tick_label(self) -> str:
        if self.gpu_accelerated:
            return self.name
        return f"{self.name}*"


def _spec(
    name: str,
    needs: tuple[str, ...],
    process: str,
    *,
    gpu_accelerated: bool,
    expected_device: str,
) -> MethodSpec:
    return MethodSpec(name, needs, process, gpu_accelerated, expected_device)


METHODS: tuple[MethodSpec, ...] = (
    _spec(
        "rgb",
        ("scene blend", "scene camera", "frame"),
        "One Cycles OptiX beauty render written to a PNG.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "stereo",
        ("scene blend", "two cameras offset by ±0.0325 m"),
        "Two OptiX beauty renders, one per eye.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "depth",
        ("scene blend", "Cycles depth AOV"),
        "One OptiX render of the depth pass. The EXR is the measurement.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "normals",
        ("scene blend", "Cycles normal AOV"),
        "One OptiX render of the normal pass.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "flow",
        ("scene blend", "Cycles vector AOV"),
        "One OptiX render of the optical-flow pass.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "segmentation",
        ("scene blend", "Cycles object-index AOV"),
        "One OptiX render of the segmentation pass.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "materials",
        ("scene blend", "Cycles material-index AOV"),
        "One OptiX render of the material pass.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "points",
        ("scene blend", "Cycles position AOV"),
        "One OptiX render of the position pass.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "diffuse",
        ("scene blend", "direct and indirect diffuse passes"),
        "One OptiX render of the diffuse lobes.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "specular",
        ("scene blend", "direct and indirect glossy passes"),
        "One OptiX render of the glossy lobes.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "transmission",
        ("scene blend", "direct and indirect transmission passes"),
        "One OptiX render of the transmission lobes.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "emission",
        ("scene blend", "emission pass"),
        "One OptiX render of the emission lobe.",
        gpu_accelerated=True,
        expected_device="optix",
    ),
    _spec(
        "thermal",
        ("scene blend", "OptiX irradiance bake", "material heat properties"),
        "Bake irradiance on OptiX, solve the heat field on CUDA, then render thermal radiance. Persistent data stays off for this method only.",
        gpu_accelerated=True,
        expected_device="cuda",
    ),
    _spec(
        "coarse_polarization",
        ("diffuse, glossy, and transmission lobes", "emission", "normals", "positions"),
        "The OptiX light, normal, and position passes, then apply_dominant_mirror on CUDA.",
        gpu_accelerated=True,
        expected_device="cuda",
    ),
    _spec(
        "spad",
        ("linear RGB frames",),
        "Bernoulli sampling of those frames on a CUDA tensor. The probability matches emulate_spc: 1 - exp(-image * factor).",
        gpu_accelerated=True,
        expected_device="cuda",
    ),
    _spec(
        "events",
        ("a short RGB sequence", "its frame rate"),
        "The v2e event camera turns log-intensity changes into positive and negative events. CPU only.",
        gpu_accelerated=False,
        expected_device="cpu",
    ),
    _spec(
        "temporal_rgb",
        ("linear RGB frames",),
        "Average a chunk of frames, then add read noise and Poisson noise and tonemap. CPU only.",
        gpu_accelerated=False,
        expected_device="cpu",
    ),
    _spec(
        "imu",
        ("camera matrices of the frames",),
        "Integrate the poses and add white noise and a bias random walk. The image render is not part of this clock. CPU only.",
        gpu_accelerated=False,
        expected_device="cpu",
    ),
    _spec(
        "itof",
        ("depth frames", "albedo frames"),
        "Simulate the coded measurements and decode range. CPU only.",
        gpu_accelerated=False,
        expected_device="cpu",
    ),
    _spec(
        "mitsuba_stokes",
        ("kitchen1 Stokes XML or the Kitchen_full_33 bundle", "polarized CUDA variant", "fixed film size"),
        "One Stokes path render. The optimized path records the CUDA graph once and replays it. Kitchen_full_33 also denoises RGB and S0 with OptiX.",
        gpu_accelerated=True,
        expected_device="cuda_ad_spectral_polarized",
    ),
)

METHOD_BY_NAME = {spec.name: spec for spec in METHODS}
CPU_ONLY = tuple(spec.name for spec in METHODS if not spec.gpu_accelerated)


def method_by_name(name: str) -> MethodSpec:
    try:
        return METHOD_BY_NAME[name]
    except KeyError as exc:
        known = ", ".join(METHOD_BY_NAME)
        raise KeyError(f"unknown method {name}; choices are {known}") from exc


def accept_device(spec: MethodSpec, device: str) -> None:
    """Stop a GPU method that landed on the CPU. A CPU-only method continues."""
    if spec.gpu_accelerated and device == "cpu":
        message = f"event=wrong_device method={spec.name} expected={spec.expected_device} actual=cpu"
        print(message, flush=True)
        raise WrongDevice(spec.name, spec.expected_device, "cpu")


def median_arrival(frames: list[dict]) -> float | None:
    """Median of frames 2 through 8. Warmup and failed frames are excluded."""
    values = [
        float(row["arrival_seconds"])
        for row in frames
        if int(row["frame_index"]) >= 2 and row.get("status") == "ok"
    ]
    if not values:
        return None
    return float(np.median(np.asarray(values, dtype=np.float64)))


def optimized_value(scene: str, method: str, measured: float | None) -> float | str:
    """Graph replay is the only measured optimized slot, on both kitchen scenes."""
    if scene in {"kitchen1", "kitchen_full_33"} and method == "mitsuba_stokes" and measured is not None:
        return float(measured)
    return "pending"


def stokes_xml_with_reuse(text: str) -> str:
    """Set reuse_graph on the outer Stokes integrator. The nested path integrator stays as written."""
    needle = '<integrator type="stokes">'
    count = text.count(needle)
    if count != 1:
        raise RuntimeError(f"event=stokes_integrator_count count={count}")
    return text.replace(
        needle,
        '<integrator type="stokes"><boolean name="reuse_graph" value="true"/>',
        1,
    )


def method_record(spec: MethodSpec, frames: list[dict], *, scene: str, optimized: float | str, device: str) -> dict:
    """One JSON object. A median is stored only from frames that were accepted."""
    original: dict = {"frames": frames}
    median = median_arrival(frames)
    if median is not None:
        original["median_policy_arrival_seconds"] = median
    return {
        "method": spec.name,
        "needs": list(spec.needs),
        "process": spec.process,
        "gpu_accelerated": spec.gpu_accelerated,
        "device": device,
        "original": original,
        "optimized": optimized,
    }


def scene_report(scene: str, methods: list[dict], *, samples_per_pixel: int | None = None, width: int | None = None, height: int | None = None, denoise: bool | None = None) -> dict:
    report = {
        "scene": scene,
        "budget_s": REFERENCE_BUDGET_S,
        "budget_definition": BUDGET_DEFINITION,
        "median_definition": MEDIAN_DEFINITION,
        "policy_arrival_seconds_definition": ARRIVAL_DEFINITION,
        "aside": ASIDE,
        "methods": methods,
    }
    if samples_per_pixel is not None:
        report["samples_per_pixel"] = int(samples_per_pixel)
        report["samples_per_pixel_definition"] = (
            "Cycles --config.max-samples and Mitsuba spp, with adaptive sampling off. "
            "IMU does not render pixels, so its arrival time does not depend on this count."
        )
    if width is not None and height is not None:
        report["resolution"] = f"{int(width)}x{int(height)}"
        report["resolution_definition"] = "Cycles --config.width and --config.height, overriding the blend file."
    if denoise is not None:
        report["denoise"] = bool(denoise)
        report["denoise_definition"] = (
            "Cycles use_denoising. When true, VisionSim selects the GPU OpenImageDenoise device."
        )
    return report


def assemble_packet(
    *,
    measurement: np.ndarray,
    measurement_key: str,
    room_rgb: np.ndarray,
    joints: np.ndarray,
    panels: dict,
) -> dict:
    """Put the measurement in the same observation as the room image and the joints.

    ``release_skew_s`` is 0 because those arrays leave in one return.
    ``build_batch`` runs next and polarization stays out of the batch.
    """
    wrist = panels.get("wrist")
    released = release(
        snapshot_id="policy-arrival",
        physics_step=0,
        time_s=0.0,
        room_rgb=room_rgb,
        panels=panels,
        room_ready_s=0.0,
        wrist_ready_s=0.0,
    )
    if released["observation"] is None or released["reason"] != "ok":
        raise ArrivalError(f"reason=sync_incomplete missing={released.get('missing')}")
    if released["release_skew_s"] != 0.0:
        raise ArrivalError(f"reason=release_skew skew_s={released['release_skew_s']}")
    observation = released["observation"]
    observation["images"][measurement_key] = np.asarray(measurement)
    state = np.asarray(joints, dtype=np.float32).reshape(-1)
    observation["state"] = state
    built = build_batch(room_rgb=room_rgb, wrist_rgb=wrist, joints=state, panels=panels)
    if built["polarization_in_batch"]:
        raise ArrivalError("reason=polarization_in_batch")
    return {
        "observation": observation,
        "batch": built["batch"],
        "release_skew_s": 0.0,
        "polarization_in_batch": False,
        "measurement_key": measurement_key,
        "regular_keys": ["observation.images.room", "observation.state"],
    }


def placeholder_panels(height: int = 2, width: int = 2) -> dict[str, np.ndarray]:
    """Wrist slots required by ``build_batch`` when the method is not Stokes."""
    return {
        "wrist": np.zeros((height, width, 3), dtype=np.float32),
        "wrist_dolp": np.zeros((height, width), dtype=np.float32),
        "wrist_aolp": np.zeros((height, width), dtype=np.float32),
        "wrist_s1": np.zeros((height, width), dtype=np.float32),
        "wrist_s2": np.zeros((height, width), dtype=np.float32),
        "wrist_s3": np.zeros((height, width), dtype=np.float32),
    }


def run_frames(spec: MethodSpec, frames: list[dict]) -> tuple[list[dict], float | None]:
    """Accept each frame's device, then reduce the arrival times.

    ``WrongDevice`` leaves the caller with no median to store.
    """
    accepted: list[dict] = []
    for frame in frames:
        accept_device(spec, str(frame["device"]))
        accepted.append(frame)
    return accepted, median_arrival(accepted)


def draw_arrival_chart(report: dict):
    """Paired bars. CPU-only names carry a star. Pending is vertical and has no bar."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    methods = report["methods"]
    labels = []
    for row in methods:
        spec = method_by_name(row["method"])
        labels.append(spec.tick_label())
    count = len(methods)
    x = np.arange(count, dtype=np.float64)
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(12.0, count * 0.72), 6.2))
    original_heights = []
    optimized_x = []
    optimized_heights = []
    for index, row in enumerate(methods):
        original = row.get("original", {})
        status = original.get("status")
        median = original.get("median_policy_arrival_seconds")
        if status == "incomplete" or median is None:
            word = "incomplete" if status == "incomplete" else None
            if word is not None:
                ax.text(x[index] - width / 2.0, 0.0, word, rotation=90, va="bottom", ha="center", fontsize=8, color="0.35")
        else:
            original_heights.append((x[index] - width / 2.0, float(median)))
        optimized = row.get("optimized")
        if isinstance(optimized, (int, float)) and not isinstance(optimized, bool):
            optimized_x.append(x[index] + width / 2.0)
            optimized_heights.append(float(optimized))
        else:
            ax.text(
                x[index] + width / 2.0,
                0.0,
                "Pending",
                rotation=90,
                va="bottom",
                ha="center",
                fontsize=8,
                color="0.35",
            )
    if original_heights:
        ax.bar(
            [item[0] for item in original_heights],
            [item[1] for item in original_heights],
            width=width,
            label="original",
            color="#3c6e9f",
        )
    if optimized_heights:
        ax.bar(optimized_x, optimized_heights, width=width, label="real-time optimized", color="#d17a22")
    budget = float(report.get("budget_s", REFERENCE_BUDGET_S))
    ax.axhline(budget, color="0.2", linestyle="--", linewidth=1.0, label="SmolVLA Model Call Budget")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Median policy arrival time (s), frames 2–8")
    ax.set_xlabel(ASIDE)
    scene = report.get("scene", "")
    spp = report.get("samples_per_pixel")
    resolution = report.get("resolution")
    denoise = report.get("denoise")
    details = []
    if resolution:
        details.append(str(resolution))
    if denoise is True:
        details.append("denoised")
    elif denoise is False:
        details.append("denoising off")
    if spp is not None:
        details.append(f"{int(spp)} samples per pixel")
    detail_text = f", {', '.join(details)}" if details else ""
    ax.set_title(f"{scene}: time until the measurement is in the policy observation{detail_text}")
    ax.legend(frameon=False)
    fig.subplots_adjust(bottom=0.34, top=0.88)
    return fig
