"""Turn saved profile passes into budgets, tables and PNG charts (``<run>/report/profile/``).

Inputs are the files ``eval.profile`` wrote under ``<run>/profile/``. Every
number in the report comes from those files; nothing is re-measured here.

Budgets (see docs/profiling.md):

- ``T_phys``  physics tick, ``PHYSICS_DT`` (simulator cost, not a real-time target)
- ``T_step``  one action plays out, ``1 / CONTROL_HZ``
- ``T_chunk`` one chunk plays out, ``Ta / CONTROL_HZ`` (Ta = executed actions per chunk)
- ``T_fwd``   forward-pass budget after the observation is ready, ``POLICY_BUDGET_S``

Gap metrics per policy and stack:

- synchronous stall  = T_sense_stack + T_obs + T_fwd (the arm waits this long at each chunk boundary)
- asynchronous headroom = T_chunk - (T_sense_stack + T_obs + T_fwd) (negative: the queue drains first)
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sensor_sim.envs.timing import CONTROL_HZ, PHYSICS_DT, POLICY_BUDGET_S, action_steps_for_policy
from sensor_sim.stacks import read_run_json
from sensor_sim.utils.events import event_line
from sensor_sim.utils.profiler import describe, read_collapsed

SENSORS = ("polarization", "stereo", "itof", "events", "imu")
SENSOR_LABEL = {
    "polarization": "Polarization",
    "stereo": "Stereo pair",
    "itof": "iToF",
    "events": "Events",
    "imu": "IMU",
    "rgb": "RGB\n(plain render)",
}
# Sensors each policy reads (its training condition).
POLICY_SENSORS = {"act": SENSORS, "diffusion": SENSORS, "smolvla": ("rgb",)}
POLICY_LABEL = {"act": "ACT", "diffusion": "Diffusion", "smolvla": "SmolVLA"}

# Reference rates from the papers each policy was deployed with. Drawn as
# reference lines only; never used as pass/fail. Period = time per policy call.
EXTERNAL_REFERENCES = {
    # Read from the papers' full text on 2026-12-10. Reference lines only, never pass/fail.
    "act": {
        "source": "Zhao et al. 2023, arXiv:2304.13705 (ACT/ALOHA): 50 Hz control, chunk k=100, "
        "policy queried every timestep with temporal ensembling, ~0.01 s inference on an RTX 2080 Ti",
        "url": "https://arxiv.org/abs/2304.13705",
        "control_hz": 50.0,
        "call_period_s": 1.0 / 50.0,
        "inference_s": 0.01,
    },
    "diffusion": {
        "source": "Chi et al. 2023, arXiv:2303.04137 (Diffusion Policy): 10 Hz real-robot policy, "
        "Ta=8 found best for most tasks, 10 DDIM steps give 0.1 s latency on an RTX 3080",
        "url": "https://arxiv.org/abs/2303.04137",
        "control_hz": 10.0,
        "call_period_s": 8.0 / 10.0,
        "inference_s": 0.1,
    },
    "smolvla": {
        "source": "Shukor et al. 2025, arXiv:2506.01844 (SmolVLA): chunk n=50, 10 flow-matching steps, "
        "asynchronous inference; the paper states no control rate or inference latency",
        "url": "https://arxiv.org/abs/2506.01844",
        "control_hz": None,
        "call_period_s": None,
        "inference_s": None,
    },
    "franka_fci": {"source": "Franka Control Interface: 1 kHz torque/impedance loop", "period_s": 0.001},
}

# Chart ink and categorical slots (validated: dataviz reference palette, light mode).
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
APPROXIMATE = "#257de0"  # slot 1
PHYSICAL = "#f47230"  # slot 2
POLICY = "#00b894"  # slot 3
ACTION = "#f2a600"  # slot 4
OTHER = "#ee7fac"  # slot 5
VERSION_COLOR = {"approximate": APPROXIMATE, "physical": PHYSICAL}
# White backing so a value label stays readable where it crosses a budget line.
LABEL_BOX = {"boxstyle": "square,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.9}


# ---------------------------------------------------------------------------
# Loading


def _load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return read_run_json(path)


def _median(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return float(np.median(values)) if values else None


def budgets(policies: tuple[str, ...]) -> dict:
    return {
        "definitions": {
            "T_phys": "physics tick (simulator cost, not a real-time target)",
            "T_step": "one action plays out (action consumption)",
            "T_chunk": "Ta actions play out (chunk consumption); sensing + inference must fit here to avoid stalls",
            "T_fwd": "forward-pass budget after a complete observation (POLICY_BUDGET_S)",
            "sync_stall": "T_sense_stack + T_obs + T_fwd: the arm waits this long at each chunk boundary",
            "async_headroom": "T_chunk - (T_sense_stack + T_obs + T_fwd): negative means the action queue drains",
        },
        "T_phys_s": PHYSICS_DT,
        "T_step_s": 1.0 / CONTROL_HZ,
        "T_fwd_s": POLICY_BUDGET_S,
        "control_hz": CONTROL_HZ,
        "per_policy": {
            policy: {"Ta": action_steps_for_policy(policy), "T_chunk_s": action_steps_for_policy(policy) / CONTROL_HZ}
            for policy in policies
        },
        "external_references": EXTERNAL_REFERENCES,
    }


# Sensors that read another sensor's render instead of making their own.
READS_RENDER = {"physical": {"itof": "rgb"}, "approximate": {"polarization": "rgb", "itof": "rgb"}}


def sensor_table(isolated: dict) -> dict[str, dict[str, dict]]:
    """Per stack and sensor: stats of the seconds to produce one measurement.

    Each entry is the sensor's standalone cost: its renders, its encode, and
    the render it reads (``READS_RENDER``). ``rgb`` is the centre-view plain
    render plus the resize into policy tensors, which is what an RGB-only
    platform pays. ``stack`` counts every render once, plus the resize.
    """
    samples: dict[str, dict[str, list[float]]] = {"physical": defaultdict(list), "approximate": defaultdict(list)}
    for row in isolated.get("snapshots", []):
        for version, values in row["sensors"].items():
            pack = float(row["pack"].get(version, 0.0))
            shared = READS_RENDER.get(version, {})
            for sensor, seconds in values.items():
                if sensor in ("pack", "rgb"):
                    continue
                extra = float(values.get(shared[sensor], 0.0)) if sensor in shared else 0.0
                samples[version][sensor].append(float(seconds) + extra)
            if "rgb" in values:
                samples[version]["rgb"].append(float(values["rgb"]) + pack)
            samples[version]["pack"].append(pack)
            stack = sum(float(values.get(sensor, 0.0)) for sensor in ("rgb", *SENSORS)) + pack
            samples[version]["stack"].append(stack)
    return {
        version: {sensor: describe(values) for sensor, values in table.items()} for version, table in samples.items()
    }


def forward_table(isolated: dict) -> dict[str, dict[str, dict]]:
    """Per policy and stack: stats of observation_batch, forward, and (SmolVLA) worker forward and IPC."""
    grouped: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in isolated.get("snapshots", []):
        for policy, per_version in row.get("forwards", {}).items():
            for version, samples in per_version.items():
                for sample in samples:
                    for key, value in sample.items():
                        grouped[policy][version][key].append(float(value))
    return {
        policy: {version: {key: describe(values) for key, values in keys.items()} for version, keys in versions.items()}
        for policy, versions in grouped.items()
    }


def gap_table(sensors: dict, forwards: dict, policies: tuple[str, ...]) -> dict:
    """Synchronous stall and asynchronous headroom per policy and stack, from medians."""
    rows = {}
    for policy in policies:
        ta = action_steps_for_policy(policy)
        t_chunk = ta / CONTROL_HZ
        rows[policy] = {}
        for version in ("approximate", "physical"):
            needed = POLICY_SENSORS.get(policy, SENSORS)
            table = sensors.get(version, {})
            if needed == ("rgb",):
                sense = (table.get("rgb") or {}).get("median_s")
            else:
                sense = (table.get("stack") or {}).get("median_s")
            fwd = ((forwards.get(policy) or {}).get(version) or {}).get("forward_s", {}).get("median_s")
            obs = ((forwards.get(policy) or {}).get(version) or {}).get("observation_batch_s", {}).get("median_s")
            if sense is None or fwd is None or obs is None:
                continue
            total = sense + obs + fwd
            rows[policy][version] = {
                "T_sense_s": sense,
                "T_obs_s": obs,
                "T_fwd_s": fwd,
                "sync_stall_s": total,
                "T_chunk_s": t_chunk,
                "async_headroom_s": t_chunk - total,
                "x_T_step": total / (1.0 / CONTROL_HZ),
                "x_T_chunk": total / t_chunk,
                "fwd_x_T_fwd": fwd / POLICY_BUDGET_S,
                "fits_chunk": int(total <= t_chunk),
            }
    return rows


def closed_loop_table(profile_dir: Path) -> dict:
    out = {}
    for path in sorted((profile_dir / "spans").glob("closed_loop_*/closed_loop.json")):
        record = read_run_json(path)
        replans = record.get("replans", [])
        steps_wall = [row["wall_s"] for row in record.get("steps_wall", [])]
        out[f"{record['policy']}_{record['version']}"] = {
            "policy": record["policy"],
            "version": record["version"],
            "steps": record["steps"],
            "wall_s": record["wall_s"],
            "sim_time_s": record["sim_time_s"],
            "realtime_factor": record["realtime_factor"],
            "control_step_wall": describe(steps_wall),
            "control_step_sim": describe([row["sim_s"] for row in record.get("steps_wall", [])]),
            "stall": describe([row["stall_s"] for row in replans]),
            "age": describe([row["age_s"] for row in replans]),
            "forward": describe([row["forward_s"] for row in replans]),
            "waited_for_complete_fraction": float(np.mean([row["waited_for_complete"] for row in replans]))
            if replans
            else None,
            "replans": len(replans),
            "timeline": str(path.parent / "timeline.json"),
        }
    return out


# ---------------------------------------------------------------------------
# Charts


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 8,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "savefig.dpi": 200,
            "savefig.facecolor": "white",
        }
    )
    return plt


def _ms(seconds: float) -> str:
    ms = seconds * 1e3
    if ms >= 10000:
        return f"{ms / 1e3:.1f} s"
    if ms >= 1000:
        return f"{ms / 1e3:.2f} s"
    if ms >= 10:
        return f"{ms:.0f} ms"
    if ms >= 1:
        return f"{ms:.1f} ms"
    return f"{ms * 1e3:.0f} µs"


def _budget_lines(axis, lines: list[tuple[float, str]], *, horizontal: bool = True) -> None:
    for value, label in lines:
        if horizontal:
            axis.axhline(value, color=INK_2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
            axis.annotate(
                label,
                xy=(1.0, value),
                xycoords=("axes fraction", "data"),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=7,
                color=INK_2,
            )
        else:
            axis.axvline(value, color=INK_2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    if horizontal or not lines:
        return
    # Vertical lines: labels go in an empty band above the bars, never across them.
    # Lines close together step through three label rows.
    low, high = axis.get_ylim()
    if axis.yaxis_inverted():
        axis.set_ylim(low + 0.3 * (low - high), high)
    else:
        axis.set_ylim(low, high + 0.3 * (high - low))
    log = axis.get_xscale() == "log"
    largest = max(value for value, _label in lines)
    row, previous = 0, None
    for value, label in sorted(lines):
        close = previous is not None and (
            value / previous < 3.0 if log and previous > 0 else value - previous < 0.2 * largest
        )
        row = (row + 1) % 3 if close else 0
        previous = value
        axis.annotate(
            label,
            xy=(value, 0.985 - 0.07 * row),
            xycoords=("data", "axes fraction"),
            xytext=(3, 0),
            textcoords="offset points",
            va="top",
            ha="left",
            fontsize=7,
            color=INK_2,
            bbox=LABEL_BOX,
        )


def _multiple(value: float) -> str:
    if value >= 10:
        return f"{value:.0f}×"
    if value >= 0.1:
        return f"{value:.1f}×"
    return f"{value:.2g}×"


def _legend_above(axis, **kwargs) -> None:
    axis.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2, fontsize=7, **kwargs)


def _caption(figure, text: str) -> None:
    figure.text(0.01, 0.01, text, fontsize=6.5, color=INK_2, ha="left", va="bottom", wrap=True)


def chart_sensor_gap(sensors: dict, out: Path, spp: int) -> Path:
    """Approximate vs physical seconds per sensor, log axis, with the repo budgets."""
    plt = _plt()
    names = ["rgb", *SENSORS]
    figure, axis = plt.subplots(figsize=(8.0, 4.4))
    width = 0.38
    x = np.arange(len(names))
    for offset, version in ((-width / 2 - 0.01, "approximate"), (width / 2 + 0.01, "physical")):
        values = [((sensors.get(version) or {}).get(name) or {}).get("median_s") for name in names]
        p95 = [((sensors.get(version) or {}).get(name) or {}).get("p95_s") for name in names]
        heights = [v if v else np.nan for v in values]
        bars = axis.bar(x + offset, heights, width, color=VERSION_COLOR[version], label=version, zorder=2)
        errors = [
            [0 if v is None else 0 for v in values],
            [0 if (v is None or q is None) else max(0.0, q - v) for v, q in zip(values, p95, strict=True)],
        ]
        axis.errorbar(x + offset, heights, yerr=errors, fmt="none", ecolor=INK_2, elinewidth=0.7, capsize=2, zorder=3)
        for bar, value in zip(bars, values, strict=True):
            if value:
                multiple = value / (1.0 / CONTROL_HZ)
                text = _ms(value) + (f"\n{_multiple(multiple)} T_step" if multiple >= 2 else "")
                axis.annotate(
                    text,
                    xy=(bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color=INK,
                    bbox=LABEL_BOX,
                )
    axis.set_yscale("log")
    axis.set_xticks(x, [SENSOR_LABEL[name] for name in names])
    axis.set_ylabel("seconds to produce one measurement (median, whisker = p95)")
    axis.set_title(f"Measurement generation time per sensor, kitchen1 ({spp} spp)", loc="left", pad=24)
    _budget_lines(
        axis,
        [
            (PHYSICS_DT, "T_phys 2 ms"),
            (POLICY_BUDGET_S, "T_step = T_fwd 50 ms"),
            (8 / CONTROL_HZ, "T_chunk 400 ms"),
        ],
    )
    _legend_above(axis, ncols=2)
    axis.grid(axis="x", visible=False)
    _caption(
        figure,
        "Isolated phase: each stage runs alone with CUDA synchronized. Sensor time = its Mitsuba renders "
        "+ its encode (VisionSIM or analytic) + any render it reads (iToF reads the RGB render; approximate polarization too). "
        "RGB = plain centre render + resize. IMU has no render.",
    )
    figure.tight_layout(rect=(0, 0.05, 0.93, 1))
    path = out / "sensor_gap.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def chart_policy_forward(forwards: dict, out: Path) -> Path:
    """Median forward time per policy and stack, with the 50 ms budget and SmolVLA IPC split."""
    plt = _plt()
    policies = [p for p in ("act", "diffusion", "smolvla") if p in forwards]
    figure, axis = plt.subplots(figsize=(7.0, 4.0))
    rows = []
    for policy in policies:
        for version in ("approximate", "physical"):
            stats = forwards[policy].get(version) or {}
            if "forward_s" not in stats:
                continue
            rows.append((policy, version, stats))
    y = np.arange(len(rows))[::-1]
    for position, (policy, _version, stats) in zip(y, rows, strict=True):
        total = stats["forward_s"]["median_s"]
        obs = stats.get("observation_batch_s", {}).get("median_s", 0.0)
        left = 0.0
        segments = [("obs batch", obs, OTHER)]
        if policy == "smolvla" and "worker_forward_s" in stats:
            worker = stats["worker_forward_s"]["median_s"]
            segments += [("network (worker)", worker, POLICY), ("IPC + pre/post", max(0.0, total - worker), ACTION)]
        else:
            segments += [("network", total, POLICY)]
        for _label, value, color in segments:
            axis.barh(position, value, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.0, zorder=2)
            left += value
        axis.annotate(
            _ms(obs + total) + f"  ({_multiple(total / POLICY_BUDGET_S)} T_fwd)",
            xy=(left, position),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=INK,
            bbox=LABEL_BOX,
        )
    axis.set_yticks(y, [f"{POLICY_LABEL[p]} · {v}" for p, v, _ in rows])
    axis.set_xlabel("seconds per chunk (median)")
    axis.set_title("Policy forward pass per action chunk", loc="left", pad=24)
    _budget_lines(axis, [(POLICY_BUDGET_S, "T_fwd 50 ms")], horizontal=False)
    from matplotlib.patches import Patch

    _legend_above(
        axis,
        handles=[
            Patch(color=OTHER, label="observation → batch"),
            Patch(color=POLICY, label="network"),
            Patch(color=ACTION, label="SmolVLA IPC + pre/post"),
        ],
        ncols=3,
    )
    axis.grid(axis="y", visible=False)
    axis.set_xlim(0, max(POLICY_BUDGET_S * 1.25, axis.get_xlim()[1] * 1.25))
    _caption(
        figure,
        "CUDA-synchronized predict_action_chunk. Diffusion = 1 encoder pass + 8 denoising steps. "
        "SmolVLA runs in a LeRobot worker: network = its predict_action_chunk (10 flow steps), rest = transfer.",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    path = out / "policy_forward.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def chart_chunk_budget(gaps: dict, sensors: dict, out: Path) -> list[Path]:
    """Per policy: stacked sense + obs + forward against T_chunk, for RGB-only, approximate and physical observations."""
    plt = _plt()
    paths = []
    for policy, rows in gaps.items():
        if not rows:
            continue
        figure, axis = plt.subplots(figsize=(7.0, 3.6))
        labels, items = [], []
        rgb = (sensors.get("approximate") or {}).get("rgb")
        approximate_row = rows.get("approximate")
        if rgb and approximate_row and policy != "smolvla":
            labels.append("RGB-only observation")
            items.append((rgb["median_s"], approximate_row["T_obs_s"], approximate_row["T_fwd_s"]))
        for version in ("approximate", "physical"):
            row = rows.get(version)
            if row:
                labels.append(f"{version} {'RGB' if policy == 'smolvla' else 'all sensors'}")
                items.append((row["T_sense_s"], row["T_obs_s"], row["T_fwd_s"]))
        y = np.arange(len(items))[::-1]
        for position, (sense, obs, fwd) in zip(y, items, strict=True):
            left = 0.0
            for value, color in (
                (sense, PHYSICAL if "physical" in labels[len(y) - 1 - position] else APPROXIMATE),
                (obs, OTHER),
                (fwd, POLICY),
            ):
                axis.barh(
                    position, value, left=left, height=0.6, color=color, edgecolor="white", linewidth=1.0, zorder=2
                )
                left += value
            t_chunk = action_steps_for_policy(policy) / CONTROL_HZ
            axis.annotate(
                f"{_ms(left)}  = {_multiple(left / t_chunk)} T_chunk",
                xy=(left, position),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=7,
                color=INK,
                bbox=LABEL_BOX,
            )
        axis.set_xscale("log")
        axis.set_yticks(y, labels)
        axis.set_xlabel("seconds from snapshot to a ready action chunk (median, log scale)")
        axis.set_title(
            f"{POLICY_LABEL.get(policy, policy)}: sensing + inference vs. chunk consumption", loc="left", pad=24
        )
        t_chunk = action_steps_for_policy(policy) / CONTROL_HZ
        reference = EXTERNAL_REFERENCES.get(policy, {})
        lines = [(1.0 / CONTROL_HZ, "T_step 50 ms"), (t_chunk, f"T_chunk {t_chunk * 1e3:.0f} ms")]
        if reference.get("call_period_s"):
            lines.append((reference["call_period_s"], f"published call period {_ms(reference['call_period_s'])}"))
        if reference.get("inference_s"):
            lines.append((reference["inference_s"], f"published inference {_ms(reference['inference_s'])}"))
        _budget_lines(axis, lines, horizontal=False)
        from matplotlib.patches import Patch

        _legend_above(
            axis,
            handles=[
                Patch(color=APPROXIMATE, label="sense (approximate)"),
                Patch(color=PHYSICAL, label="sense (physical)"),
                Patch(color=OTHER, label="obs → batch"),
                Patch(color=POLICY, label="forward"),
            ],
            ncols=4,
        )
        axis.grid(axis="y", visible=False)
        # Bars start at zero; a fixed 1 ms floor keeps a short first segment visible on the log axis.
        axis.set_xlim(left=1e-3, right=axis.get_xlim()[1] * 3)
        _caption(
            figure,
            f"Ta = {action_steps_for_policy(policy)} actions at {CONTROL_HZ} Hz. Sensors render serially on one GPU. "
            f"Published reference: {reference.get('source', 'n/a')}.",
        )
        figure.tight_layout(rect=(0, 0.06, 1, 1))
        path = out / f"chunk_budget_{policy}.png"
        figure.savefig(path)
        plt.close(figure)
        paths.append(path)
    return paths


# Flamegraph -----------------------------------------------------------------


def _short(frame: str) -> str:
    """``func (path/file.py:12)`` -> ``func (file.py)``; native frames keep their symbol."""
    name, _, where = frame.partition(" (")
    if where:
        file = where.rstrip(")").split(":")[0].split("/")[-1]
        return f"{name} ({file})"
    if "<" in name and "::" in name:
        name = name.split("<")[0]
    return name


def _category(stack: tuple[str, ...]) -> str:
    """Colour group of a frame from its own name and its ancestors (span names or sampled frames)."""
    frames = [frame.lower() for frame in stack]
    text = ";".join(frames)
    sensing = any(f.startswith("sense") for f in frames) or any(
        k in text
        for k in ("mitsuba", "drjit", "optix", "jitc_", "visionsim", "measure_pair", "render_rgb", "render_wrist")
    )
    if sensing:
        if "approximate" in frames or "sense (approximate)" in frames or "approximate_" in text:
            return "approximate"
        return "physical"
    if any(f.startswith("policy") or "forward" in f for f in frames) or any(
        k in text for k in ("torch", "smolvla", "predict_action", "aten::", "cudnn", "gemm")
    ):
        return "policy"
    if any(f in ("act", "env.step", "sim", "packet") or "× action" in f for f in frames) or any(
        k in text for k in ("isaac", "physx", "omni.", "carb", "env.step")
    ):
        return "action"
    return "other"


CATEGORY_COLOR = {"physical": PHYSICAL, "approximate": APPROXIMATE, "policy": POLICY, "action": ACTION, "other": OTHER}
CATEGORY_LABEL = {
    "physical": "physical sensing",
    "approximate": "approximate sensing",
    "policy": "policy",
    "action": "simulation / action",
    "other": "other",
}


def _tree(lines: dict[str, float], *, max_depth: int = 40, transform=None) -> dict:
    root: dict = {"name": "all", "value": 0.0, "children": {}}
    for stack, value in lines.items():
        frames = [frame for frame in stack.split(";") if frame]
        if transform is not None:
            frames = transform(frames)
        if not frames or value <= 0:
            continue
        node = root
        node["value"] += value
        for frame in frames[:max_depth]:
            child = node["children"].setdefault(frame, {"name": frame, "value": 0.0, "children": {}})
            child["value"] += value
            node = child
    return root


def chart_flame(
    lines: dict[str, float],
    path: Path,
    title: str,
    *,
    unit_seconds: float = 1e-6,
    caption: str = "",
    min_fraction: float = 0.004,
    max_depth: int = 40,
    transform=None,
    shorten: bool = True,
) -> Path | None:
    """Icicle-style flamegraph (root at the bottom) from collapsed stacks; widths are time."""
    from matplotlib.patches import Rectangle

    tree = _tree(lines, max_depth=max_depth, transform=transform)
    total = tree["value"]
    if total <= 0:
        return None
    plt = _plt()
    rects = []

    def walk(node, x0, depth, stack):
        x = x0
        for child in sorted(node["children"].values(), key=lambda item: -item["value"]):
            width = child["value"] / total
            if width < min_fraction:
                x += width
                continue
            here = (*stack, child["name"])
            rects.append((x, depth, width, child, here))
            walk(child, x, depth + 1, here)
            x += width

    walk(tree, 0.0, 0, ())
    depth = max((r[1] for r in rects), default=0) + 1
    height_in = min(12.0, 1.2 + 0.24 * depth)
    figure, axis = plt.subplots(figsize=(12.0, height_in))
    for x, level, width, node, stack in rects:
        color = CATEGORY_COLOR[_category(tuple(part.lower() for part in stack))]
        axis.add_patch(
            Rectangle((x, level), width, 0.92, facecolor=color, edgecolor="white", linewidth=0.8, alpha=0.95)
        )
        seconds = node["value"] * unit_seconds
        label = _short(node["name"]) if shorten else node["name"]
        text = f"{label}  {_ms(seconds)} ({100 * node['value'] / total:.1f}%)"
        max_chars = int(width * 12.0 * 72 / 5.2)  # ~5.2 pt per char at 7 pt
        if max_chars >= 6:
            if len(text) > max_chars:
                text = text[: max_chars - 1] + "…"
            axis.text(x + 0.002, level + 0.46, text, fontsize=6.5, va="center", ha="left", color=INK, clip_on=True)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, depth)
    axis.set_yticks([])
    axis.set_xticks(np.linspace(0, 1, 6), [_ms(total * unit_seconds * f) for f in np.linspace(0, 1, 6)])
    axis.grid(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_visible(False)
    axis.set_title(title, loc="left")
    from matplotlib.patches import Patch

    used = []
    for _x, _l, _w, _n, stack in rects:
        category = _category(tuple(part.lower() for part in stack))
        if category not in used:
            used.append(category)
    axis.legend(
        handles=[Patch(color=CATEGORY_COLOR[c], label=CATEGORY_LABEL[c]) for c in CATEGORY_COLOR if c in used],
        loc="upper right",
        ncols=len(used),
        bbox_to_anchor=(1.0, 1.08),
        fontsize=7,
    )
    if caption:
        _caption(figure, caption)
    figure.tight_layout(rect=(0, 0.04 if caption else 0, 1, 1))
    figure.savefig(path)
    plt.close(figure)
    return path


def cycle_lines(isolated: dict, collapsed: dict[str, float], policy: str, version: str) -> dict[str, float]:
    """Collapsed stacks of one chunk cycle: one sense of ``version``, one forward, Ta x (packet + env.step).

    Isolated-phase spans repeat stages different numbers of times; each line is
    divided by its stage count, then the action stages are scaled to Ta.
    """
    snapshots = max(1, len(isolated.get("snapshots", [])))
    repeats = max(1, int(isolated.get("forward_repeats", 1)))
    steps = max(1, int(isolated.get("steps", 1)))
    ta = action_steps_for_policy(policy)
    out: dict[str, float] = defaultdict(float)
    for stack, value in collapsed.items():
        frames = stack.split(";")
        if frames[:1] != ["control_step"]:
            continue
        rest = frames[1:]
        if not rest:
            continue
        if rest[0] == "sense":
            if len(rest) >= 2 and rest[1] in ("approximate", "physical") and rest[1] != version:
                continue
            if len(rest) >= 2 and rest[1] == "compare":
                continue
            out[";".join(["chunk_cycle", f"sense ({version})", *rest[1:]])] += value / snapshots
        elif rest[0] == "policy":
            if rest[1:3] != [policy, version]:
                continue
            out[";".join(["chunk_cycle", f"policy forward ({POLICY_LABEL.get(policy, policy)})", *rest[3:]])] += (
                value / (snapshots * repeats)
            )
        elif rest[0] in ("act", "sim"):
            out[";".join(["chunk_cycle", f"{ta} × action", *rest])] += value * ta / steps
    return dict(out)


def chart_timeline(closed_loop_dir: Path, out: Path) -> Path | None:
    """Gantt of one closed-loop run: action consumption, sensor renders, policy, with stalls shaded."""
    timeline = _load(closed_loop_dir / "timeline.json")
    record = _load(closed_loop_dir / "closed_loop.json")
    if not timeline or not record:
        return None
    plt = _plt()
    lanes = [
        ("action_chunk", "action (env.step)", ACTION),
        ("policy", "policy forward", POLICY),
        ("stereo_physical", "stereo renders", PHYSICAL),
        ("other_sensors_physical", "other renders", PHYSICAL),
        ("stereo_approximate", "stereo renders", APPROXIMATE),
        ("other_sensors_approximate", "other renders", APPROXIMATE),
        ("sensor_encode", "encode + pack (CPU)", PHYSICAL if record.get("version") == "physical" else APPROXIMATE),
    ]
    present = {row["lane"] for row in timeline["intervals"]}
    lanes = [lane for lane in lanes if lane[0] in present]
    figure, axis = plt.subplots(figsize=(11.0, 1.2 + 0.45 * len(lanes)))
    for index, (lane, _label, color) in enumerate(lanes):
        spans = [(row["t0"], row["duration_s"]) for row in timeline["intervals"] if row["lane"] == lane]
        axis.broken_barh(spans, (index - 0.38, 0.76), facecolors=color, edgecolor="white", linewidth=0.3)
    # Shade wall time with no action running: the arm is waiting.
    actions = sorted(
        (row["t0"], row["t1"])
        for row in timeline["intervals"]
        if row["lane"] == "action_chunk" and "step_" in row["name"]
    )
    for (_s0, end), (start, _e1) in zip(actions, actions[1:], strict=False):
        if start - end > 1.0 / CONTROL_HZ:
            axis.axvspan(end, start, color=GRID, alpha=0.6, zorder=0, linewidth=0)
    axis.set_yticks(range(len(lanes)), [label for _lane, label, _c in lanes])
    axis.invert_yaxis()
    axis.set_xlabel("wall-clock seconds")
    factor = record.get("realtime_factor") or 0.0
    axis.set_title(
        f"{POLICY_LABEL.get(record['policy'], record['policy'])}, {record['version']} sensors: closed loop, "
        f"{record['steps']} actions = {record['sim_time_s']:.1f} s of simulated time in {record['wall_s']:.1f} s "
        f"wall ({factor:.2f}× real time)",
        loc="left",
        fontsize=9,
    )
    axis.grid(axis="y", visible=False)
    _caption(
        figure,
        "Gray: no action is executing for longer than one 50 ms slot. The main loop is rendering, encoding, "
        "or running the policy instead.",
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path = out / f"realtime_timeline_{record['policy']}_{record['version']}.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def chart_realtime(closed: dict, out: Path) -> Path | None:
    """Wall time per 50 ms of simulated time in closed loop, per policy and stack."""
    if not closed:
        return None
    plt = _plt()
    keys = list(closed)
    figure, axis = plt.subplots(figsize=(7.0, 0.9 + 0.45 * len(keys)))
    y = np.arange(len(keys))[::-1]
    for position, key in zip(y, keys, strict=True):
        row = closed[key]
        factor = row["realtime_factor"]
        if not factor:
            continue
        wall = 1.0 / CONTROL_HZ / factor
        color = VERSION_COLOR[row["version"]]
        axis.barh(position, wall, height=0.6, color=color, zorder=2)
        axis.annotate(
            f"{_ms(wall)}  (real-time factor {factor:.2f}×)",
            xy=(wall, position),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=INK,
            bbox=LABEL_BOX,
        )
    axis.set_yticks(y, [f"{POLICY_LABEL.get(closed[k]['policy'], k)} · {closed[k]['version']}" for k in keys])
    axis.set_xlabel("wall seconds per 50 ms of simulated time")
    axis.set_title("Closed loop: wall time per 50 ms of simulated time")
    _budget_lines(axis, [(1.0 / CONTROL_HZ, "real time: 50 ms")], horizontal=False)
    axis.grid(axis="y", visible=False)
    axis.set_xlim(right=axis.get_xlim()[1] * 1.6)
    _caption(
        figure,
        "Total wall time / total simulated time: Isaac env.step, the stream's renders and encodes, and the policy. "
        "This is simulator throughput; the chunk-budget charts isolate the sensing gap.",
    )
    figure.tight_layout(rect=(0, 0.1, 1, 1))
    path = out / "realtime_closed_loop.png"
    figure.savefig(path)
    plt.close(figure)
    return path


# Nsight Systems -----------------------------------------------------------


def _csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def _col(row: dict, *needles: str) -> str | None:
    for key in row:
        lowered = key.lower()
        if all(needle in lowered for needle in needles):
            return key
    return None


def _end(row: dict, start: str | None, duration: str | None) -> float | None:
    try:
        return float(row.get(start, "")) + float(row.get(duration, ""))
    except (TypeError, ValueError):
        return None


def _stage_intervals(ranges: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Merge the nested ranges of each stage, so ``render`` and the ``mi.render`` inside it count once.

    A range that only holds other stages, such as ``sense``, is left out.
    """
    merged: list[tuple[float, float, str]] = []
    for stage in {item[2] for item in ranges}:
        current: tuple[float, float] | None = None
        for start, end in sorted(item[:2] for item in ranges if item[2] == stage):
            if current is not None and start < current[1]:
                current = (current[0], max(current[1], end))
                continue
            if current is not None:
                merged.append((*current, stage))
            current = (start, end)
        if current is not None:
            merged.append((*current, stage))
    # A parent comes before the stage it holds, also when both cover the same time.
    merged.sort(key=lambda item: (item[0], -item[1], item[2].count("/")))
    kept = []
    for index, item in enumerate(merged):
        following = merged[index + 1] if index + 1 < len(merged) else None
        if following is None or following[0] >= item[1]:
            kept.append(item)
    return kept


def chart_gpu_timeline(nsys_dir: Path, out: Path) -> tuple[Path | None, dict]:
    """GPU kernel time inside each top-level NVTX stage, plus a timeline excerpt."""
    ranges = _csv_rows(next(iter(sorted(nsys_dir.glob("stats_nvtx_pushpop_trace*.csv"))), Path("/nonexistent")))
    kernels = _csv_rows(next(iter(sorted(nsys_dir.glob("stats_cuda_gpu_trace*.csv"))), Path("/nonexistent")))
    if not ranges or not kernels:
        return None, {}
    r_start = _col(ranges[0], "start")
    r_end = _col(ranges[0], "end")
    r_name = _col(ranges[0], "name") or _col(ranges[0], "range")
    k_start = _col(kernels[0], "start")
    k_dur = _col(kernels[0], "duration")
    k_name = _col(kernels[0], "name")
    if not all((r_start, r_end, r_name, k_start, k_dur)):
        return None, {}
    stage_ranges = []
    for row in ranges:
        name = str(row[r_name])
        # nsys prefixes the NVTX domain (":" for the default one). Dr.Jit ranges use their own domain.
        domain, _, name = name.rpartition(":") if ":" in name else ("", "", name)
        if domain:
            continue
        # Closed-loop sensing nests under the stall it causes; group it with isolated sensing.
        parts = [part for part in name.split("/") if part != "wait_for_observation"]
        if len(parts) < 2 or parts[0] != "control_step":
            continue
        if parts[1] == "sense" and len(parts) >= 4:
            stage = f"sense/{parts[2]}/{parts[3]}"
        elif parts[1] == "policy" and len(parts) >= 4:
            stage = f"policy/{parts[2]}/{parts[3]}"
        else:
            stage = parts[1]
        stage_ranges.append((float(row[r_start]), float(row[r_end]), stage))
    intervals = _stage_intervals(stage_ranges)
    # Nsight can stop recording kernels before the run ends. A stage after the last kernel has no GPU data,
    # and counting it as 0 % busy once made the renders look CPU-bound, so it is dropped.
    kernel_ends = [end for row in kernels if (end := _end(row, k_start, k_dur)) is not None]
    if not kernel_ends:
        return None, {}
    total = len(intervals)
    intervals = [item for item in intervals if item[1] <= max(kernel_ends)]
    dropped = total - len(intervals)
    event_line("profile_gpu_window", stages=len(intervals), dropped_after_last_kernel=dropped)
    if not intervals:
        return None, {}
    starts = np.asarray([item[0] for item in intervals])
    busy: dict[str, float] = defaultdict(float)
    wall: dict[str, float] = defaultdict(float)
    for start, end, stage in intervals:
        wall[stage] += (end - start) * 1e-9
    kernel_rows = []
    for row in kernels:
        try:
            start = float(row[k_start])
            duration = float(row[k_dur])
        except (TypeError, ValueError):
            continue
        index = int(np.searchsorted(starts, start, side="right")) - 1
        stage = "outside stages"
        if 0 <= index < len(intervals) and intervals[index][0] <= start <= intervals[index][1]:
            stage = intervals[index][2]
        busy[stage] += duration * 1e-9
        kernel_rows.append((start, duration, stage, str(row.get(k_name, "")) if k_name else ""))
    summary: dict[str, dict] = {
        stage: {"wall_s": wall.get(stage, 0.0), "gpu_busy_s": busy.get(stage, 0.0)}
        for stage in sorted(set(wall) | set(busy))
    }
    for value in summary.values():
        value["gpu_utilization"] = value["gpu_busy_s"] / value["wall_s"] if value["wall_s"] > 0 else None
    plt = _plt()
    stages = [s for s in summary if summary[s]["wall_s"] > 0]
    stages.sort(key=lambda s: -summary[s]["wall_s"])
    stages = stages[:14]
    figure, axis = plt.subplots(figsize=(8.0, 0.9 + 0.32 * len(stages)))
    y = np.arange(len(stages))[::-1]
    for position, stage in zip(y, stages, strict=True):
        row = summary[stage]
        color = (
            PHYSICAL
            if "/physical/" in stage
            else APPROXIMATE
            if "/approximate/" in stage
            else POLICY
            if stage.startswith("policy")
            else ACTION
        )
        axis.barh(position, row["wall_s"], height=0.62, color=color, alpha=0.35, zorder=2)
        axis.barh(position, row["gpu_busy_s"], height=0.62, color=color, zorder=3)
        util = row["gpu_utilization"] or 0.0
        axis.annotate(
            f"{_ms(row['wall_s'])} wall, GPU busy {100 * util:.0f}%",
            xy=(row["wall_s"], position),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=INK,
            bbox=LABEL_BOX,
        )
    axis.set_yticks(y, stages)
    axis.set_xscale("log")
    axis.set_xlabel(
        f"seconds summed while Nsight recorded kernels; {dropped} later stages dropped (light: wall, solid: GPU)"
    )
    axis.set_title("Nsight Systems: GPU busy time inside each stage", loc="left")
    axis.grid(axis="y", visible=False)
    axis.set_xlim(right=axis.get_xlim()[1] * 6)
    figure.tight_layout()
    path = out / "gpu_timeline.png"
    figure.savefig(path)
    plt.close(figure)
    return path, summary


# ---------------------------------------------------------------------------
# Report


def write_profile_report(config, run, scene: str, options) -> Path:
    from sensor_sim.eval.profile import profile_root

    profile_dir = profile_root(run)
    out = run.report / "profile"
    out.mkdir(parents=True, exist_ok=True)
    policies = tuple(options.policies)
    isolated = _load(profile_dir / "spans" / "isolated.json")
    record: dict = {"scene": scene, "spp": int(config.sensors.spp), "budgets": budgets(policies), "charts": []}
    pass_info = {name: _load(profile_dir / name / "pass.json") for name in ("spans", "torch", "pyspy", "nsys")}
    record["environment"] = {name: (info or {}).get("versions") for name, info in pass_info.items() if info}
    record["passes"] = _load(profile_dir / "passes.json")
    charts: list[Path | None] = []
    if isolated:
        sensors = sensor_table(isolated)
        forwards = forward_table(isolated)
        gaps = gap_table(sensors, forwards, policies)
        actions = isolated.get("actions", [])
        record.update(
            {
                "trained": isolated.get("trained"),
                "sensors": sensors,
                "forwards": forwards,
                "gaps": gaps,
                "action": {
                    "env_step": describe([row["env_step_s"] for row in actions]),
                    "env_step_sim": describe([row["sim_s"] for row in actions]),
                    "wall_per_sim": sum(row["env_step_s"] for row in actions)
                    / max(sum(row["sim_s"] for row in actions), 1e-9),
                    "packet": describe([row["packet_s"] for row in actions]),
                },
            }
        )
        charts.append(chart_sensor_gap(sensors, out, int(config.sensors.spp)))
        charts.append(chart_policy_forward(forwards, out))
        charts.extend(chart_chunk_budget(gaps, sensors, out))
        collapsed_path = profile_dir / "spans" / "isolated" / "spans.collapsed"
        if collapsed_path.is_file():
            collapsed = read_collapsed(collapsed_path)
            charts.append(
                chart_flame(
                    collapsed,
                    out / "flame_isolated_all.png",
                    "Span flamegraph, isolated phase (all stages, summed)",
                    caption="Widths are wall time with CUDA synchronized at span edges. "
                    "Sensing runs every few steps; each policy runs repeated forwards on both stacks.",
                )
            )
            mean_sim = float(np.mean([row["sim_s"] for row in actions])) if actions else 1.0 / CONTROL_HZ
            for policy in policies:
                for version in ("approximate", "physical"):
                    lines = cycle_lines(isolated, collapsed, policy, version)
                    charts.append(
                        chart_flame(
                            lines,
                            out / f"flame_{policy}_{version}.png",
                            f"One action-chunk cycle: {POLICY_LABEL.get(policy, policy)} on {version} sensors "
                            f"(sense once, infer once, play {action_steps_for_policy(policy)} actions)",
                            caption="Mean per stage from the isolated phase. The "
                            f"{action_steps_for_policy(policy)} env.step calls simulate "
                            f"{_ms(action_steps_for_policy(policy) * mean_sim)}. Running in step with the simulated "
                            "clock requires the whole bar to fit in that time when sensing and inference wait for "
                            "the chunk boundary.",
                            min_fraction=0.002,
                        )
                    )
    closed = closed_loop_table(profile_dir)
    record["closed_loop"] = closed
    charts.append(chart_realtime(closed, out))
    for folder in sorted((profile_dir / "spans").glob("closed_loop_*")):
        charts.append(chart_timeline(folder, out))
    # py-spy
    pyspy = profile_dir / "raw" / "pyspy" / "profile.txt"
    if pyspy.is_file():
        lines = read_collapsed(pyspy)
        rate = 100.0
        charts.append(
            chart_flame(
                lines,
                out / "pyspy_flame.png",
                "py-spy sampled flamegraph (Python + native frames), isolated phase under Isaac",
                unit_seconds=1.0 / rate,
                caption=f"Sampled at {rate:.0f} Hz across the process and the SmolVLA worker. "
                "Includes Isaac start-up and scene loading; the span flamegraphs isolate the steady state.",
                min_fraction=0.003,
                max_depth=60,
            )
        )
    # torch.profiler stacks
    torch_record = _load(profile_dir / "torch" / "torch.json")
    if torch_record:
        record["torch"] = torch_record
        for tag, files in torch_record.get("files", {}).items():
            for metric, short in (("self_cuda_time_total", "cuda"), ("self_cpu_time_total", "cpu")):
                path = files.get(metric)
                if not path or not Path(path).is_file():
                    continue
                charts.append(
                    chart_flame(
                        read_collapsed(Path(path)),
                        out / f"torch_flame_{tag}_{short}.png",
                        f"torch.profiler {short.upper()} self time: {tag.replace('_', ' ')} "
                        f"({torch_record.get('steps', 27) - 7} profiled forwards)",
                        unit_seconds=1e-6,
                        min_fraction=0.003,
                        max_depth=50,
                    )
                )
    # nsys
    nsys_dir = profile_dir / "raw" / "nsys"
    if nsys_dir.is_dir():
        path, gpu = chart_gpu_timeline(nsys_dir, out)
        charts.append(path)
        record["gpu_stages"] = gpu
    record["charts"] = [str(path) for path in charts if path is not None]
    (out / "budgets.json").write_text(json.dumps(record["budgets"], indent=2) + "\n", encoding="utf-8")
    (out / "profile_summary.json").write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    (out / "profile_summary.md").write_text(summary_markdown(record), encoding="utf-8")
    event_line("profile_report", out=str(out), charts=len(record["charts"]))
    return out


def summary_markdown(record: dict) -> str:
    lines = [f"# Timing profile: place_t, {record['scene']}", ""]
    b = record["budgets"]
    lines += [
        "## Budgets",
        "",
        "| Budget | Value | Meaning |",
        "|---|---|---|",
        f"| T_phys | {_ms(b['T_phys_s'])} | {b['definitions']['T_phys']} |",
        f"| T_step | {_ms(b['T_step_s'])} | {b['definitions']['T_step']} |",
        f"| T_fwd | {_ms(b['T_fwd_s'])} | {b['definitions']['T_fwd']} |",
    ]
    for policy, row in b["per_policy"].items():
        lines.append(
            f"| T_chunk ({policy}) | {_ms(row['T_chunk_s'])} | Ta = {row['Ta']}: {b['definitions']['T_chunk']} |"
        )
    lines.append("")
    sensors = record.get("sensors")
    if sensors:
        lines += [
            f"## Measurement generation per sensor (isolated phase, physical at {record['spp']} spp)",
            "",
            "| Sensor | Approximate median | Approximate p95 | Physical median | Physical p95 | Physical / T_step |",
            "|---|---|---|---|---|---|",
        ]
        for name in ("rgb", *SENSORS, "pack", "stack"):
            approximate = sensors.get("approximate", {}).get(name) or {}
            physical = sensors.get("physical", {}).get(name) or {}
            if not approximate and not physical:
                continue

            def cell(stats, key):
                return _ms(stats[key]) if stats.get(key) is not None else "n/a"

            multiple = f"{physical['median_s'] / b['T_step_s']:.1f}×" if physical.get("median_s") is not None else "n/a"
            lines.append(
                f"| {SENSOR_LABEL.get(name, name).replace(chr(10), ' ')} | {cell(approximate, 'median_s')} | {cell(approximate, 'p95_s')} | "
                f"{cell(physical, 'median_s')} | {cell(physical, 'p95_s')} | {multiple} |"
            )
        lines.append("")
    forwards = record.get("forwards")
    if forwards:
        lines += [
            "## Policy forward pass (CUDA-synchronized)",
            "",
            "| Policy | Stack | obs→batch median | forward median | forward p95 | forward / T_fwd | trained |",
            "|---|---|---|---|---|---|---|",
        ]
        for policy, versions in forwards.items():
            for version, stats in versions.items():
                fwd = stats.get("forward_s", {})
                obs = stats.get("observation_batch_s", {})
                trained = (record.get("trained") or {}).get(policy)
                lines.append(
                    f"| {POLICY_LABEL.get(policy, policy)} | {version} | {_ms(obs.get('median_s', 0.0))} | "
                    f"{_ms(fwd.get('median_s', 0.0))} | {_ms(fwd.get('p95_s', 0.0))} | "
                    f"{fwd.get('median_s', 0.0) / b['T_fwd_s']:.2f}× | {trained} |"
                )
                if "ipc_s" in stats:
                    lines.append(
                        f"|  ↳ SmolVLA worker | {version} | | network {_ms(stats['worker_forward_s']['median_s'])} | "
                        f"IPC {_ms(stats['ipc_s']['median_s'])} | | |"
                    )
        lines.append("")
    gaps = record.get("gaps")
    if gaps:
        lines += [
            "## Gap: snapshot to ready chunk vs. chunk consumption",
            "",
            "| Policy | Stack | T_sense | T_obs | T_fwd | Sync stall | T_chunk | Async headroom | × T_chunk |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for policy, versions in gaps.items():
            for version, row in versions.items():
                lines.append(
                    f"| {POLICY_LABEL.get(policy, policy)} | {version} | {_ms(row['T_sense_s'])} | {_ms(row['T_obs_s'])} | "
                    f"{_ms(row['T_fwd_s'])} | {_ms(row['sync_stall_s'])} | {_ms(row['T_chunk_s'])} | "
                    f"{'+' if row['async_headroom_s'] >= 0 else '−'}{_ms(abs(row['async_headroom_s']))} | "
                    f"{row['x_T_chunk']:.1f}× |"
                )
        lines.append("")
    action = record.get("action")
    if action and action.get("env_step", {}).get("count"):
        lines += [
            "## Action consumption in the simulator",
            "",
            f"- `env.step` wall time per action: median {_ms(action['env_step']['median_s'])}, "
            f"p95 {_ms(action['env_step']['p95_s'])}.",
            f"- Simulated time per action: median {_ms(action['env_step_sim']['median_s'])}, "
            f"p95 {_ms(action['env_step_sim']['p95_s'])}.",
            f"- `env.step` wall time per 50 ms of simulated time: {_ms(action['wall_per_sim'] / CONTROL_HZ)}.",
            f"- `env.packet` (state + poses for the renderer): median {_ms(action['packet']['median_s'])}.",
            "",
        ]
    closed = record.get("closed_loop")
    if closed:
        lines += [
            "## Closed loop (stream renders only the policy's stack)",
            "",
            "| Policy | Stack | Steps | Wall per action (median) | Simulated time per action (median) | Real-time factor | Stall median | Obs age median | Waited for a complete snapshot |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in closed.values():
            lines.append(
                f"| {POLICY_LABEL.get(row['policy'], row['policy'])} | {row['version']} | {row['steps']} | "
                f"{_ms(row['control_step_wall'].get('median_s', 0.0))} | "
                f"{_ms(row['control_step_sim'].get('median_s', 0.0))} | {row['realtime_factor']:.2f}× | "
                f"{_ms(row['stall'].get('median_s', 0.0))} | {_ms(row['age'].get('median_s', 0.0))} | "
                f"{100 * (row['waited_for_complete_fraction'] or 0.0):.0f}% |"
            )
        lines.append("")
    gpu = record.get("gpu_stages")
    if gpu:
        lines += [
            "## GPU utilization per stage (Nsight Systems pass)",
            "",
            "| Stage | Wall | GPU busy | Utilization |",
            "|---|---|---|---|",
        ]
        for stage, row in sorted(gpu.items(), key=lambda item: -item[1]["wall_s"])[:15]:
            util = row.get("gpu_utilization")
            lines.append(
                f"| {stage} | {_ms(row['wall_s'])} | {_ms(row['gpu_busy_s'])} | "
                f"{'n/a' if util is None else f'{100 * util:.0f}%'} |"
            )
        lines.append("")
    lines += ["## Environment", ""]
    for name, versions in (record.get("environment") or {}).items():
        lines.append(f"- {name}: `{json.dumps(versions)}`")
    lines += ["", "## Charts", ""] + [f"- `{Path(path).name}`" for path in record.get("charts", [])]
    return "\n".join(lines) + "\n"
