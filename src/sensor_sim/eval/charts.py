"""Charts for the experiment report. Log and symlog axes keep ~0.2 m bars readable next to outliers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sensor_sim.envs.timing import POLICY_BUDGET_S, action_steps_for_policy, model_call_hz
from sensor_sim.utils.events import event_line

LATENCY_SENSORS = ("rgb", "polarization", "stereo", "itof", "events", "imu")


def _fmt(value: float | None) -> str:
    """Compact bar label."""
    if value is None:
        return "na"
    number = float(value)
    if number == 0.0:
        return "0"
    if abs(number) < 1e-3:
        return f"{number:.1e}"
    if abs(number) < 1.0:
        return f"{number:.3f}"
    if abs(number) < 10.0:
        return f"{number:.2f}"
    return f"{number:.1f}"


def _annotate_bars(axis, containers, *, log: bool = False) -> None:
    for container in containers:
        for bar in container:
            height = float(bar.get_height())
            y = height
            if log and y <= 0.0:
                continue
            axis.annotate(
                _fmt(height),
                xy=(bar.get_x() + bar.get_width() / 2.0, y),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6,
                rotation=90,
            )


def write_charts(
    out: Path, latency: dict, physical_vs_approximate: dict, gain: dict, policies: tuple[str, ...]
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(out) / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    sensors = list(LATENCY_SENSORS)
    figure, axes = plt.subplots(1, len(policies), figsize=(6 * len(policies), 4.5), squeeze=False)
    for axis, policy in zip(axes[0], policies, strict=True):
        approximate_vals = []
        physical_vals = []
        budget = None
        stall_med = None
        age_med = None
        scene_names = []
        for scene, payload in latency["scenes"].items():
            block = (payload.get("policies") or {}).get(policy) or {}
            per = block.get("per_sensor") or {}
            if not per or block.get("reason") in {"sensor_missing", "view_mismatch"}:
                continue
            scene_names.append(scene)
            configured_budget = block.get("chunk_budget_s", block.get("observation_budget_s"))
            if budget is None and configured_budget is not None:
                budget = float(configured_budget)
            gates = block.get("dual_gates") or {}
            if stall_med is None and (gates.get("replan_stall_s") or {}).get("median_s") is not None:
                stall_med = float(gates["replan_stall_s"]["median_s"])
            if age_med is None and (gates.get("age_s") or {}).get("median_s") is not None:
                age_med = float(gates["age_s"]["median_s"])
            for name in sensors:
                approximate_vals.append(((per.get("approximate") or {}).get(name) or {}).get("median_s"))
                physical_vals.append(((per.get("physical") or {}).get(name) or {}).get("median_s"))
        if not scene_names:
            axis.set_title(f"Sensor latency, {policy}: no collected episodes")
            continue
        x = np.arange(len(sensors) * len(scene_names))
        width = 0.38
        labels = [f"{scene[:4]}\n{name}" for scene in scene_names for name in sensors]
        # Log scale needs strictly positive heights; floor tiny or missing values to a visible epsilon.
        floor = 1e-3
        approximate_plot = [floor if value is None or float(value) <= 0 else float(value) for value in approximate_vals]
        physical_plot = [floor if value is None or float(value) <= 0 else float(value) for value in physical_vals]
        bars_approximate = axis.bar(
            x - width / 2, approximate_plot, width, label="approximate", edgecolor="black", linewidth=0.6
        )
        bars_phys = axis.bar(x + width / 2, physical_plot, width, label="physical", edgecolor="black", linewidth=0.6)
        axis.set_yscale("log")
        if budget is not None and budget > 0:
            axis.axhline(budget, color="black", linewidth=1.0, linestyle="--", label=f"chunk_budget {budget:.2f}s")
        axis.axhline(
            POLICY_BUDGET_S,
            color="tab:orange",
            linewidth=1.0,
            linestyle=":",
            label=f"policy_budget {POLICY_BUDGET_S:.2f}s",
        )
        axis.set_xticks(x)
        axis.set_xticklabels(labels, fontsize=7)
        axis.set_ylabel("median sensor seconds (log)")
        _annotate_bars(axis, (bars_approximate, bars_phys), log=True)
        rates = next(
            (
                (payload.get("policies") or {}).get(policy) or {}
                for payload in latency["scenes"].values()
                if (payload.get("policies") or {}).get(policy)
            ),
            {},
        )
        stall_txt = "na" if stall_med is None else f"{stall_med:.3f}s"
        age_txt = "na" if age_med is None else f"{age_med:.3f}s"
        axis.set_title(
            f"Sensor latency, {policy}: Ta={rates.get('n_action_steps', action_steps_for_policy(policy))} "
            f"model_call {rates.get('model_call_hz', model_call_hz(policy)):.2f} Hz\n"
            f"median age={age_txt} stall={stall_txt}"
        )
        axis.legend(fontsize=7)
    figure.suptitle("Sensor time against the chunk budget; replan stall against the policy budget.")
    figure.tight_layout()
    figure.savefig(folder / "latency.png", dpi=120)
    plt.close(figure)

    labels = []
    physical_err = []
    approximate_err = []
    for scene, payload in physical_vs_approximate["scenes"].items():
        for policy, block in (payload.get("policies") or {}).items():
            for condition, score in (block.get("conditions") or {}).items():
                if score.get("physical_position_error_m") is None and score.get("approximate_position_error_m") is None:
                    continue
                labels.append(f"{scene[:4]} {policy[:3]}\n{condition}")
                physical_err.append(score.get("physical_position_error_m"))
                approximate_err.append(score.get("approximate_position_error_m"))
    figure, axis = plt.subplots(figsize=(max(12, len(labels) * 0.65), 5))
    x = np.arange(len(labels))
    width = 0.38
    floor = 1e-3
    physical_plot = [floor if value is None or float(value) <= 0 else float(value) for value in physical_err]
    approximate_plot = [floor if value is None or float(value) <= 0 else float(value) for value in approximate_err]
    bars_phys = axis.bar(x - width / 2, physical_plot, width, label="physical", edgecolor="black", linewidth=0.6)
    bars_approximate = axis.bar(
        x + width / 2, approximate_plot, width, label="approximate", edgecolor="black", linewidth=0.6
    )
    axis.set_yscale("log")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("median final ||T-goal|| (m, log)")
    axis.set_title("Distance to goal with physical versus approximate sensors (log). Lower is better.")
    _annotate_bars(axis, (bars_phys, bars_approximate), log=True)
    axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "physical_vs_approximate.png", dpi=120)
    plt.close(figure)

    labels = []
    values = []
    for scene, policies_block in gain["scenes"].items():
        for policy, sensors_block in policies_block.items():
            for condition, score in sensors_block.items():
                if score.get("delta_m") is None:
                    continue
                labels.append(f"{scene[:4]} {policy[:3]}\n{condition}")
                values.append(float(score["delta_m"]))
    figure, axis = plt.subplots(figsize=(max(12, len(labels) * 0.65), 5))
    if labels:
        colors = ["tab:green" if value > 0 else "tab:red" if value < 0 else "tab:gray" for value in values]
        bars = axis.bar(labels, values, color=colors, edgecolor="black", linewidth=0.6)
        # Signed deltas: symlog keeps values near 0 and large outliers readable on one axis.
        axis.set_yscale("symlog", linthresh=1e-3, linscale=0.5)
        axis.axhline(0.0, color="black", linewidth=0.8)
        for bar, value in zip(bars, values, strict=True):
            axis.annotate(
                _fmt(value),
                xy=(bar.get_x() + bar.get_width() / 2.0, value),
                xytext=(0, 3 if value >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=6,
                rotation=90,
            )
    axis.set_ylabel("error(s0_rgb) - error(condition) (m, symlog)")
    axis.set_title("Gain of each sensor condition over RGB alone (symlog). Positive helps.")
    figure.tight_layout()
    figure.savefig(folder / "sensor_gain.png", dpi=120)
    plt.close(figure)
    event_line("report_charts", path=str(folder))
    return folder
