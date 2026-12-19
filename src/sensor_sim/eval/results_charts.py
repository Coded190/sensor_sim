"""Charts next to ``results.md``: coverage of every cell, training curves, hand and T paths, and rollout images."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sensor_sim.runs import RunLayout
from sensor_sim.training.log import LOG_NAME, read_log

BLUE, ORANGE = "#257de0", "#f47230"  # a pair that stays distinct for colour-blind readers
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
VERSION_STYLE = {"physical": (BLUE, "o", -0.16), "approximate": (ORANGE, "s", 0.16)}
FRAMES_SHOWN = 8


def _style(axis, title: str, ylabel: str = "", xlabel: str = "") -> None:
    axis.set_title(title, fontsize=9, color=INK, loc="left")
    axis.set_ylabel(ylabel, fontsize=8, color=MUTED)
    axis.set_xlabel(xlabel, fontsize=8, color=MUTED)
    axis.tick_params(which="both", labelsize=7, colors=MUTED, length=0)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def coverage_chart(plt, cells: list[dict], path: Path) -> None:
    """Mean coverage with its interval, and each episode as a small dot, one panel per policy."""
    policies = sorted({cell["policy"] for cell in cells})
    conditions = list(dict.fromkeys(cell["condition"] for cell in cells))
    width = max(4.0, 0.95 * len(conditions) + 1.5)
    figure, axes = plt.subplots(
        len(policies), 1, figsize=(width, 2.7 * len(policies) + 0.4), squeeze=False, sharex=True
    )
    for axis, policy in zip(axes[:, 0], policies, strict=True):
        for cell in (item for item in cells if item["policy"] == policy):
            color, marker, shift = VERSION_STYLE.get(cell["version"], (MUTED, "o", 0.0))
            x = conditions.index(cell["condition"]) + shift
            values = 100 * np.array(list(cell["coverage_by_seed"].values()))
            axis.scatter(np.full(len(values), x + 0.07), values, s=9, color=color, alpha=0.35, linewidths=0)
            mean = 100 * cell["coverage_mean"]
            axis.plot([x, x], [100 * cell["coverage_low"], 100 * cell["coverage_high"]], color=color, linewidth=2)
            axis.plot(x, mean, marker, color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.2)
            axis.annotate(f"{cell['successes']}/{cell['episodes']}", (x, 103), ha="center", fontsize=6.5, color=INK)
        axis.axhline(80, color=MUTED, linewidth=0.8, linestyle=(0, (4, 3)))
        axis.set_ylim(-3, 112)
        axis.set_yticks([0, 20, 40, 60, 80, 100])
        axis.set_xticks(range(len(conditions)), conditions)
        _style(axis, policy, "coverage %")
    handles = [
        plt.Line2D([], [], color=color, marker=marker, linewidth=2, label=f"{name} sensors")
        for name, (color, marker, _shift) in VERSION_STYLE.items()
        if any(cell["version"] == name for cell in cells)
    ]
    figure.legend(handles=handles, fontsize=7, frameon=False, loc="upper right", ncols=2)
    figure.text(0.01, 0.005, "Mean and 95 % interval over start poses; small dots are episodes; numbers are successes; "
                "dashed line is the 80 % success threshold.", fontsize=6.5, color=MUTED)  # fmt: skip
    figure.tight_layout(rect=(0, 0.025, 1, 0.97))
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _numbers(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    kept = [(row["step"], row[key]) for row in rows if isinstance(row.get(key), (int, float))]
    return [step for step, _ in kept], [value for _, value in kept]


def training_chart(plt, log: Path, title: str, path: Path) -> bool:
    """Loss, gradient norm, action error on seen and unseen demos, and how much each input matters."""
    rows = read_log(log)
    train = [row for row in rows if row["kind"] == "train"]
    probes = [row for row in rows if row["kind"] == "probe"]
    if not train:
        return False
    figure, axes = plt.subplots(1, 4, figsize=(15, 3.1))
    axes[0].plot(*_numbers(train, "loss"), color=BLUE, linewidth=1.6)
    axes[0].set_yscale("log")
    _style(axes[0], "Training loss (log)", "", "step")
    axes[1].plot(*_numbers(train, "grad_norm"), color=BLUE, linewidth=1.6, label="window mean")
    axes[1].plot(*_numbers(train, "grad_norm_max"), color=ORANGE, linewidth=1.0, label="window max")
    axes[1].set_yscale("log")
    _style(axes[1], "Gradient norm before clipping (log)", "", "step")
    axes[1].legend(fontsize=7, frameon=False)
    for name, color in (("train", BLUE), ("heldout", ORANGE)):
        points = [(row["step"], (row.get(name) or {}).get("all", {}).get("mae")) for row in probes]
        points = [(step, (mae["x_mm"] + mae["y_mm"]) / 2) for step, mae in points if mae]
        if points:
            label = "training demos" if name == "train" else "held-out demos"
            axes[2].plot(*zip(*points, strict=True), color=color, marker="o", markersize=4, linewidth=1.6, label=label)
    if axes[2].lines:
        axes[2].set_ylim(bottom=0)
        axes[2].legend(fontsize=7, frameon=False)
    _style(axes[2], "Action error, mean of x and y", "mm per step", "step")
    last = (probes[-1].get("heldout") or probes[-1].get("train") or {}) if probes else {}
    change = last.get("sensitivity") or {}
    names = list(change)
    values = [change[name]["xy_mm"] for name in names]
    axes[3].barh(names, values, color=BLUE, height=0.55)
    for index, value in enumerate(values):
        axes[3].annotate(f" {value:.2f}", (value, index), va="center", fontsize=7, color=INK)
    _style(axes[3], "Action change when one input is swapped", "", "mm per step, x and y")
    axes[3].grid(axis="y", visible=False)
    axes[3].margins(x=0.18)
    figure.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return True


def rollout_chart(plt, trace_path: Path, outcomes: list[str], title: str, path: Path) -> bool:
    """Per episode: the hand and T paths seen from above, then wrist images from start to end."""
    if not trace_path.is_file():
        return False
    with np.load(trace_path) as stored:
        trace = {key: stored[key] for key in stored.files}
    count = len(trace["seed"])
    figure, axes = plt.subplots(count, FRAMES_SHOWN + 1, figsize=(1.25 * (FRAMES_SHOWN + 2), 1.35 * count), squeeze=False,
                                gridspec_kw={"width_ratios": [2] + [1] * FRAMES_SHOWN})  # fmt: skip
    for index in range(count):
        axis, length = axes[index, 0], int(trace["length"][index])
        goal = trace["goal_m"][index]
        hand = 1e3 * (trace["pinch_m"][index, :length, :2] - goal[:2])
        tee = 1e3 * (trace["t_m"][index, :length, :2] - goal[:2])
        # kitchen1 pushes along world y, drawn left to right.
        axis.plot(hand[:, 1], hand[:, 0], color=MUTED, linewidth=0.9, label="hand")
        axis.plot(tee[:, 1], tee[:, 0], color=BLUE, linewidth=2, label="T")
        axis.plot(0, 0, "+", color=INK, markersize=7, label="goal")
        axis.set_aspect("equal", adjustable="datalim")
        axis.tick_params(labelsize=5, colors=MUTED, length=0)
        axis.grid(color=GRID, linewidth=0.5)
        for spine in axis.spines.values():
            spine.set_visible(False)
        final = 100 * float(trace["coverage"][index, length - 1])
        axis.set_title(f"{trace['seed'][index]}: {outcomes[index]}, {final:.0f} %", fontsize=6, color=INK, loc="left")
        shown = int(trace["image_count"][index])
        picks = np.linspace(0, shown - 1, FRAMES_SHOWN).round().astype(int) if shown else []
        for column in range(FRAMES_SHOWN):
            panel = axes[index, column + 1]
            panel.axis("off")
            if shown:
                panel.imshow(trace["image"][index, picks[column]])
                if index == 0:
                    panel.set_title(f"step {trace['image_step'][index, picks[column]]}", fontsize=6, color=MUTED)
    axes[0, 0].legend(fontsize=5, frameon=False, loc="best")
    figure.suptitle(f"{title}. Paths in mm from the goal.", fontsize=8, color=INK, x=0.01, ha="left")
    figure.tight_layout(pad=0.3, rect=(0, 0, 1, 0.985))
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return True


def write_result_charts(run: RunLayout, scene: str, cells: list[dict], seed: int) -> list[Path]:
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = run.report / "charts" / scene
    for name in ("training", "rollouts"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    written = [folder / "coverage.png"]
    coverage_chart(plt, cells, written[0])
    for cell in cells:
        policy, condition, version = cell["policy"], cell["condition"], cell["version"]
        name, title = f"{policy}-{condition}-{version}", f"{policy}, {condition}, {version}"
        log = run.checkpoint(scene, version, condition, policy, seed) / "final" / LOG_NAME
        target = folder / "training" / f"{name}.png"
        if training_chart(plt, log, title, target):
            written.append(target)
        record = json.loads(run.eval_file(scene, version, condition, policy, seed).read_text(encoding="utf-8"))
        outcomes = [str(episode.get("outcome", "unknown")) for episode in record["episodes"]]
        target = folder / "rollouts" / f"{name}.png"
        if rollout_chart(plt, run.trace_file(scene, version, condition, policy, seed), outcomes, title, target):
            written.append(target)
    return written
