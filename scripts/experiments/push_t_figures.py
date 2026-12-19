"""Figures and tables of the finished kitchen1 push-T grid, for the report and for slides.

    uv run python scripts/experiments/push_t_figures.py --run <merged run> --checks outputs/verification --out <folder>

``--run`` is one folder with the evals and traces of both machines. ``--checks`` is the output of ``verify_run.py``; its
videos give the stills. Writes ``figures/*.png`` (200 dpi), ``figures/*.svg`` and ``results.csv`` (one row per eval).

Approximate sensors are blue and physical sensors orange in every figure. Intervals are 95 %.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from sensor_sim.tasks.place_t.geometry import TEE_RECTS

SCENE = "kitchen1"
VERSIONS = ("approximate", "physical")
COLOR = {"approximate": "#257de0", "physical": "#f47230"}
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
NAMES = {
    "s0_rgb": "RGB only",
    "events": "RGB + events",
    "stereo_imu": "RGB + stereo + IMU",
    "all": "RGB + all sensors",
    "imu": "RGB + IMU",
    "stereo": "RGB + stereo",
    "itof": "RGB + iToF",
    "stokes": "RGB + polarization",
}
ORDER = tuple(NAMES)
POLICIES = {"act": "ACT", "diffusion": "Diffusion", "smolvla": "SmolVLA"}
SEEDS = ("0", "1", "2")
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#9dc8f7", "#338ced", "#0e3d7e"])


class Run:
    """The evals of one merged run folder."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.cache: dict[Path, list[dict]] = {}

    def episodes(self, policy: str, condition: str, version: str, key: str = "0", room: str = "") -> list[dict] | None:
        root = self.root / "challenges" / room if room else self.root
        path = root / "eval" / SCENE / version / condition / policy / f"seed{key}.json"
        if not path.is_file():
            return None
        if path not in self.cache:
            rows = json.loads(path.read_text(encoding="utf-8"))["episodes"]
            self.cache[path] = sorted(rows, key=lambda row: row["seed"])
        return self.cache[path]

    def coverage(self, *cell: str) -> np.ndarray:
        rows = self.episodes(*cell)
        if rows is None:
            raise FileNotFoundError(f"no eval for {cell}")
        return 100 * np.array([row["coverage"] for row in rows])

    def wins(self, *cell: str) -> int:
        rows = self.episodes(*cell)
        if rows is None:
            raise FileNotFoundError(f"no eval for {cell}")
        return sum(int(row["success"]) for row in rows)


def pose_interval(values: np.ndarray) -> float:
    """Half-width of the 95 % interval of a mean over start poses."""
    return float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / len(values) ** 0.5)


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": SOFT, "xtick.color": SOFT,
            "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
            "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "svg.fonttype": "none",
            "legend.frameon": False, "figure.facecolor": "white",
        }
    )  # fmt: skip


def save(figure, out: Path, name: str) -> None:
    for kind in ("png", "svg"):
        figure.savefig(out / f"{name}.{kind}", dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"event=figure path={out / name}.png", flush=True)


def rows_axis(axis, labels, *, names: bool = True) -> None:
    axis.set_yticks(range(len(labels)), labels if names else [""] * len(labels))
    axis.set_ylim(len(labels) - 0.5, -0.5)
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)


def dot(axis, x, y, color, size=60, label=None, **more) -> None:
    axis.scatter(x, y, s=size, color=color, edgecolor="white", linewidth=1.2, zorder=3, label=label, **more)


def version_legend(figure, extra=()) -> None:
    handles = [Line2D([], [], marker="o", ls="", ms=8, color=COLOR[v], label=f"{v} sensors") for v in VERSIONS]
    figure.legend(handles=[*handles, *extra], loc="outside lower center", ncol=4)


# ---------------------------------------------------------------- scene, task and sensors


def still(video: Path, frame: int) -> Image.Image:
    command = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1"]
    data = subprocess.run([*command, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True)
    height = len(data.stdout) // (720 * 3)
    return Image.frombytes("RGB", (720, height), data.stdout)


def film(checks: Path, out: Path) -> None:
    rows = (
        ("success", "fourier-main-act-events-physical-1-success.mp4"),
        ("failure (too short)", "fourier-main-act-stokes-physical-1-failure.mp4"),
    )
    frames = (2, 30, 50, 70, 124)
    figure, axes = plt.subplots(4, 5, figsize=(11, 8.2), layout="constrained", height_ratios=(2, 1.5, 2, 1.5))
    for group, (name, file) in enumerate(rows):
        for column, frame in enumerate(frames):
            image = still(checks / file, frame)
            side, wrist = axes[2 * group, column], axes[2 * group + 1, column]
            side.imshow(image.crop((0, 80, 480, 480)))
            wrist.imshow(image.crop((480, 80, 720, 304)))
            side.set_title(f"{frame / 20:.1f} s", fontsize=10, fontweight="normal")
            for axis in (side, wrist):
                axis.set_xticks([])
                axis.set_yticks([])
                axis.spines[:].set_visible(False)
        axes[2 * group, 0].set_ylabel(f"{name}\nside view", color=INK)
        axes[2 * group + 1, 0].set_ylabel("wrist RGB\n(policy input)", color=INK)
    save(figure, out, "01-task-film")


def footprint(axis, position, yaw: float, **style_) -> None:
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for a, b, c, d in TEE_RECTS:
        box = np.array([[a, b], [c, b], [c, d], [a, d]]) @ turn.T + np.asarray(position)[:2]
        axis.add_patch(Polygon(1000 * box, **style_))


def coverage_examples(run: Run, out: Path) -> None:
    """Real final poses near four coverage values, drawn in the goal's frame."""
    found = []
    for version in VERSIONS:
        for condition in ORDER:
            rows = run.episodes("act", condition, version)
            trace = np.load(run.root / "traces" / SCENE / version / condition / "act" / "seed0.npz")
            for index in range(len(trace["seed"])):
                score = next(row["coverage"] for row in rows or [] if row["seed"] == int(trace["seed"][index]))
                last = int(trace["length"][index]) - 1
                yaw = float(trace["goal_yaw_rad"][index])
                turn = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
                shift = turn @ (trace["t_m"][index, last, :2] - trace["goal_m"][index, :2])
                found.append((100 * score, shift, float(trace["t_yaw_rad"][index, last]) - yaw))
    figure, axes = plt.subplots(1, 4, figsize=(11, 2.9), layout="constrained")
    for axis, wanted in zip(axes, (97, 81, 72, 50), strict=True):
        score, shift, yaw = min(found, key=lambda item: abs(item[0] - wanted))
        footprint(axis, shift, yaw, facecolor="#f2a65a", edgecolor="none")
        footprint(axis, (0, 0), 0.0, facecolor="none", edgecolor="#008a17", linewidth=2)
        axis.set(xlim=(-42, 42), ylim=(-38, 42), aspect="equal", xticks=[], yticks=[])
        axis.spines[:].set_visible(False)
        axis.set_title(f"{score:.0f} % covered: {'success' if score >= 80 else 'failure'}")
    axes[0].plot([-38, -18], [-34, -34], color=INK, lw=2)
    axes[0].text(-28, -32, "20 mm", ha="center", fontsize=9)
    save(figure, out, "02-coverage-examples")


# ---------------------------------------------------------------- results


def act_seeds(run: Run, out: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", sharey=True)
    for axis, title, limit in (
        (axes[0], "Successes of 30 episodes", 30),
        (axes[1], "Mean coverage of the goal, %", 100),
    ):
        for row, condition in enumerate(ORDER):
            for offset, version in ((-0.17, "approximate"), (0.17, "physical")):
                cells = [("act", condition, version, seed) for seed in SEEDS]
                values = [run.wins(*cell) if limit == 30 else run.coverage(*cell).mean() for cell in cells]
                mean = float(np.mean(values))
                axis.plot([min(values), max(values)], [row + offset] * 2, color=COLOR[version], lw=2, alpha=0.35)
                dot(axis, values, [row + offset] * 3, COLOR[version], 38, alpha=0.65)
                axis.plot([mean] * 2, [row + offset - 0.15, row + offset + 0.15], color=INK, lw=2.4, zorder=4)
                axis.text(
                    1.02, row + offset, f"{mean:.1f}", transform=axis.get_yaxis_transform(), va="center", fontsize=9
                )
        axis.set_title(title)
        axis.set_xlim((10, 30) if limit == 30 else (50, 100))
        axis.set_xticks(range(10, 31, 5) if limit == 30 else range(50, 101, 10))
        axis.text(1.02, -0.62, "mean", transform=axis.get_yaxis_transform(), fontsize=9, color=SOFT)
    rows_axis(axes[0], [NAMES[name] for name in ORDER])
    axes[1].tick_params(axis="y", length=0)
    axes[1].grid(axis="y", visible=False)
    version_legend(figure, [Line2D([], [], color=INK, lw=2.4, label="mean of 3 training seeds")])
    save(figure, out, "03-act-three-seeds")


def heat(axis, table: np.ndarray, columns: list[str], title: str, low: float, high: float, digits: int) -> None:
    shown = np.ma.masked_invalid(table)
    axis.imshow(shown, cmap=BLUES, vmin=low, vmax=high, aspect="auto")
    for (row, column), value in np.ndenumerate(table):
        missing = np.isnan(value)
        dark = not missing and (value - low) / (high - low) > 0.55
        text = "not run" if missing else f"{value:.{digits}f}"
        axis.text(column, row, text, ha="center", va="center", fontsize=8 if missing else 10,
                  color="white" if dark else (SOFT if missing else INK))  # fmt: skip
    axis.set_xticks(range(len(columns)), columns)
    axis.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
    axis.set_yticks(np.arange(len(table) + 1) - 0.5, minor=True)
    axis.grid(visible=False, which="major")
    axis.grid(which="minor", color="white", linewidth=2)
    axis.tick_params(which="both", length=0)
    axis.spines[:].set_visible(False)
    axis.set_title(title)


def all_policies(run: Run, out: Path) -> None:
    columns = [f"{POLICIES[p]}\n{v}" for p in POLICIES for v in VERSIONS]
    tables = np.full((2, len(ORDER), 6), np.nan)
    for row, condition in enumerate(ORDER):
        for column, (policy, version) in enumerate((p, v) for p in POLICIES for v in VERSIONS):
            seeds = [s for s in SEEDS if run.episodes(policy, condition, version, s)]
            if seeds:
                tables[0, row, column] = np.mean([run.wins(policy, condition, version, s) for s in seeds]) / 0.3
                tables[1, row, column] = np.mean([run.coverage(policy, condition, version, s).mean() for s in seeds])
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained")
    heat(axes[0], tables[0], columns, "Success rate, % of episodes", 30, 95, 0)
    heat(axes[1], tables[1], columns, "Mean coverage of the goal, %", 60, 92, 0)
    axes[0].set_yticks(range(len(ORDER)), [NAMES[name] for name in ORDER])
    axes[1].set_yticks(range(len(ORDER)), [""] * len(ORDER))
    save(figure, out, "04-all-policies")


def gains(run: Run, out: Path) -> None:
    added = [name for name in ORDER if name != "s0_rgb"]
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 4.8), layout="constrained", sharey=True, sharex=True)
    for axis, policy in zip(axes, POLICIES, strict=True):
        for row, condition in enumerate(added):
            for offset, version in ((-0.17, "approximate"), (0.17, "physical")):
                y = row + offset
                seeds = [s for s in SEEDS if run.episodes(policy, condition, version, s)]
                changes = [
                    run.coverage(policy, condition, version, s) - run.coverage(policy, "s0_rgb", version, s)
                    for s in seeds
                ]
                if not changes:
                    if version == "approximate":
                        axis.text(2, row, "not run", va="center", fontsize=9, color=SOFT)
                    continue
                if len(changes) > 1:
                    values = [float(change.mean()) for change in changes]
                    dot(axis, values, [y] * len(values), COLOR[version], 30, alpha=0.6)
                    axis.plot([np.mean(values)] * 2, [y - 0.15, y + 0.15], color=INK, lw=2.4, zorder=4)
                else:
                    half, middle = pose_interval(changes[0]), float(changes[0].mean())
                    axis.plot([middle - half, middle + half], [y, y], color=COLOR[version], lw=2)
                    dot(axis, middle, y, COLOR[version])
        axis.axvline(0, color=SOFT, lw=1.2, ls=(0, (6, 4)))
        axis.set_xlabel("points of coverage against RGB only")
    axes[0].set_title("ACT: each dot is one training seed")
    axes[1].set_title("Diffusion: one seed, 95 % interval")
    axes[2].set_title("SmolVLA: one seed, 95 % interval")
    rows_axis(axes[0], [NAMES[name].replace("RGB ", "") for name in added])
    for axis in axes[1:]:
        axis.grid(axis="y", visible=False)
        axis.tick_params(axis="y", length=0)
    version_legend(figure, [Line2D([], [], color=INK, lw=2.4, label="mean of 3 training seeds")])
    save(figure, out, "05-gain-over-rgb")


def hard_rooms(run: Run, out: Path) -> None:
    rooms = (("", "normal"), ("camouflage", "camouflage"), ("dim", "dim"))
    columns = [f"{title}\n{version}" for _, title in rooms for version in VERSIONS]
    wins = np.array([[run.wins("act", c, v, "0", room) for room, _ in rooms for v in VERSIONS] for c in ORDER])
    cover = np.array(
        [[run.coverage("act", c, v, "0", room).mean() for room, _ in rooms for v in VERSIONS] for c in ORDER]
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained")
    heat(axes[0], wins.astype(float), columns, "Successes of 30 (ACT, seed 0)", 5, 28, 0)
    heat(axes[1], cover, columns, "Mean coverage of the goal, %", 50, 92, 0)
    axes[0].set_yticks(range(len(ORDER)), [NAMES[name] for name in ORDER])
    axes[1].set_yticks(range(len(ORDER)), [""] * len(ORDER))
    save(figure, out, "06-hard-conditions")


def pairs(axis, rows, first_style, second_style) -> None:
    """A dumbbell per row: ``(name, first, second)``."""
    for row, (_, first, second) in enumerate(rows):
        axis.plot([first, second], [row, row], color="#cccccc", lw=2, zorder=1)
        dot(axis, first, row, size=150 if first == second else 60, **first_style)  # a ring when both are equal
        dot(axis, second, row, **second_style)
    axis.set(xlim=(-1, 31), xlabel="successes of 30")


def sensor_loss(run: Run, out: Path) -> None:
    removed = ("", "stereo", "rgb", "imu", "polarization", "events", "itof")
    labels = ["nothing removed", "stereo", "RGB", "IMU", "polarization", "events", "iToF"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for axis, version in zip(axes, VERSIONS, strict=True):
        rows = []
        for sensor, name in zip(removed, labels, strict=True):
            end = f"-without_{sensor}" if sensor else ""
            rows.append((name, *(run.wins("act", "all", version, key + end) for key in ("0", "0-dropout0.3rgb"))))
        pairs(axis, rows, {"color": "#8a8a8a"}, {"color": "#00a080"})
        axis.set_title(f"{version.capitalize()} sensors")
    rows_axis(axes[0], labels)
    axes[0].set_ylabel("sensor removed at test time")
    axes[1].grid(axis="y", visible=False)
    axes[1].tick_params(axis="y", length=0)
    handles = [
        Line2D([], [], marker="o", ls="", ms=8, color=color, label=label)
        for color, label in (("#8a8a8a", "normal training"), ("#00a080", "trained with sensors randomly switched off"))
    ]
    figure.legend(handles=handles, loc="outside lower center", ncol=2)
    save(figure, out, "07-sensor-loss")


def demos(run: Run, out: Path) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.2), layout="constrained", sharey=True)
    for axis, condition in zip(axes, ("s0_rgb", "itof", "stereo", "all"), strict=True):
        for version in VERSIONS:
            values = [run.wins("act", condition, version, key) for key in ("0-demos10", "0-demos20", "0")]
            axis.plot([10, 20, 50], values, color=COLOR[version], lw=2)
            dot(axis, [10, 20, 50], values, COLOR[version])
        axis.set(title=NAMES[condition], xticks=[10, 20, 50], ylim=(0, 30), xlabel="training demos")
    axes[0].set_ylabel("successes of 30")
    version_legend(figure)
    save(figure, out, "08-training-demos")


def fidelity(run: Run, out: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained")
    for row, condition in enumerate(ORDER):
        values = [
            float(
                (
                    run.coverage("act", condition, "physical", s) - run.coverage("act", condition, "approximate", s)
                ).mean()
            )
            for s in SEEDS
        ]
        axes[0].plot([min(values), max(values)], [row, row], color="#6a4ce2", lw=2, alpha=0.35)
        dot(axes[0], values, [row] * 3, "#6a4ce2", 40, alpha=0.7)
        axes[0].plot([np.mean(values)] * 2, [row - 0.22, row + 0.22], color=INK, lw=2.4, zorder=4)
    axes[0].set_title("ACT in the normal room, each dot is one training seed")
    rows_axis(axes[0], [NAMES[name] for name in ORDER])

    def change(policy: str, seed: str, room: str, conditions) -> np.ndarray:
        both = [
            run.coverage(policy, c, "physical", seed, room) - run.coverage(policy, c, "approximate", seed, room)
            for c in conditions
        ]
        return np.mean(both, axis=0)  # one value per start pose

    few = [name for name in ORDER if name not in ("imu", "stereo_imu")]
    per_seed = np.array([change("act", s, "", ORDER).mean() for s in SEEDS])
    half = float(stats.t.ppf(0.975, 2) * per_seed.std(ddof=1) / 3**0.5)
    rows = [("ACT, normal room (3 seeds)", float(per_seed.mean()), half)]
    for name, policy, room, conditions in (
        ("Diffusion, normal room", "diffusion", "", few),
        ("SmolVLA, normal room", "smolvla", "", few),
        ("ACT, camouflaged T", "act", "camouflage", ORDER),
        ("ACT, dim light", "act", "dim", ORDER),
    ):
        values = change(policy, "0", room, conditions)
        rows.append((name, float(values.mean()), pose_interval(values)))
    for row, (_, middle, half) in enumerate(rows):
        axes[1].plot([middle - half, middle + half], [row, row], color="#6a4ce2", lw=2)
        dot(axes[1], middle, row, "#6a4ce2", 70)
        axes[1].text(
            1.02, row, f"{middle:+.1f} ± {half:.1f}", transform=axes[1].get_yaxis_transform(), va="center", fontsize=9
        )
    axes[1].set_title("Mean over all sensor sets, 95 % interval")
    rows_axis(axes[1], [row[0] for row in rows])
    for axis in axes:
        axis.axvline(0, color=SOFT, lw=1.2, ls=(0, (6, 4)))
        axis.set_xlabel("points of coverage, physical minus approximate")
    save(figure, out, "09-physical-minus-approximate")


def transfer(run: Run, out: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", sharey=True)
    for axis, trained, other in ((axes[0], "approximate", "physical"), (axes[1], "physical", "approximate")):
        rows = [(c, run.wins("act", c, trained), run.wins("act", c, trained, f"0-on_{other}")) for c in ORDER]
        pairs(axis, rows, {"color": COLOR[trained]}, {"color": COLOR[other]})
        axis.set_title(f"Trained on {trained} sensors")
    rows_axis(axes[0], [NAMES[name] for name in ORDER])
    axes[1].grid(axis="y", visible=False)
    axes[1].tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ls="", ms=8, color=COLOR[v], label=f"tested on {v}") for v in VERSIONS]
    figure.legend(handles=handles, loc="outside lower center", ncol=2)
    save(figure, out, "10-transfer")


def outcomes(run: Run, out: Path) -> None:
    groups = (
        ("success", "#257de0", ("success",)),
        ("near miss (70 to 80 %)", "#f2a600", ("near_miss",)),
        ("off line or rotated", "#ee7fac", ("off_line", "rotated")),
        ("overshoot", "#6a4ce2", ("overshoot",)),
        ("short, lost contact or never pushed", "#8a8a8a", ("short", "lost_contact", "never_touched", "touched_not_pushed")),
    )  # fmt: skip
    figure, axis = plt.subplots(figsize=(11, 4.2), layout="constrained")
    for row, condition in enumerate(ORDER):
        labels = [
            episode["outcome"]
            for version in VERSIONS
            for seed in SEEDS
            for episode in run.episodes("act", condition, version, seed) or []
        ]
        left = 0.0
        for name, color, members in groups:
            share = 100 * sum(label in members for label in labels) / len(labels)
            axis.barh(
                row,
                share,
                left=left,
                height=0.55,
                color=color,
                edgecolor="white",
                linewidth=2,
                label=name if not row else None,
            )
            if share >= 4:
                dark = color in ("#257de0", "#6a4ce2")
                axis.text(
                    left + share / 2,
                    row,
                    f"{share:.0f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if dark else INK,
                )
            left += share
    rows_axis(axis, [NAMES[name] for name in ORDER])
    axis.set(xlim=(0, 100), xlabel="% of 180 ACT episodes (3 seeds, approximate and physical)")
    figure.legend(loc="outside lower center", ncol=3)
    save(figure, out, "11-outcomes")


def thresholds(run: Run, out: Path) -> None:
    lines = (("events", "#6a4ce2"), ("all", "#008a17"), ("s0_rgb", "#191919"), ("stokes", "#ee7fac"))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    at = np.arange(40, 99, 1)
    for axis, version in zip(axes, VERSIONS, strict=True):
        for condition, color in lines:
            values = np.concatenate([run.coverage("act", condition, version, seed) for seed in SEEDS])
            axis.plot(at, [100 * (values >= limit).mean() for limit in at], color=color, lw=2, label=NAMES[condition])
        axis.axvline(80, color=SOFT, lw=1.5, ls=(0, (6, 4)))
        axis.text(79.5, 3, "our limit, 80 %", ha="right", fontsize=9, color=SOFT)
        axis.set(title=f"{version.capitalize()} sensors", xlabel="coverage needed for a success, %", ylim=(0, 100))
    axes[0].set_ylabel("% of 90 ACT episodes")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    save(figure, out, "12-success-limit")


def write_table(run: Run, out: Path) -> None:
    """One row per eval of every study."""
    from sensor_sim.eval.stats import wilson_interval

    head = [
        "room_trained", "policy", "sensors", "version", "key", "successes", "episodes", "success_low", "success_high",
        "coverage_mean", "coverage_half_width", "coverage_median", "position_error_mm_median", "yaw_error_deg_median",
    ]  # fmt: skip
    rows = []
    for path in sorted(run.root.rglob("eval/kitchen1/*/*/*/seed*.json")):
        version, condition, policy = path.parts[-4:-1]
        room = path.parts[path.parts.index("challenges") + 1] if "challenges" in path.parts else "normal"
        key = re.sub("^seed", "", path.stem)
        episodes = run.episodes(policy, condition, version, key, "" if room == "normal" else room) or []
        cover = 100 * np.array([row["coverage"] for row in episodes])
        wins = sum(int(row["success"]) for row in episodes)
        low, high = wilson_interval(wins, len(episodes))
        rows.append(
            [
                room, policy, condition, version, key, wins, len(episodes), round(low, 3), round(high, 3),
                round(cover.mean(), 1), round(pose_interval(cover), 1), round(float(np.median(cover)), 1),
                round(1000 * float(np.median([row["position_error_m"] for row in episodes])), 2),
                round(float(np.median([row["yaw_error_deg"] for row in episodes])), 2),
            ]
        )  # fmt: skip
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([head, *rows])
    print(f"event=table rows={len(rows)} path={out / 'results.csv'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    style()
    run = Run(args.run)
    film(args.checks, figures)
    for draw in (
        coverage_examples, act_seeds, all_policies, gains, hard_rooms, sensor_loss, demos, fidelity, transfer,
        outcomes, thresholds,
    ):  # fmt: skip
        draw(run, figures)
    write_table(run, args.out)


if __name__ == "__main__":
    main()
