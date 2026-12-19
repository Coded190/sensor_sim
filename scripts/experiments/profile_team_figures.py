"""Six 16:9 figures and one JSON file of numbers for the team report of a timing profile.

    uv run python scripts/experiments/profile_team_figures.py --run-dir <run> [--repeat <run>] --out <folder>

Every number comes from ``profile/spans/isolated.json`` and the collapsed spans of the run. Bars show
medians on a linear axis from zero, and the thin line reaches the 95th percentile. A verdict uses the
95th percentile: ``ready`` fits the budget, ``borderline`` fits only in the median, ``not ready`` does neither.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from sensor_sim.envs.timing import CONTROL_HZ, POLICY_BUDGET_S, action_steps_for_policy
from sensor_sim.eval.profile_report import READS_RENDER, closed_loop_table
from sensor_sim.utils.profiler import read_collapsed

APPROXIMATE, PHYSICAL, MODEL = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID, SOFT = "#191919", "#5c5c5c", "#e3e3e3", "#f3f3f3"
COLOR = {"approximate": APPROXIMATE, "physical": PHYSICAL}
VERSIONS = ("approximate", "physical")
SENSORS = ("rgb", "polarization", "stereo", "itof", "events", "imu")
NAMES = {
    "rgb": "RGB",
    "polarization": "Polarization",
    "stereo": "Stereo pair",
    "itof": "iToF depth",
    "events": "Events",
    "imu": "IMU",
}
POLICIES = {"act": "ACT", "diffusion": "Diffusion", "smolvla": "SmolVLA"}
STEP_MS = 1000.0 / CONTROL_HZ
CHUNK_MS = STEP_MS * action_steps_for_policy("act")
MODEL_MS = 1000.0 * POLICY_BUDGET_S
STAGES = (
    "Render + readback",
    "Denoise",
    "EXR file write",
    "Sensor model",
    "Scene update",
    "Pack/resize",
    "Other",
)
STAGE_COLORS = ("#6a4ce2", "#ee7fac", "#008a17", "#f2a600", "#9a9a9a", "#478391", "#ab5673")

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "font.size": 20,
        "axes.edgecolor": "#b5b5b5",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.color": INK_2,
        "ytick.color": INK,
        "ytick.major.size": 0,
        "savefig.facecolor": "white",
    }
)


def stats(values) -> dict:
    array = np.asarray(list(values), dtype=float)
    return {"median": float(np.median(array)), "p95": float(np.percentile(array, 95)), "n": int(array.size)}


def verdict(entry: dict, budget_ms: float) -> str:
    if entry["p95"] <= budget_ms:
        return "ready"
    return "borderline" if entry["median"] <= budget_ms else "not ready"


def ms(value: float) -> str:
    if value < 1:
        return f"{value:.1f} ms"
    return f"{value:.1f} ms" if value < 10 else f"{value:.0f} ms"


def collect(run: Path) -> dict:
    """All numbers of the report, in milliseconds."""
    spans = run / "profile" / "spans"
    isolated = json.loads((spans / "isolated.json").read_text(encoding="utf-8"))
    rows = isolated["snapshots"]
    sense: dict = {v: {s: [] for s in (*SENSORS, "stack")} for v in VERSIONS}
    for row in rows:
        for v in VERSIONS:
            values = {k: 1000.0 * x for k, x in row["sensors"][v].items()}
            pack = 1000.0 * row["pack"][v]
            for s in SENSORS:
                read = READS_RENDER[v].get(s)
                sense[v][s].append(values[s] + (values[read] if read else 0.0) + (pack if s == "rgb" else 0.0))
            sense[v]["stack"].append(sum(values[s] for s in SENSORS) + pack)
    out: dict = {"budgets": {"step": STEP_MS, "chunk": CHUNK_MS, "model": MODEL_MS}, "spp": isolated["spp"]}
    out["sensors"] = {v: {s: stats(x) for s, x in sense[v].items()} for v in VERSIONS}
    for v in VERSIONS:
        for s in SENSORS:
            entry = out["sensors"][v][s]
            entry["step"], entry["chunk"] = verdict(entry, STEP_MS), verdict(entry, CHUNK_MS)
    out["models"], out["stacks"] = {}, {}
    for p in rows[0]["forwards"]:
        both = [1000.0 * x["forward_s"] for row in rows for v in VERSIONS for x in row["forwards"][p][v]]
        out["models"][p] = {**stats(both), "verdict": verdict(stats(both), MODEL_MS)}
        for v in VERSIONS:
            observed = sense[v]["rgb" if p == "smolvla" else "stack"]
            totals, models = [], []
            for value, row in zip(observed, rows, strict=True):
                for x in row["forwards"][p][v]:
                    models.append(1000.0 * (x["forward_s"] + x["observation_batch_s"]))
                    totals.append(value + models[-1])
            entry = {**stats(totals), "sense": float(np.median(observed)), "model": float(np.median(models))}
            entry["verdict"] = verdict(entry, CHUNK_MS)
            out["stacks"][f"{p}_{v}"] = entry
    out["stages"] = {v: dict.fromkeys(STAGES, 0.0) for v in VERSIONS}
    for line, micros in read_collapsed(spans / "isolated" / "spans.collapsed").items():
        frames = line.split(";")
        if frames[:2] != ["control_step", "sense"] or len(frames) < 4 or frames[2] not in VERSIONS:
            continue
        last = frames[-1]
        stage = {"mi.render": 0, "optix_denoise": 1, "exr_write": 2, "encode": 3}.get(
            last, 5 if last == "resize" else 4 if "apply_snapshot" in frames else 6
        )
        out["stages"][frames[2]][STAGES[stage]] += micros / 1000.0 / len(rows)
    actions = [1000.0 * x["env_step_s"] for x in isolated["actions"]]
    out["env_step"] = stats(actions)
    out["closed_loop"] = {
        k: {"realtime_factor": x["realtime_factor"], "age": 1000.0 * x["age"]["median_s"]}
        for k, x in closed_loop_table(run / "profile").items()
    }
    return out


def canvas(title: str, subtitle: str, *, left: float = 0.17, bottom: float = 0.13, top: float = 0.72):
    figure = plt.figure(figsize=(16, 9), dpi=120)
    figure.text(0.04, 0.945, title, fontsize=33, fontweight="bold", color=INK, va="top", linespacing=1.1)
    lines = title.count("\n") + 1
    figure.text(0.04, 0.945 - 0.056 * lines - 0.03, subtitle, fontsize=19, color=INK_2, va="center")
    axis = figure.add_axes((left, bottom, 0.96 - left, top - bottom))
    return figure, axis


def budget(axis, x: float, label: str, y: float = 1.015, ha: str = "center") -> None:
    axis.axvline(x, color=INK, linewidth=2, linestyle=(0, (5, 3)), zorder=5)
    axis.annotate(
        label, (x, y), xycoords=("data", "axes fraction"), ha=ha, va="bottom", fontsize=18, color=INK, fontweight="bold"
    )


def grid(axis, limit: float, unit: str = "milliseconds") -> None:
    axis.set_xlim(0, limit)
    axis.xaxis.grid(visible=True, color=GRID, linewidth=1)
    axis.set_axisbelow(True)
    axis.set_xlabel(unit, color=INK_2, fontsize=18)


def bar(axis, y: float, entry: dict, color: str, height: float = 0.34, limit: float = 1.0) -> None:
    axis.barh(y, entry["median"], height=height, color=color, zorder=3)
    axis.plot([entry["median"], entry["p95"]], [y, y], color=INK_2, linewidth=2.5, zorder=4, solid_capstyle="butt")
    axis.plot([entry["p95"]] * 2, [y - height / 4, y + height / 4], color=INK_2, linewidth=2.5, zorder=4)
    axis.text(
        max(entry["p95"], entry["median"]) + 0.008 * limit,
        y,
        ms(entry["median"]),
        va="center",
        fontsize=19,
        fontweight="bold",
        zorder=6,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )


def key(figure, items, x: float = 0.04, y: float = 0.035) -> None:
    for label, color in items:
        if color is None:
            figure.add_artist(plt.Line2D([x, x + 0.018], [y, y], color=INK_2, linewidth=2.5))
        else:
            figure.add_artist(Rectangle((x, y - 0.011), 0.018, 0.022, color=color, transform=figure.transFigure))
        figure.text(x + 0.024, y, label, fontsize=18, color=INK, va="center")
        x += 0.024 + 0.0098 * len(label) + 0.022


def fig_deadline(data: dict, title: str):
    figure, axis = canvas(
        title,
        "One action chunk at 20 Hz. The next chunk must be ready before the last action ends.",
        left=0.04,
        bottom=0.16,
    )
    axis.set_xlim(-2, CHUNK_MS + 60)
    axis.set_ylim(-0.3, 3.6)
    axis.set_yticks([])
    axis.set_xticks(np.arange(0, CHUNK_MS + 1, STEP_MS))
    axis.set_xlabel("milliseconds since the chunk started", color=INK_2, fontsize=18)
    axis.text(0, 3.32, "The robot plays 8 actions", fontsize=21, fontweight="bold")
    for i in range(int(CHUNK_MS / STEP_MS)):
        axis.add_patch(Rectangle((i * STEP_MS + 1, 2.55), STEP_MS - 2, 0.62, color="#d9d9d9"))
        axis.text((i + 0.5) * STEP_MS, 2.86, f"action {i + 1}", ha="center", va="center", fontsize=17)
    for y, v in ((1.35, "approximate"), (0.15, "physical")):
        entry = data["stacks"][f"act_{v}"]
        axis.text(0, y + 0.78, f"Meanwhile: all six {v} sensors, then ACT", fontsize=21, fontweight="bold")
        axis.add_patch(Rectangle((0, y), entry["sense"], 0.62, color=COLOR[v]))
        axis.add_patch(Rectangle((entry["sense"] + 1, y), max(entry["model"], 2), 0.62, color=MODEL))
        axis.text(
            8, y + 0.31, f"sense {ms(entry['sense'])}", va="center", fontsize=18, color="white", fontweight="bold"
        )
        end, spare = entry["sense"] + entry["model"], CHUNK_MS - entry["median"]
        note = f"ACT {ms(entry['model'])}" + (f"   {spare:.0f} ms to spare" if spare >= 0 else "")
        axis.text(end + 6, y + 0.31, note, va="center", fontsize=18)
    axis.axvline(CHUNK_MS, color=INK, linewidth=2.5, linestyle=(0, (5, 3)))
    axis.text(CHUNK_MS + 4, 2.86, "deadline\n400 ms", fontsize=19, fontweight="bold", va="center")
    return figure


def fig_sensors(data: dict, title: str):
    figure, axis = canvas(title, "Time to simulate one measurement, each sensor on its own")
    limit = max(CHUNK_MS * 1.08, 1.15 * max(data["sensors"][v][s]["p95"] for v in VERSIONS for s in SENSORS))
    grid(axis, limit)
    for i, s in enumerate(SENSORS):
        for v, shift in (("approximate", -0.2), ("physical", 0.2)):
            bar(axis, i + shift, data["sensors"][v][s], COLOR[v], limit=limit)
    axis.set_yticks(range(len(SENSORS)), [NAMES[s] for s in SENSORS], fontsize=22)
    axis.set_ylim(len(SENSORS) - 0.45, -0.55)
    budget(axis, STEP_MS, "one action: 50 ms")
    budget(axis, CHUNK_MS, "one chunk: 400 ms")
    key(figure, [("approximate", APPROXIMATE), ("physical", PHYSICAL), ("line reaches the 95th percentile", None)])
    return figure


def fig_models(data: dict, title: str):
    figure, axis = canvas(title, "Forward pass: from a ready observation to the next actions")
    limit = 1.2 * max(MODEL_MS, *(x["p95"] for x in data["models"].values()))
    grid(axis, limit)
    shown = [p for p in POLICIES if p in data["models"]]
    for i, p in enumerate(shown):
        bar(axis, i, data["models"][p], MODEL, height=0.42, limit=limit)
    axis.set_yticks(range(len(shown)), [POLICIES[p] for p in shown], fontsize=24)
    axis.set_ylim(len(shown) - 0.4, -0.6)
    budget(axis, MODEL_MS, "model budget: 50 ms")
    key(figure, [("forward pass", MODEL), ("line reaches the 95th percentile", None)])
    return figure


def fig_stacks(data: dict, title: str):
    figure, axis = canvas(title, "Sensing plus model, from a new observation to a ready chunk", left=0.27)
    limit = max(CHUNK_MS * 1.12, 1.32 * max(x["p95"] for x in data["stacks"].values()))
    grid(axis, limit)
    labels, y = [], 0.0
    for p in (p for p in POLICIES if p in data["models"]):
        for v in VERSIONS:
            entry = data["stacks"][f"{p}_{v}"]
            axis.barh(y, entry["sense"], height=0.5, color=COLOR[v], zorder=3)
            axis.barh(y, entry["model"], left=entry["sense"] + 0.002 * limit, height=0.5, color=MODEL, zorder=3)
            end = entry["sense"] + entry["model"]
            axis.plot([end, entry["p95"]], [y, y], color=INK_2, linewidth=2.5, zorder=4)
            axis.plot([entry["p95"]] * 2, [y - 0.12, y + 0.12], color=INK_2, linewidth=2.5, zorder=4)
            axis.text(
                max(end, entry["p95"]) + 0.01 * limit,
                y,
                f"{ms(entry['median'])}  {entry['verdict']}",
                va="center",
                fontsize=19,
                fontweight="bold",
                zorder=6,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            )
            what = "RGB only" if p == "smolvla" else "all six"
            labels.append((y, f"{POLICIES[p]}, {what}, {v}"))
            y += 0.75
        y += 0.45
    axis.set_yticks([a for a, _ in labels], [b for _, b in labels], fontsize=20)
    axis.set_ylim(y - 0.75, -0.5)
    budget(axis, CHUNK_MS, "one chunk: 400 ms")
    key(
        figure,
        [
            ("approximate sensing", APPROXIMATE),
            ("physical sensing", PHYSICAL),
            ("model", MODEL),
            ("line reaches the 95th percentile", None),
        ],
    )
    return figure


def fig_stages(data: dict, title: str):
    figure, axis = canvas(title, "All six sensors, mean time per observation, split by stage")
    totals = {v: sum(data["stages"][v].values()) for v in VERSIONS}
    limit = 1.14 * max(totals.values())
    grid(axis, limit)
    for y, v in enumerate(VERSIONS):
        left = 0.0
        for stage, color in zip(STAGES, STAGE_COLORS, strict=True):
            value = data["stages"][v][stage]
            axis.barh(y, value, left=left, height=0.5, color=color, zorder=3, edgecolor="white", linewidth=2)
            if value > 0.045 * limit:
                inside = "white" if color in (STAGE_COLORS[0], STAGE_COLORS[2]) else INK
                axis.text(
                    left + value / 2,
                    y,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    color=inside,
                    fontsize=20,
                    fontweight="bold",
                    zorder=6,
                )
            left += value
        axis.text(left + 0.01 * limit, y, ms(left), va="center", fontsize=21, fontweight="bold")
    axis.set_yticks(range(2), ["Approximate", "Physical"], fontsize=24)
    axis.set_ylim(1.55, -0.55)
    key(figure, list(zip(STAGES, STAGE_COLORS, strict=True)))
    return figure


def fig_renders(title: str):
    figure, axis = canvas(
        title,
        "Physical sensors. Each box on the left is one Mitsuba render; a line means “reads this render”.",
        left=0.04,
    )
    axis.axis("off")
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 100)
    sensors = ["RGB", "Polarization", "Stereo pair", "iToF depth", "Events"]
    before = (
        "Until 11 December",
        ["Polarization (Stokes)", "Stereo left", "Stereo right", "Depth", "Events"],
        [(0, 0), (0, 1), (1, 2), (2, 2), (3, 3), (4, 4)],
    )
    now = (
        "Now",
        ["RGB + depth", "Polarization (Stokes)", "Stereo left", "Stereo right", "Events"],
        [(0, 0), (1, 1), (2, 2), (3, 2), (0, 3), (4, 4)],
    )
    for x, (name, renders, links) in ((0, before), (53, now)):
        axis.text(x, 96, name, fontsize=25, fontweight="bold")
        ys = [80 - 18 * i for i in range(5)]
        for a, b in links:
            hot = b == 0
            axis.plot(
                [x + 21, x + 32],
                [ys[a], ys[b]],
                color=PHYSICAL if hot else "#a8a8a8",
                linewidth=5 if hot else 2.5,
                zorder=1,
            )
        for y, label in zip(ys, renders, strict=True):
            axis.add_patch(
                FancyBboxPatch((x, y - 5), 21, 10, boxstyle="round,pad=0,rounding_size=1", fc=SOFT, ec="#a8a8a8")
            )
            axis.text(x + 10.5, y, label, ha="center", va="center", fontsize=18)
        for y, label in zip(ys, sensors, strict=True):
            hot = label == "RGB"
            axis.add_patch(
                FancyBboxPatch(
                    (x + 32, y - 5),
                    15,
                    10,
                    boxstyle="round,pad=0,rounding_size=1",
                    fc="#ffe5d8" if hot else "white",
                    ec=PHYSICAL if hot else "#a8a8a8",
                )
            )
            axis.text(x + 39.5, y, label, ha="center", va="center", fontsize=18, fontweight="bold" if hot else "normal")
    figure.text(
        0.04,
        0.05,
        "Stereo never came from the polarization render. The IMU needs no render.",
        fontsize=19,
        color=INK,
    )
    return figure


def titles(data: dict) -> dict[str, str]:
    """Sentence titles. Each number is read from the data."""
    sensors, stacks, stages = data["sensors"], data["stacks"], data["stages"]
    slow = max(SENSORS, key=lambda s: sensors["physical"][s]["median"])
    late = [k for k, x in stacks.items() if x["verdict"] != "ready"]
    share = {v: 100 * stages[v]["Render + readback"] / sum(stages[v].values()) for v in VERSIONS}
    return {
        "1_deadline": "The robot needs a new set of actions every 400 ms",
        "2_sensors": f"{NAMES[slow]} is the slowest sensor: {ms(sensors['physical'][slow]['median'])} physical,\n"
        f"{ms(sensors['approximate'][slow]['median'])} approximate",
        "3_models": f"ACT and Diffusion need under {np.ceil(max(data['models'][p]['p95'] for p in ('act', 'diffusion'))):.0f} ms"
        + (f";\nSmolVLA needs {ms(data['models']['smolvla']['median'])}" if "smolvla" in data["models"] else ""),
        "4_stacks": "Every sensor and model combination meets the 400 ms deadline"
        if not late
        else f"{len(late)} of {len(stacks)} combinations do not reliably meet the 400 ms deadline",
        "5_stages": f"Ray tracing takes {share['physical']:.0f}% of physical sensing\nand {share['approximate']:.0f}% of approximate sensing",
        "6_renders": "RGB used to be cut out of the polarization render.\nIt now has its own",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, help="second run of the same profile, to report how far they agree")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = collect(args.run_dir)
    if args.repeat:
        data["repeat"] = collect(args.repeat)
    args.out.mkdir(parents=True, exist_ok=True)
    text = titles(data)
    figures = {
        "1_deadline": fig_deadline(data, text["1_deadline"]),
        "2_sensors": fig_sensors(data, text["2_sensors"]),
        "3_models": fig_models(data, text["3_models"]),
        "4_stacks": fig_stacks(data, text["4_stacks"]),
        "5_stages": fig_stages(data, text["5_stages"]),
        "6_renders": fig_renders(text["6_renders"]),
    }
    for name, figure in figures.items():
        figure.savefig(args.out / f"{name}.png")
        plt.close(figure)
    data["titles"] = {k: v.replace("\n", " ") for k, v in text.items()}
    (args.out / "numbers.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"event=team_figures out={args.out} figures={len(figures)}")


if __name__ == "__main__":
    main()
