"""Pictures and videos that let a person check the data and the policies of finished runs.

    uv run python scripts/experiments/verify_run.py --run <run> [--run <run2>] --out <folder> [--only sensors|videos]

``sensors``: for each demo set, one sheet with every image sensor (fast and physical, at four steps of one demo),
the IMU curves, a video of all sensors over that demo, and the value ranges. Data comes from ``observations.npz``,
so the pictures show what the policies trained on.

``videos``: for each eval, one success and one failure. The left view is rendered again from the recorded joint
angles and T pose, so it shows the motion that was scored. The right side has the RGB image the policy received at
its last plan, and the recorded paths from above. No policy runs again.

``index.html`` in ``--out`` shows everything. Finished files are kept, so the same command resumes.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sensor_sim.tasks.place_t.geometry import TEE_RECTS, footprint_overlap

SCENE = "kitchen1"
VERSIONS = ("fast", "physical")
MAX_EVENTS = 3.0  # log(1 + count) drawn at full color
MAX_DOLP = {"fast": 0.5, "physical": 0.1}
SIDE_PX, PANEL_PX, HEAD_PX = 480, 240, 44
CONTROL_HZ = 20
FOOTPRINT_TOLERANCE = 0.02  # coverage recomputed from the trace against the scored coverage


# ---------------------------------------------------------------- sensor pictures


def gray(values: np.ndarray, low: float, high: float) -> np.ndarray:
    level = np.clip((values - low) / (high - low), 0, 1)
    return np.repeat((255 * level).astype(np.uint8)[..., None], 3, -1)


def signed(values: np.ndarray, limit: float) -> np.ndarray:
    """Blue below zero, white at zero, red above."""
    return (255 * plt.get_cmap("RdBu_r")(np.clip(values / limit, -1, 1) / 2 + 0.5)[..., :3]).astype(np.uint8)


def photo(image: np.ndarray, white: float) -> np.ndarray:
    return (255 * np.clip(image / white, 0, 1) ** (1 / 2.2)).astype(np.uint8).transpose(1, 2, 0)


def sensor_views(
    data: dict[str, np.ndarray], version: str, step: int, white: dict[str, float]
) -> dict[str, np.ndarray]:
    """Every image sensor of one step as uint8 pictures with fixed scales."""
    get = {name: data[f"{version}_{name}"][step] for name in ("rgb", "polarization", "stereo", "stereo_right", "itof")}
    events = data[f"{version}_events"][step]
    left, right = get["stereo"], get["stereo_right"]
    angle = np.mod(np.arctan2(get["itof"][1], get["itof"][0]), 2 * np.pi)
    signal = get["itof"][2] > 0.2  # without a signal the phase means nothing
    low, high = np.percentile(angle[signal] if signal.any() else angle, (2, 70))  # the counter and the T
    ink = np.clip(events / MAX_EVENTS, 0, 1)
    limit = MAX_DOLP[version]
    return {
        "RGB": photo(get["rgb"], white["rgb"]),
        f"Polarization: degree, 0 to {limit:.0%}": gray(get["polarization"][0], 0, limit),
        "Polarization: S1/S0": signed(get["polarization"][1], limit),
        "Polarization: S2/S0": signed(get["polarization"][2], limit),
        "Stereo left": photo(left, white["stereo"]),
        "Stereo right": photo(right, white["stereo"]),
        "Stereo: left minus right": signed((left - right).mean(0), 0.3 * white["stereo"]),
        "iToF phase: near dark, far bright": gray(np.where(signal, angle, low), low, max(high, low + 1e-3)),
        "iToF amplitude": gray(get["itof"][2], 0, 1),
        "Events: + red, - blue": (255 * (1 - np.stack([ink[1], np.maximum(ink[0], ink[1]), ink[0]], -1))).astype(
            np.uint8
        ),
    }


def sensor_warnings(ranges: dict) -> list[str]:
    """Inputs with invalid values, or with no content in more than 5 % of the steps.

    The first event image of an episode is empty, because events need two frames.
    """
    found = []
    for key, r in ranges.items():
        if r["invalid"]:
            found.append(f"{key} has {r['invalid']} invalid values")
        if r["blank"] > 0.05 * r["steps"]:
            found.append(f"{key} is constant in {r['blank']} of {r['steps']} steps")
    return found


def label(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, size: int = 14, fill="black") -> None:
    draw.text(xy, text, fill=fill, font=ImageFont.load_default(size))


def encode(path: Path, frames, rate: int) -> None:
    """Write H.264 that browsers play. The file appears only when it is complete."""
    process, temporary = None, path.with_suffix(".part.mp4")
    for frame in frames:
        if process is None:
            height, width = frame.shape[:2]
            process = subprocess.Popen(
                [
                    *("ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"),
                    *("-r", str(rate), "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p"),
                    *("-movflags", "+faststart", str(temporary)),
                ],
                stdin=subprocess.PIPE,
            )
        assert process.stdin is not None
        process.stdin.write(frame.tobytes())
    if process is None or process.stdin is None:
        raise ValueError(f"no frames for {path}")
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg failed for {path}")
    temporary.replace(path)


def sensor_report(folder: Path, out: Path, name: str) -> dict:
    """The sheet, the IMU curves, the video and the value ranges of one demo set."""
    rows = json.loads((folder / "transitions.json").read_text(encoding="utf-8"))
    count = sum(row.get("episode", 0) == rows[0].get("episode", 0) for row in rows)
    touched = [i for i in range(count) if float(rows[i].get("hand_contact_n", 0.0)) > 1e-4]
    first = touched[0] if touched else count // 3
    last = touched[-1] if touched else 2 * count // 3
    steps = [1, max(first // 2, 2), (first + last) // 2, count - 1]
    with np.load(folder / "observations.npz") as stored:
        names = [
            f"{v}_{s}"
            for v in VERSIONS
            for s in ("rgb", "polarization", "stereo", "stereo_right", "itof", "events", "imu")
        ]
        data, ranges = {}, {}
        for key in names:
            array = stored[key]
            flat = array.reshape(len(array), array.shape[1], -1)
            ranges[key] = {
                "min": [round(float(v), 3) for v in flat.min(axis=(0, 2))],
                "max": [round(float(v), 3) for v in flat.max(axis=(0, 2))],
                "invalid": int((~np.isfinite(flat)).sum()),
                "blank": int((flat.std(axis=(1, 2)) == 0).sum()),
                "repeated": int((np.abs(np.diff(flat, axis=0)).max(axis=(1, 2)) == 0).sum()),
                "steps": len(array),
            }
            data[key] = array[:count].copy()
            del array, flat
    white = {v: {s: max(float(np.percentile(data[f"{v}_{s}"], 99)), 1e-9) for s in ("rgb", "stereo")} for v in VERSIONS}
    views = [[sensor_views(data, v, step, white[v]) for step in steps] for v in VERSIONS]
    left, top, cell = 150, 46, 132
    sheet = Image.new("RGB", (left + 8 * cell + 12, top + len(views[0][0]) * cell), "white")
    draw = ImageDraw.Draw(sheet)
    for side, version in enumerate(VERSIONS):
        for column, step in enumerate(steps):
            x = left + (side * 4 + column) * cell + side * 12
            label(draw, (x, 24), f"step {step}")
            if column == 0:
                label(draw, (x, 4), f"{version} sensors", 16)
            for row, picture in enumerate(views[side][column].values()):
                sheet.paste(Image.fromarray(picture), (x, top + row * cell))
    for row, (first_name, second) in enumerate(zip(views[0][0], views[1][0], strict=True)):
        text = first_name if first_name == second else f"{first_name}\n(physical: to {MAX_DOLP['physical']:.0%})"
        label(draw, (4, top + row * cell + 40), text.replace(": ", ":\n"), 12)
    sheet.save(out / f"{name}.png")

    figure, axes = plt.subplots(1, 2, figsize=(11, 2.8), layout="constrained")
    for axis, part, title in ((axes[0], slice(0, 3), "IMU channels 1-3"), (axes[1], slice(3, 6), "IMU channels 4-6")):
        for channel, color in zip(range(3), ("#257de0", "#f47230", "#00b894"), strict=True):
            for version, style in (("fast", "--"), ("physical", "-")):
                values = data[f"{version}_imu"][:, part][:, channel]
                axis.plot(values, style, color=color, lw=1, label=f"{version} {'xyz'[channel]}")
        axis.set(title=title, xlabel="control step", ylabel="policy input")
        axis.legend(fontsize=6, ncol=3)
    figure.savefig(out / f"{name}-imu.png", dpi=110)
    plt.close(figure)

    def frames():
        for step in range(count):
            image = Image.new("RGB", (5 * 140, 4 * 152 + 20), "white")
            pen = ImageDraw.Draw(image)
            label(pen, (4, 2), f"{name}, demo 0, step {step}. Upper two rows: fast. Lower two rows: physical.", 13)
            for side, version in enumerate(VERSIONS):
                for index, (title, picture) in enumerate(sensor_views(data, version, step, white[version]).items()):
                    x, y = (index % 5) * 140 + 6, 20 + (side * 2 + index // 5) * 152
                    label(pen, (x, y + 4), title.split(", 0 to")[0].replace("Polarization", "Pol."), 10)
                    image.paste(Image.fromarray(picture), (x, y + 20))
            yield np.asarray(image)

    encode(out / f"{name}.mp4", frames(), 10)
    return ranges


# ---------------------------------------------------------------- policy videos


def outline(position, yaw: float) -> list[np.ndarray]:
    """The corners of the T's two boxes in world xy."""
    turn = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    corners = [np.array([[a, b], [c, b], [c, d], [a, d]]) for a, b, c, d in TEE_RECTS]
    return [box @ turn.T + np.asarray(position)[:2] for box in corners]


def top_view(episode: dict, step: int) -> Image.Image:
    """The goal, the T and both paths from above. 30 cm across; the start-to-goal direction points up."""
    image = Image.new("RGB", (PANEL_PX, PANEL_PX), "white")
    draw = ImageDraw.Draw(image)
    start, goal = episode["t_m"][0][:2], episode["goal_m"][:2]
    up = (goal - start) / max(float(np.linalg.norm(goal - start)), 1e-9)
    axes = np.stack([np.array([up[1], -up[0]]), up])
    middle, scale = (start + goal) / 2, PANEL_PX / 0.30

    def pixels(points) -> list[tuple[float, float]]:
        local = (np.atleast_2d(points)[:, :2] - middle) @ axes.T * scale
        return [(PANEL_PX / 2 + float(x), PANEL_PX / 2 - float(y)) for x, y in local]

    for box in outline(episode["t_m"][step], float(episode["t_yaw_rad"][step])):
        draw.polygon(pixels(box), fill="#f2a65a")
    for box in outline(goal, float(episode["goal_yaw_rad"])):
        draw.polygon(pixels(box), outline="#0a9b3c", width=2)
    if step:
        draw.line(pixels(episode["t_m"][: step + 1]), fill="#b35400", width=2)
        draw.line(pixels(episode["pinch_m"][: step + 1]), fill="#257de0", width=2)
    x, y = pixels(episode["pinch_m"][step])[0]
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#257de0")
    label(draw, (4, 2), "from above: hand blue, T orange", 11)
    return image


class Replay:
    """Renders recorded joint angles and T poses from a fixed camera beside the counter."""

    def __init__(self, challenge: str, spp: int) -> None:
        from sensor_sim.robots.franka.control import panda_model
        from sensor_sim.scenes.placement import load_placement
        from sensor_sim.sensors.mitsuba.wrist import MitsubaWrist
        from sensor_sim.sim.base import room_pose

        self.model = panda_model()
        self.base = np.asarray(room_pose(dict(load_placement(SCENE)))["base"], dtype=np.float64)
        # The dim room would be black in a video, so it is shown with its normal light.
        self.camera = MitsubaWrist(
            SCENE, spp, film_px=SIDE_PX, challenge="" if challenge == "dim" else challenge, room_colors=True
        )
        self.spp, self.white = spp, 0.0

    def close(self) -> None:
        self.camera.close()

    def frame(self, episode: dict, step: int) -> np.ndarray:
        from sensor_sim.robots.franka.control import mitsuba_snapshot

        pose = mitsuba_snapshot(
            self.model, episode["state"][step][:7], self.base, episode["t_m"][step], float(episode["t_yaw_rad"][step])
        )
        middle = (episode["t_m"][0] + episode["goal_m"]) / 2 + [0, 0, 0.03]
        along = episode["goal_m"][:2] - episode["t_m"][0][:2]
        along = along / np.linalg.norm(along)
        across = np.array([along[1], -along[0]])
        origin = middle + [*(0.42 * across + 0.22 * along), 0.30]
        pose["wrist_camera"] = {
            **pose["wrist_camera"],
            "origin_m": origin.tolist(),
            "target_m": middle.tolist(),
            "up": [0.0, 0.0, 1.0],
            "fov_deg": 42.0,
        }
        packet = {"mitsuba_snapshot": pose, "snapshot_id": f"replay-{step}", "physics_step": step}
        rgb = self.camera(packet, "rgb", spp=self.spp)["rgb"]
        if not self.white:
            self.white = max(float(np.percentile(rgb, 97)), 1e-6)
        return (255 * np.clip(rgb / self.white, 0, 1) ** (1 / 2.2)).astype(np.uint8)


def load_episode(trace, index: int) -> dict:
    length, images = int(trace["length"][index]), int(trace["image_count"][index])
    episode = {
        key: trace[key][index][:length] for key in ("state", "pinch_m", "t_m", "t_yaw_rad", "contact_n", "coverage")
    }
    episode.update({key: trace[key][index] for key in ("goal_m", "goal_yaw_rad", "seed")})
    episode.update(image=trace["image"][index][:images], image_step=trace["image_step"][index][:images])
    return episode


def video_frames(replay: Replay, episode: dict, title: str, outcome: str):
    length = len(episode["t_yaw_rad"])
    for step in range(length):
        canvas = Image.new("RGB", (SIDE_PX + PANEL_PX, SIDE_PX + HEAD_PX), "white")
        draw = ImageDraw.Draw(canvas)
        label(draw, (6, 3), title, 15)
        touching = "touching the T" if episode["contact_n"][step] > 1e-4 else ""
        status = f"{step / CONTROL_HZ:4.1f} s   coverage {100 * episode['coverage'][step]:3.0f} %   {touching}"
        label(draw, (6, 23), f"{status}   result: {outcome}", 13)
        canvas.paste(Image.fromarray(replay.frame(episode, step)), (0, HEAD_PX))
        shown = int(np.searchsorted(episode["image_step"], step, side="right")) - 1
        seen = Image.fromarray(episode["image"][max(shown, 0)]).resize((PANEL_PX, PANEL_PX), Image.Resampling.NEAREST)
        canvas.paste(seen, (SIDE_PX, HEAD_PX))
        label(draw, (SIDE_PX + 4, HEAD_PX + 2), "RGB at the last plan", 11, "red")
        canvas.paste(top_view(episode, step), (SIDE_PX, HEAD_PX + PANEL_PX))
        yield np.asarray(canvas)


def evals(run: Path) -> list[dict]:
    """Every finished eval of a run and its challenge folders that has a trace."""
    found = []
    for root in (run, *sorted(path for path in (run / "challenges").glob("*") if path.is_dir())):
        for result in sorted((root / "eval" / SCENE).glob("*/*/*/seed*.json")):
            version, condition, policy = result.parts[-4:-1]
            trace = root / "traces" / SCENE / version / condition / policy / f"{result.stem}.npz"
            if not trace.is_file():
                continue
            challenge = root.name if root != run else ""
            if "-in_" in result.stem:
                challenge = result.stem.split("-in_")[1]
            group = "main" if root == run else f"trained in {root.name}"
            found.append(
                dict(
                    result=result, trace=trace, version=version, condition=condition, policy=policy, key=result.stem[4:],
                    challenge=challenge, group=group,
                )
            )  # fmt: skip
    return found


def check_trace(trace, episodes: list[dict]) -> list[str]:
    """Contradictions between the recorded motion and the scores."""
    found = []
    if len(trace["length"]) != len(episodes):
        return [f"{len(trace['length'])} traces for {len(episodes)} episodes"]
    for index, record in enumerate(episodes):
        episode = load_episode(trace, index)
        if int(episode["seed"]) != int(record["seed"]):
            found.append(f"episode {index}: seeds differ")
        last = footprint_overlap(
            episode["t_m"][-1], float(episode["t_yaw_rad"][-1]), episode["goal_m"], float(episode["goal_yaw_rad"])
        )["coverage"]
        # The score is taken after the last step, and the trace stores the pose before it.
        if abs(last - float(record["coverage"])) > FOOTPRINT_TOLERANCE and episode["contact_n"][-1] <= 1e-4:
            found.append(f"episode {index}: coverage {last:.2f} in the trace, {float(record['coverage']):.2f} scored")
        if (record["coverage"] >= 0.80) != bool(record["success"]):
            found.append(f"episode {index}: success does not match its coverage")
        if np.abs(np.diff(episode["state"][:, :7], axis=0)).max() > 0.35:
            found.append(f"episode {index}: a joint jumps more than 0.35 rad in one step")
    return found


def make_videos(run: Path, name: str, out: Path, spp: int, limit: int, match: str) -> list[dict]:
    cells = [cell for cell in evals(run) if match in str(cell["result"])]
    cells.sort(key=lambda cell: cell["challenge"])  # one loaded room at a time
    replay, loaded, done = None, None, []
    for cell in cells[: limit or None]:
        episodes = json.loads(cell["result"].read_text(encoding="utf-8"))["episodes"]
        with np.load(cell["trace"]) as stored:
            trace = {key: stored[key] for key in stored.files}
        problems = check_trace(trace, episodes)
        wins = [i for i, episode in enumerate(episodes) if episode["success"]]
        losses = [i for i, episode in enumerate(episodes) if not episode["success"]]
        videos = []
        for index in (*wins[:1], *losses[:1]):
            kind = "success" if episodes[index]["success"] else "failure"
            stem = f"{name}-{cell['group']}-{cell['policy']}-{cell['condition']}-{cell['version']}-{cell['key']}-{kind}"
            path = out / f"{stem.replace(' ', '-').replace('+', '-')}.mp4"
            videos.append((path.name, kind, index))
            if path.is_file():
                continue
            if replay is None or loaded != cell["challenge"]:
                if replay is not None:
                    replay.close()
                replay, loaded = Replay(cell["challenge"], spp), cell["challenge"]
            title = f"{cell['policy']} {cell['condition']} {cell['version']}, seed {cell['key']}, episode {index}"
            outcome = str(episodes[index].get("outcome", kind)).replace("_", " ")
            encode(path, video_frames(replay, load_episode(trace, index), title, outcome), CONTROL_HZ)
            print(f"event=verify_video path={path}", flush=True)
        keep = {key: cell[key] for key in ("group", "policy", "condition", "version", "key")}
        done.append(
            {
                **keep,
                "run": name,
                "successes": len(wins),
                "episodes": len(episodes),
                "videos": videos,
                "problems": problems,
            }
        )
    if replay is not None:
        replay.close()
    return done


# ---------------------------------------------------------------- page


def write_index(out: Path, sensors: dict, cells: list[dict]) -> None:
    parts = [
        "<!doctype html><meta charset=utf-8><title>Check of the push-T runs</title><style>body{font:15px sans-serif;"
        "margin:24px;max-width:1500px}img,video{max-width:100%;border:1px solid #ccc}table{border-collapse:collapse;"
        "font-size:13px}td,th{border:1px solid #ccc;padding:3px 7px;text-align:left}.row{display:flex;gap:12px;"
        "flex-wrap:wrap}.bad{color:#b00020}</style><h1>Check of the push-T runs</h1>"
    ]
    problems = [(cell, text) for cell in cells for text in cell["problems"]]
    parts.append(
        f"<p>{len(sensors)} demo sets, {len(cells)} evals, {len(problems)} contradictions between traces and scores.</p>"
    )
    parts += [
        f"<p class=bad>{html.escape(' '.join((c['run'], c['policy'], c['condition'], c['version'], c['key'])))}: {html.escape(t)}</p>"
        for c, t in problems[:50]
    ]
    parts += [
        f"<p class=bad>{html.escape(name)}: {html.escape(text)}</p>"
        for name, ranges in sensors.items()
        for text in sensor_warnings(ranges)
    ]
    for name, ranges in sensors.items():
        parts.append(f"<h2>Sensors: {html.escape(name)}</h2><img src='{name}.png'><br><img src='{name}-imu.png'><br>")
        parts.append(
            f"<video src='{name}.mp4' controls preload=none width=700></video><details><summary>Value ranges</summary><table>"
        )
        parts.append(
            "<tr><th>input<th>min per channel<th>max per channel<th>invalid values<th>blank steps<th>repeated steps<th>steps</tr>"
        )
        for key, r in ranges.items():
            parts.append(
                f"<tr><td>{key}<td>{r['min']}<td>{r['max']}<td>{r['invalid']}<td>{r['blank']}<td>{r['repeated']}<td>{r['steps']}</tr>"
            )
        parts.append("</table></details>")
    for group in dict.fromkeys((cell["run"], cell["group"], cell["policy"]) for cell in cells):
        parts.append(f"<h2>Videos: {html.escape(', '.join(group))}</h2>")
        for cell in (c for c in cells if (c["run"], c["group"], c["policy"]) == group):
            title = (
                f"{cell['condition']} {cell['version']}, seed {cell['key']}: {cell['successes']} of {cell['episodes']}"
            )
            parts.append(f"<h3>{html.escape(title)}</h3><div class=row>")
            for file, kind, index in cell["videos"]:
                parts.append(
                    f"<div>{kind}, episode {index}<br><video src='{file}' controls preload=none width=600></video></div>"
                )
            parts.append("</div>")
    (out / "index.html").write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="run folder, or name=folder; repeat for more")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=("sensors", "videos"))
    parser.add_argument("--spp", type=int, default=64, help="samples per pixel of the side view")
    parser.add_argument("--limit", type=int, default=0, help="make videos of the first N evals only")
    parser.add_argument("--match", default="", help="only evals whose result path contains this text")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sensors, cells = {}, []
    seen: set[int] = set()
    for entry in args.run:
        name, _, folder = entry.rpartition("=")
        run = Path(folder)
        name = name or run.name
        sets = {"demos": run / "episodes", "heldout": run / "episodes_heldout"}
        for challenge in sorted((run / "challenges").glob("*")):
            sets[f"demos-{challenge.name}"] = challenge / "episodes"
        if args.only != "videos":
            for part, root in sets.items():
                stored = root / SCENE / "observations.npz"
                if not stored.is_file() or stored.stat().st_size in seen:
                    continue  # still being collected, or a copy of a set that is already shown
                seen.add(stored.stat().st_size)
                title = f"{name}-{part}"
                cache = args.out / f"{title}.json"
                if not cache.is_file():
                    cache.write_text(json.dumps(sensor_report(stored.parent, args.out, title)), encoding="utf-8")
                sensors[title] = json.loads(cache.read_text(encoding="utf-8"))
                print(f"event=verify_sensors set={title}", flush=True)
                for text in sensor_warnings(sensors[title]):
                    print(f"event=verify_warning set={title} text={text.replace(' ', '_')}", flush=True)
        if args.only != "sensors":
            cells += make_videos(run, name, args.out, args.spp, args.limit, args.match)
    write_index(args.out, sensors, cells)
    bad = sum(len(cell["problems"]) for cell in cells)
    print(
        f"event=verify_done out={args.out / 'index.html'} sets={len(sensors)} evals={len(cells)} contradictions={bad}"
    )


if __name__ == "__main__":
    main()
