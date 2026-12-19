"""Pictures and videos that let a person check the data and the policies of finished runs.

    uv run python scripts/experiments/verify_run.py --run <run> [--run <run2>] --out <folder> [--only sensors|videos]

``sensors``: for each demo set, one sheet with every image sensor (approximate and physical, at four steps of one demo),
the IMU curves, a video of all sensors over that demo, and the value ranges. Data comes from ``observations.npz``,
so the pictures show what the policies trained on.

``videos``: for each eval, one success and one failure. The large view is rendered again from the recorded joint
angles and T pose, so it shows the motion that was scored. Beside it are the RGB image the policy received at its
last plan and the recorded paths from above. Below are the other sensors the policy read at that plan. The trace
keeps only the RGB image, so the sensors are measured again from the recorded motion, with the same settings and
seeds. The measured RGB is compared with the recorded one. No policy runs again.

``index.html`` in ``--out`` shows everything. Finished files are kept, so the same command resumes.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sensor_sim.tasks.place_t.geometry import TEE_RECTS, footprint_overlap

SCENE = "kitchen1"
VERSIONS = ("approximate", "physical")
MAX_EVENTS = 3.0  # log(1 + count) drawn at full color
MAX_DOLP = {"approximate": 0.5, "physical": 0.1}
SIDE_PX, PANEL_PX, HEAD_PX = 480, 240, 64
TILE_PX, TILE_HEAD_PX, TILES_PER_ROW = 136, 18, 5
CONTROL_HZ = 20
FOOTPRINT_TOLERANCE = 0.02  # coverage recomputed from the trace against the scored coverage
RGB_TOLERANCE = 8.0  # mean difference of the measured and the recorded RGB image, in levels of 255
IMAGES = ("rgb", "polarization", "stereo", "stereo_right", "itof", "events")
SENSOR_TEXT = {
    "rgb": "RGB", "polarization": "polarization", "stereo": "stereo (both eyes)", "itof": "iToF", "events": "events",
    "imu": "IMU",
}  # fmt: skip
POLICY_TEXT = {"act": "ACT", "diffusion": "Diffusion", "smolvla": "SmolVLA"}


# ---------------------------------------------------------------- sensor pictures


def gray(values: np.ndarray, low: float, high: float) -> np.ndarray:
    level = np.clip((values - low) / (high - low), 0, 1)
    return np.repeat((255 * level).astype(np.uint8)[..., None], 3, -1)


def signed(values: np.ndarray, limit: float) -> np.ndarray:
    """Blue below zero, white at zero, red above."""
    return (255 * plt.get_cmap("RdBu_r")(np.clip(values / limit, -1, 1) / 2 + 0.5)[..., :3]).astype(np.uint8)


def photo(image: np.ndarray, white: float) -> np.ndarray:
    return (255 * np.clip(image / white, 0, 1) ** (1 / 2.2)).astype(np.uint8).transpose(1, 2, 0)


def sensor_views(images: dict[str, np.ndarray], version: str, white: dict[str, float]) -> dict[str, np.ndarray]:
    """The image sensors in ``images`` (one step) as uint8 pictures with fixed scales."""
    views = {}
    if "rgb" in images:
        views["RGB"] = photo(images["rgb"], white["rgb"])
    if "polarization" in images:
        limit = MAX_DOLP[version]
        views[f"Polarization: degree, 0 to {limit:.0%}"] = gray(images["polarization"][0], 0, limit)
        views["Polarization: S1/S0"] = signed(images["polarization"][1], limit)
        views["Polarization: S2/S0"] = signed(images["polarization"][2], limit)
    if "stereo" in images:
        left, right = images["stereo"], images["stereo_right"]
        views["Stereo left"] = photo(left, white["stereo"])
        views["Stereo right"] = photo(right, white["stereo"])
        views["Stereo: left minus right"] = signed((left - right).mean(0), 0.3 * white["stereo"])
    if "itof" in images:
        angle = np.mod(np.arctan2(images["itof"][1], images["itof"][0]), 2 * np.pi)
        signal = images["itof"][2] > 0.2  # without a signal the phase means nothing
        low, high = np.percentile(angle[signal] if signal.any() else angle, (2, 70))  # the counter and the T
        views["iToF phase: near dark, far bright"] = gray(np.where(signal, angle, low), low, max(high, low + 1e-3))
        views["iToF amplitude"] = gray(images["itof"][2], 0, 1)
    if "events" in images:
        ink = np.clip(images["events"] / MAX_EVENTS, 0, 1)
        colors = np.stack([ink[1], np.maximum(ink[0], ink[1]), ink[0]], -1)
        views["Events: + red, - blue"] = (255 * (1 - colors)).astype(np.uint8)
    return views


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

    def pictures(version: str, step: int) -> dict[str, np.ndarray]:
        return sensor_views({key: data[f"{version}_{key}"][step] for key in IMAGES}, version, white[version])

    views = [[pictures(v, step) for step in steps] for v in VERSIONS]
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
            for version, style in (("approximate", "--"), ("physical", "-")):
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
            label(
                pen, (4, 2), f"{name}, demo 0, step {step}. Upper two rows: approximate. Lower two rows: physical.", 13
            )
            for side, version in enumerate(VERSIONS):
                for index, (title, picture) in enumerate(pictures(version, step).items()):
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
    """Renders recorded joint angles and T poses from the fixed kitchen1 review camera."""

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
        # World-space pose of the right view selected from the kitchen1 contact sheet.
        pose["wrist_camera"] = {
            **pose["wrist_camera"],
            "origin_m": [-3.1401567719708177, 0.5544859665789129, 0.5582886381826637],
            "target_m": [-2.3347822427749634, 0.18520034849643707, 0.15828863818266364],
            "up": [0.0, 0.0, 1.0],
            "fov_deg": 65.0,
        }
        packet = {
            "episode_start": True,
            "goal": episode["goal_m"],
            "goal_yaw": episode["goal_yaw_rad"],
            "mitsuba_snapshot": pose,
            "snapshot_id": f"replay-{step}",
            "physics_step": step,
        }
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


def run_config(root: Path, challenge: str):
    """The sensor settings of a run folder, with the challenge that this eval showed."""
    from sensor_sim.config import load_config, replace

    config = load_config(root / "config.yaml")
    return replace(config, sensors={"challenge": challenge}) if challenge else config


class SensorReplay:
    """Measures what a policy read, with the run's own sensor code, settings and seeds.

    Images repeat exactly or nearly so. Two things differ a little: physical events draw new random noise, and the
    IMU reads joint angles interpolated between control steps, because the trace has no physics steps between them.
    """

    def __init__(self, config) -> None:
        from sensor_sim.envs.factory import make_sensor_session
        from sensor_sim.robots.franka.control import panda_model
        from sensor_sim.scenes.placement import load_placement
        from sensor_sim.sim.base import room_pose

        self.model = panda_model()
        self.base = np.asarray(room_pose(dict(load_placement(SCENE)))["base"], dtype=np.float64)
        self.dynamic_goal = bool(config.task.sampler)
        self.session = make_sensor_session(config, SCENE)

    def close(self) -> None:
        self.session.close()

    def packet(self, episode: dict, spline, step: int) -> dict:
        from sensor_sim.envs.timing import CONTROL_TICKS, PHYSICS_DT
        from sensor_sim.robots.franka.control import hand_pose, mitsuba_snapshot

        joints = np.asarray(episode["state"][step][:7], dtype=np.float64)
        pose = mitsuba_snapshot(self.model, joints, self.base, episode["t_m"][step], float(episode["t_yaw_rad"][step]))
        now = step * CONTROL_TICKS
        ticks = range(now - CONTROL_TICKS + 1, now + 1) if step else [0] * 4
        return {
            **(
                {"episode_start": True, "goal": episode["goal_m"], "goal_yaw": episode["goal_yaw_rad"]}
                if self.dynamic_goal
                else {}
            ),
            "snapshot_id": f"replay-{step}",
            "physics_step": now,
            "time_s": now * PHYSICS_DT,
            "hand_pose": np.asarray(pose["hand_pose"]),
            "pose_history": np.stack([hand_pose(self.model, spline(tick), self.base) for tick in ticks]),
            "pose_dt": PHYSICS_DT,
            "mitsuba_snapshot": pose,
        }

    def inputs(self, episode: dict, version: str, condition: str) -> dict[int, dict]:
        """``{step: policy inputs}`` for every step at which the policy planned."""
        from scipy.interpolate import CubicSpline

        from sensor_sim.envs.timing import CONTROL_TICKS
        from sensor_sim.eval.evaluate import sensors_read
        from sensor_sim.sensors.base import HISTORY_SENSORS

        reads = sensors_read(condition, self.session)
        history = tuple(name for name in reads if name in HISTORY_SENSORS)
        joints = np.asarray(episode["state"][:, :7], dtype=np.float64)
        spline = CubicSpline(np.arange(len(joints)) * CONTROL_TICKS, joints)
        plans = {int(step) for step in episode["image_step"]}
        self.session.begin_episode(int(episode["seed"]))
        found = {}
        for step in range(max(plans) + 1):
            wanted = reads if step in plans else history
            if not wanted:
                continue
            packet = self.packet(episode, spline, step)
            policy = self.session.measure_pair(packet, versions=(version,), sensors=wanted)[version]["policy"]
            if step in plans:
                found[step] = dict(policy["images"])
                found[step].update({key: policy[key] for key in ("stereo_right", "imu") if key in policy})
        return found


def rgb_difference(episode: dict, inputs: dict[int, dict]) -> float:
    """Mean difference of the measured and the recorded RGB images, in levels of 255."""
    from sensor_sim.eval.trace import view_images

    again = view_images([inputs[int(step)]["rgb"] for step in episode["image_step"]])
    return float(np.abs(again.astype(float) - episode["image"].astype(float)).mean())


def curves(values: np.ndarray, steps: np.ndarray, length: int, plans: int) -> np.ndarray:
    """x blue, y orange, z green over the episode, up to the newest of ``plans``, one dot each. The mean is removed."""
    image = Image.new("RGB", (TILE_PX, TILE_PX), "white")
    draw = ImageDraw.Draw(image)
    values = values - values.mean(axis=0)
    limit = max(float(np.abs(values).max()), 1e-6)
    values, steps = values[:plans], steps[:plans]
    for channel, color in enumerate(("#257de0", "#f47230", "#00b894")):
        x = 4 + steps / max(length, 1) * (TILE_PX - 8)
        y = TILE_PX / 2 - values[:, channel] / limit * (TILE_PX / 2 - 6)
        points = [(float(a), float(b)) for a, b in zip(x, y, strict=True)]
        if len(points) > 1:
            draw.line(points, fill=color, width=1)
        for a, b in points:
            draw.ellipse((a - 1.5, b - 1.5, a + 1.5, b + 1.5), fill=color)
    return np.asarray(image)


def input_tiles(inputs: dict[int, dict], version: str, length: int, dropped: set[str]) -> dict[int, list]:
    """For each plan, the titled pictures of every sensor except RGB, in a fixed order."""
    steps = sorted(inputs)
    white = {"rgb": 1.0, "stereo": 1.0}
    if "stereo" in inputs[steps[0]]:
        white["stereo"] = max(float(np.percentile([inputs[step]["stereo"] for step in steps], 99)), 1e-9)
    tiles = {}
    for index, step in enumerate(steps):
        images = {key: value for key, value in inputs[step].items() if key not in ("rgb", "imu")}
        views = sensor_views(images, version, white)
        views.pop("Stereo: left minus right", None)  # not an input, only a help to see the disparity
        shown = list(views.items())
        if "imu" in inputs[step]:
            imu = np.stack([inputs[each]["imu"] for each in steps])
            shown.append(("IMU: acceleration", curves(imu[:, :3], np.asarray(steps), length, index + 1)))
            shown.append(("IMU: turn rate", curves(imu[:, 3:], np.asarray(steps), length, index + 1)))
        names = {"polarization": "Pol", "stereo": "Ste", "itof": "iTo", "events": "Eve", "imu": "IMU"}
        gone = {names[name] for name in dropped if name in names}
        tiles[step] = [
            (title.split(", 0 to")[0].split(": near")[0].replace("Polarization", "Pol."), picture, title[:3] in gone)
            for title, picture in shown
        ]
    return tiles


def crossed(draw: ImageDraw.ImageDraw, x: int, y: int, size: int) -> None:
    draw.line((x, y, x + size, y + size), fill="#b00020", width=3)
    draw.line((x + size, y, x, y + size), fill="#b00020", width=3)


def video_frames(
    replay: Replay, episode: dict, tiles: dict[int, list], lines: tuple[str, str], outcome: str, rgb_dropped: bool
):
    length = len(episode["t_yaw_rad"])
    count = len(next(iter(tiles.values())))
    rows = -(-count // TILES_PER_ROW)
    below = 22 + rows * (TILE_PX + TILE_HEAD_PX) + 4
    for step in range(length):
        canvas = Image.new("RGB", (SIDE_PX + PANEL_PX, HEAD_PX + SIDE_PX + below), "white")
        draw = ImageDraw.Draw(canvas)
        label(draw, (6, 3), lines[0], 15)
        label(draw, (6, 23), lines[1], 12)
        touching = "touching the T" if episode["contact_n"][step] > 1e-4 else ""
        status = f"{step / CONTROL_HZ:4.1f} s   coverage {100 * episode['coverage'][step]:3.0f} %   {touching}"
        label(draw, (6, 42), f"{status}   result: {outcome}", 13)
        canvas.paste(Image.fromarray(replay.frame(episode, step)), (0, HEAD_PX))
        label(draw, (6, HEAD_PX + 2), "side view, not seen by the policy", 11)
        shown = max(int(np.searchsorted(episode["image_step"], step, side="right")) - 1, 0)
        seen = Image.fromarray(episode["image"][shown]).resize((PANEL_PX, PANEL_PX), Image.Resampling.NEAREST)
        canvas.paste(seen, (SIDE_PX, HEAD_PX))
        if rgb_dropped:
            crossed(draw, SIDE_PX, HEAD_PX, PANEL_PX)
        label(draw, (SIDE_PX + 4, HEAD_PX + 2), "policy input: wrist RGB", 11, "red")
        canvas.paste(top_view(episode, step), (SIDE_PX, HEAD_PX + PANEL_PX))
        plan = int(episode["image_step"][shown])
        top = HEAD_PX + SIDE_PX
        note = "Other policy inputs" if count else "This policy reads only RGB and the arm's state"
        label(draw, (6, top + 4), f"{note}, at the last plan ({plan / CONTROL_HZ:.1f} s)", 13, "red")
        for index, (title, picture, gone) in enumerate(tiles[plan]):
            x = 6 + (index % TILES_PER_ROW) * (TILE_PX + 7)
            y = top + 22 + (index // TILES_PER_ROW) * (TILE_PX + TILE_HEAD_PX)
            label(draw, (x, y + 2), title + (" (removed)" if gone else ""), 10)
            tile = Image.fromarray(picture).resize((TILE_PX, TILE_PX), Image.Resampling.NEAREST)
            canvas.paste(tile, (x, y + TILE_HEAD_PX))
            draw.rectangle((x, y + TILE_HEAD_PX, x + TILE_PX - 1, y + TILE_HEAD_PX + TILE_PX - 1), outline="#cccccc")
            if gone:
                crossed(draw, x, y + TILE_HEAD_PX, TILE_PX)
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
                    challenge=challenge, group=group, root=root,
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


def describe_cell(cell: dict, record: dict) -> dict:
    """How this policy was built, trained and evaluated, from the files of the run."""
    from sensor_sim.sensors.measurements import condition_spec

    trained = re.sub(r"-(in|on|without)_.*", "", cell["key"])
    folder = (
        cell["root"] / "checkpoints" / SCENE / cell["version"] / cell["condition"] / cell["policy"] / f"seed{trained}"
    )
    metrics = {}
    for path in (folder / "final" / "metrics.json", folder / "metrics.json"):
        if path.is_file():
            metrics = json.loads(path.read_text(encoding="utf-8"))
            break
    recipe = metrics.get("hyperparameters") or {}
    config = run_config(cell["root"], "")
    sensors, imu = condition_spec(cell["condition"])
    return {
        "reads": ["rgb", *sensors, *(["imu"] if imu else [])],
        "dropped": list((record.get("study") or {}).get("dropped") or []),
        "shown": record.get("sensor_version", cell["version"]),
        "spp": int(config.sensors.spp),
        "film_px": int(config.sensors.film_px),
        "parameters": metrics.get("parameters"),
        "steps": metrics.get("steps"),
        "batch_size": recipe.get("batch_size"),
        "lr": recipe.get("lr"),
        "demos": metrics.get("demos"),
        "observations": metrics.get("n_obs_steps", 1),
        "actions": record.get("n_action_steps"),
        "control_hz": record.get("control_hz"),
    }


def headline(cell: dict, details: dict, index: int, input_px: int) -> tuple[str, str]:
    tested = f", tested on {details['shown']}" if details["shown"] != cell["version"] else ""
    seed = cell["key"].split("-")[0]
    study = cell["key"][len(seed) + 1 :].replace("_", " ").replace("-", ", ")
    first = f"{POLICY_TEXT.get(cell['policy'], cell['policy'])}, {cell['condition']}, {cell['version']} sensors{tested}"
    extra = "".join(f", {text}" for text in (study, cell["group"] if cell["group"] != "main" else "") if text)
    second = f"policy images {input_px} x {input_px} px, rendered at {details['film_px']} x {details['film_px']} px"
    return f"{first}, seed {seed}{extra}, episode {index}", f"{second}, {details['spp']} samples per pixel"


def make_videos(run: Path, name: str, out: Path, spp: int, limit: int, match: str) -> list[dict]:
    cells = [cell for cell in evals(run) if match in str(cell["result"])]
    cells.sort(key=lambda cell: cell["challenge"])  # one loaded room at a time
    views, loaded, done = [], None, []
    for cell in cells[: limit or None]:
        record = json.loads(cell["result"].read_text(encoding="utf-8"))
        episodes, details = record["episodes"], describe_cell(cell, record)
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
            checked = path.with_suffix(".json")
            if not (path.is_file() and checked.is_file()):
                if loaded != cell["challenge"]:
                    for view in views:
                        view.close()
                    sensors = SensorReplay(run_config(cell["root"], cell["challenge"]))
                    views, loaded = [Replay(cell["challenge"], spp), sensors], cell["challenge"]
                episode = load_episode(trace, index)
                inputs = views[1].inputs(episode, details["shown"], cell["condition"])
                difference = rgb_difference(episode, inputs)
                tiles = input_tiles(inputs, details["shown"], len(episode["t_yaw_rad"]), set(details["dropped"]))
                lines = headline(cell, details, index, episode["image"].shape[1])
                outcome = str(episodes[index].get("outcome", kind)).replace("_", " ")
                frames = video_frames(views[0], episode, tiles, lines, outcome, "rgb" in details["dropped"])
                encode(path, frames, CONTROL_HZ)
                checked.write_text(
                    json.dumps({"rgb_difference": round(difference, 2), "input_px": int(episode["image"].shape[1])}),
                    encoding="utf-8",
                )
                print(f"event=verify_video path={path} rgb_difference={difference:.2f}", flush=True)
            check = json.loads(checked.read_text(encoding="utf-8"))
            if check["rgb_difference"] > RGB_TOLERANCE:
                problems.append(
                    f"episode {index}: the RGB image measured again differs from the recorded one by "
                    f"{check['rgb_difference']} of 255 levels"
                )
            videos.append({"file": path.name, "kind": kind, "index": index, **check})
        done.append(
            {
                **{key: cell[key] for key in ("group", "policy", "condition", "version", "key")},
                "run": name,
                "successes": len(wins),
                "episodes": len(episodes),
                "videos": videos,
                "problems": problems,
                "details": details,
            }
        )
    for view in views:
        view.close()
    return done


# ---------------------------------------------------------------- page


PAGE_HEAD = """<!doctype html><html lang=en><meta charset=utf-8><title>Check of the push-T runs</title><style>
body{font:15px/1.45 sans-serif;margin:24px;max-width:1500px;color:#1a1a1a}
img,video{max-width:100%;border:1px solid #ccc}
table{border-collapse:collapse;font-size:13px;margin:8px 0 16px}
td,th{border:1px solid #ccc;padding:3px 8px;text-align:left;vertical-align:top}
.row{display:flex;gap:12px;flex-wrap:wrap}.bad{color:#b00020}.note{color:#555;font-size:13px;margin:2px 0 8px}
#find{font-size:15px;padding:6px;width:min(420px,100%)}</style><h1>Check of the push-T runs</h1>"""
PAGE_SCRIPT = """<script>
document.getElementById('find').addEventListener('input', event => {
  const words = event.target.value.toLowerCase().split(/\\s+/);
  for (const cell of document.querySelectorAll('.cell'))
    cell.hidden = !words.every(word => cell.dataset.text.includes(word));
  for (const group of document.querySelectorAll('.group'))
    group.hidden = !group.querySelector('.cell:not([hidden])');
});
</script>"""


def table(head: list[str], rows: list[list]) -> str:
    def line(tag: str, values: list) -> str:
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(value))}</{tag}>" for value in values) + "</tr>"

    return "<table>" + line("th", head) + "".join(line("td", row) for row in rows) + "</table>"


def number(value) -> str:
    return "not recorded" if value is None else f"{value:,}".replace(",", " ")


def image_settings(root: Path, side_spp: int) -> str:
    """Resolution and samples per pixel of every picture on the page, from the run's config."""
    from sensor_sim.sensors.base import POLICY_IMAGE

    sensors = run_config(root, "").sensors
    film, spp, small = f"{sensors.film_px} x {sensors.film_px} px", sensors.spp, f"{POLICY_IMAGE} x {POLICY_IMAGE} px"
    rows = [
        ["RGB", film, spp, small],
        ["Polarization, physical", film, spp, f"{small}, 3 channels"],
        ["Polarization, approximate", "computed from the RGB render's surface normals", spp, f"{small}, 3 channels"],
        ["Stereo, two eyes", f"{film} for each eye", spp, f"{small} for each eye"],
        [
            "iToF",
            "computed from the RGB render's distance (physical: also its reflectance)",
            spp,
            f"{small}, 3 channels",
        ],
        ["Events", f"{film}, at every control step", spp, f"{small}, 2 channels"],
        ["IMU", "computed from the hand's motion, no image", "none", "6 numbers"],
        ["Side view in the videos", f"{SIDE_PX} x {SIDE_PX} px", side_spp, "not an input, for viewing only"],
    ]
    return table(["picture", "rendered at", "samples per pixel", "policy input"], rows)


def policy_rows(cells: list[dict]) -> list[list]:
    rows = []
    for cell in cells:
        d = cell["details"]
        if any(row[0] == POLICY_TEXT.get(cell["policy"], cell["policy"]) for row in rows):
            continue
        same = [c["details"] for c in cells if c["policy"] == cell["policy"]]
        sizes = sorted({item["parameters"] for item in same if item["parameters"]})
        size = f"{sizes[0] / 1e6:.1f} to {sizes[-1] / 1e6:.1f} million" if sizes else "not recorded"
        rows.append(
            [
                POLICY_TEXT.get(cell["policy"], cell["policy"]),
                size,
                number(d["steps"]),
                number(d["batch_size"]),
                "not recorded" if d["lr"] is None else d["lr"],
                f"every {d['actions']} steps of {1000 / d['control_hz']:.0f} ms",
                d["observations"],
            ]
        )
    return rows


def cell_note(cell: dict) -> str:
    d = cell["details"]
    reads = ", ".join(SENSOR_TEXT[name] for name in d["reads"])
    parts = [
        f"Policy: {POLICY_TEXT.get(cell['policy'], cell['policy'])}",
        f"reads {reads} and the arm's state",
        f"trained on {number(d['demos'])} demos with {cell['version']} sensors",
        f"tested with {d['shown']} sensors",
        f"rendered at {d['film_px']} x {d['film_px']} px, {d['spp']} samples per pixel",
    ]
    if d["dropped"]:
        parts.append("removed in this test: " + ", ".join(SENSOR_TEXT[name] for name in d["dropped"]))
    return "; ".join(parts) + "."


def write_index(out: Path, sensors: dict, cells: list[dict], runs: dict[str, Path], side_spp: int) -> None:
    parts = [PAGE_HEAD]
    problems = [(cell, text) for cell in cells for text in cell["problems"]]
    parts.append(
        f"<p>{len(sensors)} demo sets, {len(cells)} evals, {len(problems)} contradictions in the recorded data.</p>"
    )
    parts += [
        f"<p class=bad>{html.escape(' '.join((c['run'], c['policy'], c['condition'], c['version'], c['key'])))}: "
        f"{html.escape(text)}</p>"
        for c, text in problems[:50]
    ]
    parts += [
        f"<p class=bad>{html.escape(name)}: {html.escape(text)}</p>"
        for name, ranges in sensors.items()
        for text in sensor_warnings(ranges)
    ]
    tables: dict[str, list[str]] = {}
    for name, run in runs.items():
        tables.setdefault(image_settings(run, side_spp), []).append(name)
    parts.append("<h2>Resolution and samples per pixel</h2>")
    for text, names in tables.items():
        parts.append(
            f"<p class=note>Runs: {html.escape(', '.join(names))}. Approximate and physical use the same values.</p>"
        )
        parts.append(text)
    if cells:
        parts.append("<h2>Policies</h2>")
        head = ["policy", "parameters", "training steps", "batch size", "learning rate", "plans", "frames it reads"]
        parts.append(table(head, policy_rows(cells)))
    for name, ranges in sensors.items():
        title = html.escape(name)
        parts.append(f"<h2>Sensors: {title}</h2><img src='{name}.png' alt='sensor images of {title}'><br>")
        parts.append(f"<img src='{name}-imu.png' alt='IMU curves of {title}'><br>")
        parts.append(f"<video src='{name}.mp4' controls preload=none width=700></video>")
        head = [
            "input",
            "min per channel",
            "max per channel",
            "invalid values",
            "blank steps",
            "repeated steps",
            "steps",
        ]
        keys = ("min", "max", "invalid", "blank", "repeated", "steps")
        rows = [[key, *(values[k] for k in keys)] for key, values in ranges.items()]
        parts.append(f"<details><summary>Value ranges</summary>{table(head, rows)}</details>")
    if cells:
        parts.append(
            "<h2>Policy videos</h2><p>The large picture is a side view that the policy never sees. It shows the "
            "dim room with normal light. Panels with a red "
            "label are policy inputs, held from one plan to the next. The RGB input was recorded during the eval. The "
            "other inputs are measured again from the recorded motion with the same settings and seeds. Two of them "
            "differ a little from the originals: physical events have new random noise, and the IMU uses motion "
            "interpolated between control steps.</p>"
            "<input id=find type=search placeholder='Filter, for example: act physical stereo' aria-label='Filter videos'>"
        )
    for group in dict.fromkeys((cell["run"], cell["group"], cell["policy"]) for cell in cells):
        run, where, policy = group
        where = "normal room" if where == "main" else where
        parts.append(
            f"<section class=group><h2>{html.escape(f'{POLICY_TEXT.get(policy, policy)}, {run}, {where}')}</h2>"
        )
        for cell in (c for c in cells if (c["run"], c["group"], c["policy"]) == group):
            title = (
                f"{cell['condition']} {cell['version']}, seed {cell['key']}: {cell['successes']} of {cell['episodes']}"
            )
            text = html.escape(f"{policy} {run} {where} {title}".lower(), quote=True)
            parts.append(f'<div class=cell data-text="{text}"><h3>{html.escape(title)}</h3>')
            parts.append(f"<p class=note>{html.escape(cell_note(cell))}</p><div class=row>")
            for video in cell["videos"]:
                parts.append(
                    f"<div>{video['kind']}, episode {video['index']}<br>"
                    f"<video src='{video['file']}' controls preload=none width=600></video>"
                    f"<p class=note>RGB measured again differs from the recorded RGB by {video['rgb_difference']} "
                    "of 255 levels on average.</p></div>"
                )
            parts.append("</div></div>")
        parts.append("</section>")
    parts.append((PAGE_SCRIPT if cells else "") + "</html>")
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
    sensors, cells, runs = {}, [], {}
    seen: set[int] = set()
    for entry in args.run:
        name, _, folder = entry.rpartition("=")
        run = Path(folder)
        name = name or run.name
        runs[name] = run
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
    write_index(args.out, sensors, cells, runs, args.spp)
    bad = sum(len(cell["problems"]) for cell in cells)
    print(
        f"event=verify_done out={args.out / 'index.html'} sets={len(sensors)} evals={len(cells)} contradictions={bad}"
    )


if __name__ == "__main__":
    main()
