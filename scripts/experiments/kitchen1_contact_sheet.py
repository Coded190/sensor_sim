"""Render three fixed kitchen1 review cameras at two poses from a saved trace."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from verify_run import SIDE_PX, Replay, load_episode

from sensor_sim.robots.franka.control import mitsuba_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spp", type=int, default=64)
    args = parser.parse_args()
    records = json.loads(args.results.read_text())["episodes"]
    index = next(i for i, row in enumerate(records) if row["success"])
    with np.load(args.trace) as trace:
        episode = load_episode(trace, index)
    contact = np.flatnonzero(episode["contact_n"] > 0.05)
    goal_index = int(np.argmax(episode["coverage"]))
    steps = (0, (int(contact[0]) + goal_index) // 2)
    target = (episode["t_m"][0] + episode["goal_m"]) / 2 + [0, 0, 0.15]
    along = episode["goal_m"][:2] - episode["t_m"][0, :2]
    along /= np.linalg.norm(along)
    across = np.array([along[1], -along[0]])
    labels = ("center", "left", "right")
    args.output.mkdir(parents=True, exist_ok=True)
    cameras, renders = [], []
    with closing(Replay("", args.spp)) as replay:
        for label, offset in zip(labels, (0, -0.25, 0.25), strict=True):
            origin = target + [*(-0.85 * across + offset * along), 0.40]
            camera = {"origin_m": origin.tolist(), "target_m": target.tolist(), "up": [0.0, 0.0, 1.0], "fov_deg": 65.0}
            cameras.append({"name": label, **camera})
            for step in steps:
                pose = mitsuba_snapshot(
                    replay.model,
                    episode["state"][step][:7],
                    replay.base,
                    episode["t_m"][step],
                    float(episode["t_yaw_rad"][step]),
                )
                pose["wrist_camera"].update(camera)
                packet = {"mitsuba_snapshot": pose, "snapshot_id": f"camera-{label}-{step}", "physics_step": step}
                renders.append(replay.camera(packet, "rgb", spp=args.spp)["rgb"])
    white = max(float(np.percentile(np.stack(renders), 97)), 1e-6)
    row_height = SIDE_PX + 24
    sheet = Image.new("RGB", (3 * SIDE_PX, 2 * row_height), "#151515")
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(labels):
        for row, step in enumerate(steps):
            rgb = renders[column * 2 + row]
            image = Image.fromarray((255 * np.clip(rgb / white, 0, 1) ** (1 / 2.2)).astype(np.uint8))
            image.save(args.output / f"{label}-{step}.png")
            x, y = column * SIDE_PX, row * row_height
            sheet.paste(image, (x, y + 24))
            draw.text((x + 8, y + 5), f"{label} / step {step}", fill="white")
    sheet.save(args.output / "contact-sheet.png")
    metadata = {
        "trace": str(args.trace),
        "episode_index": index,
        "episode_seed": int(episode["seed"]),
        "steps": steps,
        "cameras": cameras,
        "fov_axis": "x",
        "spp": args.spp,
        "film_px": SIDE_PX,
        "white_radiance": white,
        "gamma": 2.2,
    }
    (args.output / "cameras.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
