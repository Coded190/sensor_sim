"""Four-panel comparison of the kitchen lighting roundtrip.

mean_rgb is the arithmetic mean of the 8-bit RGB channels over every pixel,
per channel. floor_warmth_rb is the mean of (R - B) on the lower half of the
frame (rows from height/2 to the bottom). Both are display values, not linear
radiance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def frame_record(path: Path) -> dict:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    lower = image[image.shape[0] // 2 :]
    return {
        "path": str(path),
        "shape_hwc": [int(image.shape[0]), int(image.shape[1]), int(image.shape[2])],
        "mean_rgb": [float(value) for value in image.mean(axis=(0, 1))],
        "floor_warmth_rb": float((lower[:, :, 0] - lower[:, :, 2]).mean()),
    }


def _label(record: dict, title: str) -> str:
    mean = ", ".join(f"{value:.2f}" for value in record["mean_rgb"])
    return f"{title}  mean_rgb [{mean}]"


def comparison_figure(records: list[tuple[str, Path]], destination: Path) -> None:
    panels = [(title, Image.open(path).convert("RGB"), frame_record(path)) for title, path in records]
    width = max(image.width for _, image, _ in panels)
    height = max(image.height for _, image, _ in panels)
    label_height = 36
    canvas = Image.new("RGB", (width * 2, (height + label_height) * 2), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, (title, image, record) in enumerate(panels):
        column = index % 2
        row = index // 2
        x = column * width
        y = row * (height + label_height)
        fitted = image.resize((width, height)) if image.size != (width, height) else image
        canvas.paste(fitted, (x, y + label_height))
        draw.text((x + 8, y + 10), _label(record, title), fill=(255, 255, 255), font=font)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def main() -> None:
    infinigen, reimport, sky, isaac, destination = [Path(item) for item in sys.argv[1:]]
    names = (
        ("infinigen_cycles", infinigen),
        ("reimport_cycles", reimport),
        ("reimport_sky_cycles", sky),
        ("isaac", isaac),
    )
    records = {name: frame_record(path) for name, path in names}
    figure = destination if destination.suffix.lower() == ".png" else destination / "compare_four.png"
    comparison_figure(list(names), figure)
    payload = {
        "definition": {
            "mean_rgb": "arithmetic mean of the 8-bit RGB channels over every pixel, per channel",
            "floor_warmth_rb": "mean of (R - B) on the lower half of the frame, rows from height/2 to the bottom",
        },
        "frames": records,
        "figure": str(figure),
    }
    report = figure.with_suffix(".json")
    report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"event=compare_four figure={figure.name}", flush=True)
    for name, record in records.items():
        mean = ", ".join(f"{value:.2f}" for value in record["mean_rgb"])
        print(f"event=compare_four_frame name={name} mean_rgb=[{mean}] floor_warmth_rb={record['floor_warmth_rb']:.2f}", flush=True)


if __name__ == "__main__":
    main()
