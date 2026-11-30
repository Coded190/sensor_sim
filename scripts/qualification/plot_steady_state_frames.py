"""Draw the 1-sample steady-state frame sheet.

The numbers below are the measured Cycles clocks. Edit ROWS to change the
text, then rerun this file. The images are the saved frame-8 previews.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path("/home/cmoore/sensor_sim/dataset/qualification/polarization_fps")
OUTPUT = ROOT / "figures" / "steady_state_1sample_frames.png"

# folder, title, seven frame times as two text lines, middle value, rate, note
ROWS = [
    (
        "res256_spp_1_no_denoise",
        "256², 1 sample, no denoise",
        "0.00  0.01  0.01  0.01\n0.01  0.01  0.01",
        "0.01 s",
        "100 /s",
        "100 /s is one 0.01 s clock tick.",
    ),
    (
        "res256_spp_1",
        "256², 1 sample, denoise",
        "0.10  0.10  0.10  0.10\n0.10  0.10  0.10",
        "0.10 s",
        "10 /s",
        "All seven later frames printed 0.10 s.",
    ),
    (
        "spp_1_no_denoise",
        "512², 1 sample, no denoise",
        "0.03  0.03  0.04  0.04\n0.04  0.04  0.04",
        "0.04 s",
        "25 /s",
        "Two frames at 0.03 s, five at 0.04 s.",
    ),
    (
        "spp_1",
        "512², 1 sample, denoise",
        "0.31  0.31  0.31  0.32\n0.32  0.32  0.32",
        "0.32 s",
        "3.125 /s",
        "Three frames at 0.31 s, four at 0.32 s.",
    ),
]


def main() -> None:
    figure = plt.figure(figsize=(13.6, 11.4), dpi=150, facecolor="white")
    grid = figure.add_gridspec(
        4, 3, width_ratios=[1.05, 1.0, 1.0], wspace=0.06, hspace=0.20, left=0.025, right=0.985, top=0.90, bottom=0.07
    )
    figure.suptitle("Frame 8 of the copper-dragon Cornell scene, 1 sample", fontsize=16, x=0.025, ha="left")
    figure.text(
        0.025,
        0.938,
        "Steady-state rate = 1 / median of the seven Cycles Finished times for frames 2–8. The clock resets each frame and prints to 0.01 s.",
        fontsize=9,
        color="#222222",
    )
    for index, (folder, title, series, median, rate, note) in enumerate(ROWS):
        text = figure.add_subplot(grid[index, 0])
        text.set_xlim(0, 1)
        text.set_ylim(0, 1)
        text.axis("off")
        text.text(0.0, 0.90, title, ha="left", va="top", fontsize=12, color="#111111")
        text.text(0.0, 0.72, "Frames 2–8 (s)", ha="left", va="top", fontsize=8, color="#444444")
        text.text(0.0, 0.64, series, ha="left", va="top", fontsize=9, color="#111111", family="DejaVu Sans Mono")
        text.text(0.0, 0.32, f"Middle value  {median}", ha="left", va="top", fontsize=11, color="#111111")
        text.text(0.0, 0.18, f"Frames per second  {rate}", ha="left", va="top", fontsize=11, color="#111111")
        text.text(0.0, 0.04, note, ha="left", va="bottom", fontsize=8, color="#444444")
        for column, name, header in ((1, "combined.png", "Color"), (2, "dolp.png", "DoLP, clipped to [0, 1]")):
            axis = figure.add_subplot(grid[index, column])
            axis.imshow(Image.open(ROOT / "previews" / folder / name), interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("#bbbbbb")
                spine.set_linewidth(0.6)
            if index == 0:
                axis.set_title(header, fontsize=12, pad=8)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=150)
    figure.savefig(OUTPUT.with_suffix(".pdf"))
    plt.close(figure)
    print(f"fps.figure path={OUTPUT}")


if __name__ == "__main__":
    main()
