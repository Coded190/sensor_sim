"""Seven labeled panels in one frame, and the 2 fps playback video.

The top row is room RGB, wrist RGB, DoLP, and AoLP. The bottom row is S1, S2,
and S3. Playback is 2 frames per second so the eight-step move is visible.
That rate is not the capture rate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from sensor_sim.policy.polarization_image import display_color, display_gray

PANEL = 256
LABELS = (
    ("room", "room RGB  Isaac"),
    ("wrist", "wrist RGB  Mitsuba S0"),
    ("wrist_dolp", "DoLP"),
    ("wrist_aolp", "AoLP  radians, gated=black"),
    ("wrist_s1", "S1  zero=mid-gray"),
    ("wrist_s2", "S2  zero=mid-gray"),
    ("wrist_s3", "S3  STOKES_FRAME sign, zero=mid-gray"),
)


class PolarizationVideoError(RuntimeError):
    """The composite or the mp4 could not be written."""


def composite_frame(room_rgb: np.ndarray, panels: dict, *, s_scale: float) -> np.ndarray:
    """Return one ``uint8`` grid. Room RGB is resized to the wrist film."""
    tiles = {
        "room": _color_tile(room_rgb),
        "wrist": _color_tile(panels["wrist"]),
        "wrist_dolp": _gray_tile("wrist_dolp", panels["wrist_dolp"], s_scale=s_scale),
        "wrist_aolp": _gray_tile("wrist_aolp", panels["wrist_aolp"], s_scale=s_scale, aolp_keep=panels.get("wrist_aolp_keep")),
        "wrist_s1": _gray_tile("wrist_s1", panels["wrist_s1"], s_scale=s_scale),
        "wrist_s2": _gray_tile("wrist_s2", panels["wrist_s2"], s_scale=s_scale),
        "wrist_s3": _gray_tile("wrist_s3", panels["wrist_s3"], s_scale=s_scale),
    }
    width = PANEL * 4
    height = PANEL * 2
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    positions = {
        "room": (0, 0),
        "wrist": (PANEL, 0),
        "wrist_dolp": (PANEL * 2, 0),
        "wrist_aolp": (PANEL * 3, 0),
        "wrist_s1": (0, PANEL),
        "wrist_s2": (PANEL, PANEL),
        "wrist_s3": (PANEL * 2, PANEL),
    }
    for key, label in LABELS:
        image = tiles[key]
        origin = positions[key]
        canvas.paste(image, origin)
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((origin[0], origin[1], origin[0] + PANEL, origin[1] + 18), fill=(0, 0, 0))
        text = label
        if key in {"wrist_s1", "wrist_s2", "wrist_s3"}:
            text = f"{label}  scale={s_scale:.4g}"
        draw.text((origin[0] + 4, origin[1] + 2), text, fill=(255, 255, 255))
    return np.asarray(canvas, dtype=np.uint8)


def policy_sheet(
    room_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    panels: dict,
    *,
    s_scale: float,
    mitsuba_room: np.ndarray | None = None,
    mitsuba_wrist: np.ndarray | None = None,
    t_crop: np.ndarray | None = None,
) -> np.ndarray:
    """RGB row, then the Mitsuba polarization row.

    The first two tiles are the Isaac frames. Mitsuba room, Mitsuba wrist, and
    a crop of the T fill the rest of that row when those arrays are passed.
    """
    width = PANEL * 5
    height = PANEL * 2
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    tiles = [
        ("Isaac room RGB", _color_tile(room_rgb)),
        ("Isaac wrist RGB", _color_tile(wrist_rgb)),
    ]
    if mitsuba_room is not None:
        tiles.append(("Mitsuba room RGB", _color_tile(mitsuba_room)))
    if mitsuba_wrist is not None:
        tiles.append(("Mitsuba wrist RGB", _color_tile(mitsuba_wrist)))
    if t_crop is not None:
        tiles.append(("T crop", _color_tile(t_crop)))
    for index, (label, image) in enumerate(tiles):
        origin = (index * PANEL, 18)
        canvas.paste(image.resize((PANEL, PANEL - 18)), origin)
        draw.text((origin[0] + 4, 2), label, fill=(255, 255, 255))
    paint_falsecolor_row(canvas, panels, s_scale=s_scale)
    return np.asarray(canvas, dtype=np.uint8)


def paint_falsecolor_row(canvas: Image.Image, panels: dict, *, s_scale: float) -> None:
    """Replace the Mitsuba row with the color-coded polarization panels."""
    tiles = (
        ("DoLP  0 black, 1 red", _falsecolor_tile("wrist_dolp", panels["wrist_dolp"], s_scale=s_scale)),
        ("AoLP  red -90, green 0, blue +90", _falsecolor_tile("wrist_aolp", panels["wrist_aolp"], s_scale=s_scale, aolp_keep=panels.get("wrist_aolp_keep"))),
        ("S1  blue neg, red pos", _falsecolor_tile("wrist_s1", panels["wrist_s1"], s_scale=s_scale)),
        ("S2  purple neg, green pos", _falsecolor_tile("wrist_s2", panels["wrist_s2"], s_scale=s_scale)),
        ("S3  teal neg, orange pos", _falsecolor_tile("wrist_s3", panels["wrist_s3"], s_scale=s_scale)),
    )
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, PANEL, canvas.size[0], PANEL * 2), fill=(0, 0, 0))
    for index, (label, image) in enumerate(tiles):
        origin = (index * PANEL, PANEL + 18)
        canvas.paste(image.resize((PANEL, PANEL - 18)), origin)
        text = f"{label}  scale={s_scale:.4g}" if label.startswith("S") else label
        draw.text((origin[0] + 4, PANEL + 2), text, fill=(255, 255, 255))


def write_mp4(frames: list[np.ndarray], path: Path, *, fps: int = 2) -> None:
    """Encode the composites once with ffmpeg. ``fps`` is the playback rate."""
    import subprocess

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise PolarizationVideoError("reason=video_encode_failed detail=no_frames")
    frame = np.asarray(frames[0])
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise PolarizationVideoError(f"reason=video_encode_failed detail=frame_dtype shape={frame.shape} dtype={frame.dtype}")
    height, width, _channels = frame.shape
    payload = b"".join(np.ascontiguousarray(image, dtype=np.uint8).tobytes() for image in frames)
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(int(fps)),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    completed = subprocess.run(command, input=payload, capture_output=True, check=False)
    if completed.returncode != 0 or not path.is_file() or path.stat().st_size <= 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise PolarizationVideoError(f"reason=video_encode_failed detail={detail}")


def _color_tile(image: np.ndarray) -> Image.Image:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    array = array[:, :, :3]
    if array.dtype != np.uint8:
        array = np.clip(np.asarray(array, dtype=np.float64), 0.0, 1.0)
        array = (array * 255.0).astype(np.uint8)
    return Image.fromarray(array, mode="RGB").resize((PANEL, PANEL), Image.Resampling.BOX)


def _falsecolor_tile(panel: str, values: np.ndarray, *, s_scale: float, aolp_keep: np.ndarray | None = None) -> Image.Image:
    color = display_color(panel, values, s_scale=s_scale, aolp_keep=aolp_keep)
    rgb = (np.clip(color, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize((PANEL, PANEL), Image.Resampling.BOX)


def _gray_tile(panel: str, values: np.ndarray, *, s_scale: float, aolp_keep: np.ndarray | None = None) -> Image.Image:
    gray = display_gray(panel, values, s_scale=s_scale, aolp_keep=aolp_keep)
    rgb = np.repeat((np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8)[:, :, None], 3, axis=2)
    return Image.fromarray(rgb, mode="RGB").resize((PANEL, PANEL), Image.Resampling.BOX)
