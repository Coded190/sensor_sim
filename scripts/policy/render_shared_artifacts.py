"""Mitsuba wrist and room stills with the meshes, the ceiling panel, and the T.

128 samples, seed 1, depth 5, ``cuda_ad_rgb``. When the Isaac captures are
already in this directory, this also writes ``sheet.png``.

    unset PYTHONPATH
    PYTHONPATH=/home/cmoore/src/mitsuba3/build/python:/home/cmoore/sensor_sim/src \
        /home/cmoore/sensor_sim/.venv/bin/python scripts/policy/render_shared_artifacts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/home/cmoore/sensor_sim")
BUNDLE = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/bundle"
GEOMETRY = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/mitsuba/geometry"
OUT = ROOT / "reports/policy/shared_artifacts"
VIEW = ROOT / "reports/scene_interop_audit/work/Kitchen_full_33/roundtrip/infinigen_view.json"
SPP = 128
SEED = 1


def main() -> None:
    import mitsuba as mi

    from sensor_sim.policy.mitsuba_step import apply_snapshot, load_kitchen_scene
    from sensor_sim.policy.polarization_image import _srgb
    from sensor_sim.policy.pose_snapshot import INITIAL_JOINTS, build_snapshot
    from sensor_sim.policy.scene_artifacts import panel_record
    from sensor_sim.scene_gen.robot_kinematics import load_urdf
    from sensor_sim.scene_gen.start_state import URDF_PATH

    OUT.mkdir(parents=True, exist_ok=True)
    model = load_urdf(URDF_PATH)
    scene = load_kitchen_scene(BUNDLE, GEOMETRY, list(model.links))
    scene["integrator"] = {"type": "path", "max_depth": 5}
    snapshot = build_snapshot(model, 1, physics_step=1, joints=INITIAL_JOINTS)
    apply_snapshot(scene, snapshot)
    mi.set_variant("cuda_ad_rgb")
    _save("mitsuba_wrist.png", _render(scene))
    room_scene = dict(scene)
    room_scene["sensor"] = _room_sensor()
    _save("mitsuba_room.png", _render(room_scene))
    record = panel_record()
    record.update({"spp": SPP, "seed": SEED, "variant": "cuda_ad_rgb", "arm": "urdf visuals", "t_bsdf": "conductor Al"})
    (OUT / "mitsuba.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    write_sheet()
    print(f"event=shared_artifacts_mitsuba dir={OUT}", flush=True)


def _render(scene: dict) -> np.ndarray:
    import mitsuba as mi

    loaded = mi.load_dict(scene)
    return np.array(mi.render(loaded, spp=SPP, seed=SEED))


def _save(name: str, image: np.ndarray) -> None:
    from sensor_sim.policy.polarization_image import _srgb

    value = np.nan_to_num(image[:, :, :3].astype(np.float64), nan=0.0)
    p99 = float(np.percentile(value.mean(axis=2), 99))
    scale = 1.0 / p99 if p99 > 0.0 else 1.0
    shown = np.round(np.clip(_srgb(np.clip(value * scale, 0.0, None)), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(shown, mode="RGB").save(OUT / name)
    print(f"event=shared_still file={name} p99={p99:.6g} scale={scale:.6g}", flush=True)


def _room_sensor() -> dict:
    import mitsuba as mi

    camera = json.loads(VIEW.read_text(encoding="utf-8"))["camera"]
    origin = np.asarray(camera["origin_m"], dtype=np.float64)
    forward = np.asarray(camera["forward"], dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    fov = float(np.degrees(2.0 * np.arctan((float(camera["sensor_width_mm"]) / 2.0) / float(camera["lens_mm"]))))
    width, height = 640, 360
    return {
        "type": "perspective",
        "fov": fov,
        "fov_axis": "x",
        "to_world": mi.ScalarTransform4f.look_at(origin=origin.tolist(), target=(origin + forward).tolist(), up=list(camera["up"])),
        "sampler": {"type": "independent"},
        "film": {"type": "hdrfilm", "width": width, "height": height, "pixel_format": "rgb", "rfilter": {"type": "box"}},
    }


def write_sheet() -> None:
    names = ("isaac_wrist.png", "mitsuba_wrist.png", "isaac_room.png", "mitsuba_room.png")
    if not all((OUT / name).is_file() for name in names):
        print("event=shared_sheet status=waiting", flush=True)
        return
    tiles = [Image.open(OUT / name).convert("RGB") for name in names]
    width, height, label = 480, 270, 22
    sheet = Image.new("RGB", (width * 2, (height + label) * 2), (0, 0, 0))
    draw = ImageDraw.Draw(sheet)
    titles = ("Isaac wrist", "Mitsuba wrist", "Isaac room", "Mitsuba room")
    for index, (title, image) in enumerate(zip(titles, tiles, strict=True)):
        column, row = index % 2, index // 2
        sheet.paste(image.resize((width, height), Image.Resampling.BILINEAR), (column * width, row * (height + label) + label))
        draw.text((column * width + 6, row * (height + label) + 4), title, fill=(255, 255, 255))
    sheet.save(OUT / "sheet.png")
    print(f"event=shared_sheet path={OUT / 'sheet.png'}", flush=True)


if __name__ == "__main__":
    main()
