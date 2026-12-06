"""Draw the composed-scene manifest sheets. These are records, not renders."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/qualification/pipeline_section_snapshots/composed_scene"
ROOMS = ["Bathroom_full_63", "Bedroom_full_43", "Kitchen_full_33"]


def _sheet(title: str, body: str, destination: Path) -> None:
    image = Image.new("RGB", (1400, 900), (16, 16, 16))
    draw = ImageDraw.Draw(image)
    draw.text((24, 20), title, fill=(240, 220, 120))
    y = 56
    for line in body.splitlines():
        draw.text((24, y), line[:160], fill=(230, 230, 230))
        y += 18
        if y > 860:
            break
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def main() -> None:
    source = ROOT / "dataset/qualification/asset_realism/source_runs"
    for room in ROOMS:
        path = source / room / "generation_manifest.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        body = "\n".join(
            [
                "This file is the Infinigen run record inside the source directory.",
                "It is not the file Mitsuba or Isaac loads.",
                f"path: {path}",
                "",
                json.dumps(document, indent=2),
            ]
        )
        _sheet(f"{room} generation_manifest.json", body, OUT / f"{room}.png")
    pick = json.loads((ROOT / "dataset/task_scene/scenes/pick_can/scene_manifest.json").read_text(encoding="utf-8"))
    can = next(item for item in pick["instances"] if item["instance_id"] == "can_0")
    translation = [row[3] for row in can["world_from_asset"][:3]]
    living = ROOT / "dataset/qualification/asset_realism/exported/LivingRoom/21/mitsuba/scene_manifest.json"
    header = json.loads(living.read_text(encoding="utf-8"))
    kept = {
        "schema": header["schema"],
        "mesh_format": header["mesh_format"],
        "units": header["units"],
        "handedness": header["handedness"],
        "world_up": header["world_up"],
        "variant": header["variant"],
        "instances": len(header["instances"]),
        "lights": len(header["lights"]),
        "bytes": living.stat().st_size,
    }
    consumer = "\n".join(
        [
            "These are the two manifests the consumers load.",
            "Neither file is inside Bathroom_full_63, Bedroom_full_43, or Kitchen_full_33.",
            "",
            "Task manifest",
            "schema: scene_manifest_v1",
            "path: dataset/task_scene/scenes/pick_can/scene_manifest.json",
            "format: JSON. Not glTF, USD, or Mitsuba XML.",
            "Mitsuba: build_mitsuba_scene turns it into an in-memory dict.",
            "Isaac: does not open this JSON. It loads asset.usd.",
            f"scene_id: {pick['scene_id']}",
            f"can_0 translation m: {translation}",
            "",
            "Room manifest",
            "schema: infinigen_mitsuba_scene_v1",
            "path: dataset/qualification/asset_realism/exported/LivingRoom/21/mitsuba/scene_manifest.json",
            "format: JSON plus OBJ meshes in meshes/ and individual_obj/.",
            "Mitsuba: build_scene loads the dict. It does not open the blend.",
            "Isaac: no loader for this schema.",
            json.dumps(kept, indent=2),
        ]
    )
    _sheet("Consumer manifests", consumer, OUT / "consumer_manifests.png")
    print(f"event=manifest_sheets dir={OUT}", flush=True)


if __name__ == "__main__":
    main()
