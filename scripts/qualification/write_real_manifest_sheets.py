"""Draw sheets from the real consumer manifests, not generation_manifest.json."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("/home/cmoore/sensor_sim")
OUT = ROOT / "dataset/qualification/pipeline_section_snapshots/composed_scene"
LIVING = ROOT / "dataset/qualification/asset_realism/exported/LivingRoom/21/mitsuba/scene_manifest.json"
PICK = ROOT / "dataset/task_scene/scenes/pick_can/scene_manifest.json"


def _sheet(title: str, body: str, destination: Path) -> None:
    image = Image.new("RGB", (1500, 980), (16, 16, 16))
    draw = ImageDraw.Draw(image)
    draw.text((24, 16), title, fill=(240, 220, 120))
    y = 52
    for line in body.splitlines():
        draw.text((24, y), line[:170], fill=(230, 230, 230))
        y += 18
        if y > 940:
            break
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def main() -> None:
    for old in OUT.glob("*.png"):
        old.unlink()
    document = json.loads(LIVING.read_text(encoding="utf-8"))
    sofa = next(item for item in document["instances"] if item["id"].startswith("SofaFactory"))
    base = next(texture for region in sofa["regions"] for texture in region["spec"]["textures"] if texture["role"] == "base_color")
    matrix = "\n".join("  " + json.dumps(row) for row in sofa["matrix"])
    living = "\n".join(
        [
            "This is the composed room file Mitsuba loads through build_scene.",
            "It is not a generation_manifest.json run record.",
            f"path: {LIVING}",
            f"bytes: {LIVING.stat().st_size}",
            f"schema: {document['schema']}",
            f"mesh_format: {document['mesh_format']}",
            f"units: {document['units']}",
            f"handedness: {document['handedness']}",
            f"world_up: {document['world_up']}",
            f"camera: {document['camera']['id']}",
            f"instances: {len(document['instances'])}",
            f"lights: {len(document['lights'])}",
            "",
            f"instance: {sofa['id']}",
            f"category: {sofa['category']}",
            "matrix:",
            matrix,
            f"base_color: {base['path']}",
        ]
    )
    _sheet("LivingRoom 21 scene_manifest.json", living, OUT / "livingroom_21_scene_manifest.png")
    pick = json.loads(PICK.read_text(encoding="utf-8"))
    can = next(item for item in pick["instances"] if item["instance_id"] == "can_0")
    translation = [row[3] for row in can["world_from_asset"][:3]]
    task = "\n".join(
        [
            "This is the other real consumer file. Isaac does not open it.",
            "Mitsuba turns it into an in-memory dict in build_mitsuba_scene.",
            f"path: {PICK}",
            "schema: scene_manifest_v1",
            f"scene_id: {pick['scene_id']}",
            f"task_id: {pick['task_id']}",
            "format: JSON. Not glTF, USD, or Mitsuba XML.",
            f"can_0 translation m: {translation}",
            f"can package: {can['package_sha256']}",
        ]
    )
    _sheet("pick_can scene_manifest.json", task, OUT / "pick_can_scene_manifest.png")
    print(f"event=manifest_sheets dir={OUT}", flush=True)


if __name__ == "__main__":
    main()
