"""Record Principled constants from a copy of a blend. The copy is not saved.

Invoke with the indoors Python:

    /home/cmoore/infinigen_envs/indoors/bin/python scripts/qualification/record_principled_constants.py \
        /path/to/scene.blend /path/to/principled_constants.json
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import bpy


SOCKETS = (
    "metallic",
    "coat_weight",
    "coat_roughness",
    "sheen_weight",
    "transmission_weight",
    "ior",
    "emission_strength",
)
PRINCIPLED_NAMES = {
    "metallic": "Metallic",
    "coat_weight": "Coat Weight",
    "coat_roughness": "Coat Roughness",
    "sheen_weight": "Sheen Weight",
    "transmission_weight": "Transmission Weight",
    "ior": "IOR",
    "emission_strength": "Emission Strength",
}


def _scalar(value):
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return [float(item) for item in value]
    except TypeError:
        return str(value)


def _socket(node, name: str) -> dict:
    socket = node.inputs.get(name) if node is not None else None
    if socket is None:
        return {"present": False, "linked": False, "default": None}
    return {"present": True, "linked": bool(socket.is_linked), "default": _scalar(socket.default_value)}


def _record(material) -> dict:
    if material is None or not material.use_nodes or material.node_tree is None:
        return {"shader": "none"}
    nodes = material.node_tree.nodes
    output = nodes.get("Material Output")
    surface = None
    if output and output.inputs["Surface"].is_linked:
        surface = output.inputs["Surface"].links[0].from_node
    principled = nodes.get("Principled BSDF")
    if surface is not None and surface.bl_idname == "ShaderNodeBsdfGlass":
        record = {"shader": "glass_bsdf"}
        record.update({key: {"present": False, "linked": False, "default": None} for key in SOCKETS})
        record["ior"] = _socket(surface, "IOR")
        record["coat_roughness"] = _socket(surface, "Roughness")
        record["transmission_weight"] = {"present": True, "linked": False, "default": 1.0}
        record["metallic"] = {"present": True, "linked": False, "default": 0.0}
        return record
    if principled is None:
        return {"shader": None if surface is None else surface.bl_idname}
    record = {"shader": "principled", "surface": None if surface is None else surface.bl_idname}
    for key, socket_name in PRINCIPLED_NAMES.items():
        record[key] = _socket(principled, socket_name)
    record["emission_color"] = _socket(principled, "Emission Color")
    return record


def main() -> None:
    source = Path(sys.argv[1]).resolve()
    destination = Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory(prefix="principled_read_") as temporary:
        copy = Path(temporary) / "scene.blend"
        shutil.copy2(source, copy)
        bpy.ops.wm.open_mainfile(filepath=str(copy))
        materials = {material.name: _record(material) for material in bpy.data.materials}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"blend": str(source), "saved": False, "materials": materials}, indent=2) + "\n", encoding="utf-8")
    print(f"event=principled_constants materials={len(materials)} path={destination}", flush=True)


if __name__ == "__main__":
    main()
