"""Pure decoder for the recording callback's contact header fields.

The Isaac callback copies these names from the PhysX header. Tests use the
same field names as the CPU cube-drop validator.
"""

from __future__ import annotations


def decode_contact_header(header, event_names: dict[str, int]) -> dict:
    type_name = "unknown"
    for name, value in event_names.items():
        if int(header.type) == int(value):
            type_name = name
            break
    return {
        "type_name": type_name,
        "actor0": str(header.actor0),
        "actor1": str(header.actor1),
        "collider0": str(header.collider0),
        "collider1": str(header.collider1),
    }
