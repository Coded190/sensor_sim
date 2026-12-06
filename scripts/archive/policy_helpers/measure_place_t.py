"""Measure place_t goals for kitchen1, diningroom, and ultramodern.

Entry point. Geometry is CPU. The kitchen1 wrist still is the only GPU step,
and it runs only after all three blends exist and a mesh loader can read them.

Call chain:
1. ``resolve_blends``
2. ``support_surfaces`` inside ``measure_mesh``
3. ``wrist_offset`` from the finger mesh
4. ``placement.json`` and a top-down figure per room
5. ``wait_for_gpu``
6. kitchen1 wrist still

A missing blend prints ``reason=scene_missing`` and exits before any pose is invented.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensor_sim.policy.franka_placement import (  # noqa: E402
    PANDA_URDF,
    fingertip_z,
    load_panda,
    measure_mesh,
    resolve_blends,
    save_topdown,
    support_surfaces,
    wrist_offset,
    write_placement,
)
from sensor_sim.policy.gpu_wait import wait_for_gpu  # noqa: E402
from sensor_sim.policy.place_t_log import event_line  # noqa: E402

NEED_MIB = 24576


def load_blend_mesh(path: Path):
    """Read a blend's mesh. This host has no bpy, so a present file still stops."""
    try:
        import bpy  # type: ignore
    except ImportError as exc:
        raise RuntimeError(f"reason=blend_loader_missing path={path}") from exc
    bpy.ops.wm.open_mainfile(filepath=str(path))
    vertices = []
    faces = []
    offset = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        matrix = obj.matrix_world
        for vertex in mesh.vertices:
            point = matrix @ vertex.co
            vertices.append((point.x, point.y, point.z))
        for polygon in mesh.polygons:
            loop = [vertex + offset for vertex in polygon.vertices]
            if len(loop) == 3:
                faces.append(tuple(loop))
            elif len(loop) > 3:
                for index in range(1, len(loop) - 1):
                    faces.append((loop[0], loop[index], loop[index + 1]))
        offset += len(mesh.vertices)
    import numpy as np

    if not vertices or not faces:
        raise RuntimeError(f"reason=blend_empty path={path}")
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def kitchen1_still(blend: Path) -> None:
    """Wait for 24 GiB free, then record that the still needs the loaded scene.

    The still is a Mitsuba frame of the measured camera. Without a loaded
    blend there is no frame to write, and this function does not invent one.
    """
    if not blend.is_file():
        event_line("wrist_check", reason="scene_missing", path=str(blend))
        raise SystemExit(1)
    chosen = wait_for_gpu(NEED_MIB)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(chosen["index"])
    event_line(
        "wrist_check",
        status="blocked",
        reason="mitsuba_room_not_wired",
        gpu=chosen["index"],
        free_mib_at_start=chosen["free_mib"],
        path=str(blend),
    )


def main() -> None:
    found = resolve_blends(ROOT)
    if len(found) != 3:
        raise SystemExit(1)
    model = load_panda()
    tip = fingertip_z(model, PANDA_URDF)
    wrist = wrist_offset(tip)
    event_line(
        "wrist_offset",
        parent=wrist["parent"],
        translation_m=wrist["translation_m"],
        pitch_deg=wrist["pitch_deg"],
        fingertip_z_m=wrist["fingertip_z_m"],
    )
    rooms = {}
    for name, path in found:
        try:
            vertices, faces = load_blend_mesh(path)
        except RuntimeError as exc:
            event_line("measure_place_t", reason=str(exc).split(" ", 1)[0].replace("reason=", ""), scene=name, path=str(path))
            raise SystemExit(1) from exc
        surfaces = support_surfaces(vertices, faces)
        measured = measure_mesh(model, vertices, faces)
        rooms[name] = measured
        if measured["reason"] != "unreachable":
            save_topdown(
                ROOT / "reports/rss_place_t" / name / "topdown.png",
                surfaces["support"]["centroids"],
                measured["base_position_m"][:2],
                measured["goal_position_m"][:2],
            )
    write_placement(ROOT / "reports/rss_place_t/placement.json", rooms, wrist)
    kitchen1 = dict(found)["kitchen1"]
    kitchen1_still(kitchen1)


if __name__ == "__main__":
    main()
