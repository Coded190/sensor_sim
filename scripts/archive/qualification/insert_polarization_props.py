"""Add a dielectric ball and a conductor dragon to the open blend.

Blender invocation:

    blender --background scene.blend --python insert_polarization_props.py -- \\
        out.blend placement.json frame

The ball uses a Glass BSDF with IOR 1.5 and roughness 0. The Mitsuba add-on
exports that as a dielectric. The dragon uses a Glossy BSDF with roughness 0.
The add-on exports that as a conductor. The mesh data stays the Stanford PLY
so ``matrix_world`` is the Mitsuba ``to_world`` for those same vertices.

Placement is a camera ray aimed downward until it hits an upward face, then
the ball and dragon sit on that face, split along the camera's local X axis.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import mathutils

DRAGON_PLY = Path("/home/cmoore/sensor_sim/assets/dragon/dragon_vrip_res4.ply")
BALL_NAME = "polarization_dielectric_ball"
DRAGON_NAME = "polarization_conductor_dragon"
BALL_RADIUS_M = 0.10
DRAGON_HEIGHT_M = 0.28
TABLE_BALL_RADIUS_M = 0.08
TABLE_DRAGON_HEIGHT_M = 0.24


def _args() -> tuple[Path, Path, int, str | None]:
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("missing -- out.blend placement.json frame [support_object]")
    args = argv[argv.index("--") + 1 :]
    if len(args) < 3:
        raise SystemExit("missing -- out.blend placement.json frame [support_object]")
    support = args[3] if len(args) > 3 else None
    return Path(args[0]), Path(args[1]), int(args[2]), support


def _clear_material(name: str):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.node_tree.nodes.clear()
    output = material.node_tree.nodes.new("ShaderNodeOutputMaterial")
    return material, output


def _glass() -> bpy.types.Material:
    material, output = _clear_material("polarization_dielectric")
    shader = material.node_tree.nodes.new("ShaderNodeBsdfGlass")
    shader.inputs["IOR"].default_value = 1.5
    shader.inputs["Roughness"].default_value = 0.0
    shader.inputs["Color"].default_value = (0.9, 0.95, 1.0, 1.0)
    material.node_tree.links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return material


def _glossy() -> bpy.types.Material:
    material, output = _clear_material("polarization_conductor")
    shader = material.node_tree.nodes.new("ShaderNodeBsdfGlossy")
    shader.inputs["Roughness"].default_value = 0.0
    shader.inputs["Anisotropy"].default_value = 0.0
    shader.inputs["Color"].default_value = (0.955, 0.638, 0.538, 1.0)
    material.node_tree.links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return material


def _remove(name: str) -> None:
    existing = bpy.data.objects.get(name)
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)


def _named_support(camera: bpy.types.Object, object_name: str):
    """Sit the props on a named mesh, inset from the camera-facing edge.

    The offset axis is the longer horizontal side of that mesh, so a narrow
    table does not push the dragon off the top. Kitchen1 uses this for
    ``Vert_Cal.001`` (material METAL MESA). The sink is ``Circle.001``.
    """
    table = bpy.data.objects.get(object_name)
    if table is None or table.type != "MESH":
        raise RuntimeError(f"support object missing: {object_name}")
    corners = [table.matrix_world @ mathutils.Vector(corner) for corner in table.bound_box]
    top = max(corner.z for corner in corners)
    top_corners = [corner for corner in corners if abs(corner.z - top) < 0.04]
    if len(top_corners) < 3:
        raise RuntimeError(f"support {object_name} has no top face")
    origin = camera.matrix_world.translation
    nearest = min(top_corners, key=lambda corner: (corner.xy - origin.xy).length)
    center = sum(top_corners, mathutils.Vector()) / len(top_corners)
    support = nearest.lerp(center, 0.22)
    margin = 0.18
    support.x = min(max(support.x, min(corner.x for corner in top_corners) + margin), max(corner.x for corner in top_corners) - margin)
    support.y = min(max(support.y, min(corner.y for corner in top_corners) + margin), max(corner.y for corner in top_corners) - margin)
    support.z = top
    span_x = max(corner.x for corner in top_corners) - min(corner.x for corner in top_corners)
    span_y = max(corner.y for corner in top_corners) - min(corner.y for corner in top_corners)
    axis = mathutils.Vector((1.0, 0.0, 0.0) if span_x >= span_y else (0.0, 1.0, 0.0))
    return support, mathutils.Vector((0.0, 0.0, 1.0)), axis, 0.07, 0.20


def _table_support(camera: bpy.types.Object):
    """Put the props on the camera-facing part of a mesh named ``table``.

    A forward ray in the ultramodern room clears the coffee table and lands
    on the far carpet. The table top is the surface in the frame.
    """
    table = bpy.data.objects.get("table")
    if table is None or table.type != "MESH":
        return None
    corners = [table.matrix_world @ mathutils.Vector(corner) for corner in table.bound_box]
    top = max(corner.z for corner in corners)
    top_corners = [corner for corner in corners if abs(corner.z - top) < 0.03]
    if len(top_corners) < 3 or top < 0.15:
        return None
    origin = camera.matrix_world.translation
    nearest = min(top_corners, key=lambda corner: (corner.xy - origin.xy).length)
    center = sum(top_corners, mathutils.Vector()) / len(top_corners)
    support = nearest.lerp(center, 0.35)
    support.z = top
    right = camera.matrix_world.to_3x3().col[0]
    return support, mathutils.Vector((0.0, 0.0, 1.0)), right, TABLE_BALL_RADIUS_M, TABLE_DRAGON_HEIGHT_M


def _support_point(camera: bpy.types.Object) -> tuple[mathutils.Vector, mathutils.Vector, mathutils.Vector]:
    """Return a floor or table hit, the surface normal, and the camera +X axis."""
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    origin = camera.matrix_world.translation.copy()
    rotation = camera.matrix_world.to_3x3()
    forward = -rotation.col[2]
    right = rotation.col[0]
    up = rotation.col[1]
    best = None
    for pitch in (0.0, 0.15, 0.3, 0.45):
        direction = (forward - up * pitch).normalized()
        start = origin + direction * 0.3
        for _ in range(8):
            hit, location, normal, _index, _obj, _matrix = scene.ray_cast(depsgraph, start, direction, distance=12.0)
            if not hit:
                break
            distance = (location - origin).length
            score = float(normal.z)
            if 0.6 <= distance <= 8.0 and score > 0.55:
                candidate = (score, distance, location.copy(), normal.normalized().copy())
                if best is None or candidate[0] > best[0]:
                    best = candidate
            start = location + direction * 0.05
    if best is None:
        location = origin + forward * 2.0
        location.z = max(0.0, origin.z - 0.5)
        return location, mathutils.Vector((0.0, 0.0, 1.0)), right
    support, normal = best[2], best[3]
    delta = support - origin
    distance = delta.length
    # The first floor hit is far enough that a 10 cm ball is only a few dozen pixels.
    if distance > 1.35:
        support = origin + delta * (1.15 / distance)
        start = support + mathutils.Vector((0.0, 0.0, 0.8))
        hit, location, down_normal, _index, _obj, _matrix = scene.ray_cast(
            depsgraph, start, mathutils.Vector((0.0, 0.0, -1.0)), distance=2.0
        )
        if hit and float(down_normal.z) > 0.55:
            support = location.copy()
            normal = down_normal.normalized()
    return support, normal, right


def _matrix_rows(obj: bpy.types.Object) -> list[list[float]]:
    return [[float(obj.matrix_world[row][col]) for col in range(4)] for row in range(4)]


def main() -> None:
    out, placement_path, frame, support_name = _args()
    if not DRAGON_PLY.is_file():
        raise RuntimeError(f"missing dragon ply {DRAGON_PLY}")
    scene = bpy.context.scene
    scene.frame_set(frame)
    camera = scene.camera
    if camera is None:
        raise RuntimeError("scene has no camera")
    bpy.context.view_layer.update()
    table_hit = _named_support(camera, support_name) if support_name else _table_support(camera)
    if table_hit is None:
        support, normal, right = _support_point(camera)
        ball_radius = BALL_RADIUS_M
        dragon_height = DRAGON_HEIGHT_M
        ball_side, dragon_side = -0.24, 0.40
    else:
        support, normal, right, ball_radius, dragon_height = table_hit
        ball_side, dragon_side = (-0.12, 0.16) if support_name else (-0.06, 0.32)
    _remove(BALL_NAME)
    _remove(DRAGON_NAME)

    bpy.ops.mesh.primitive_uv_sphere_add(radius=ball_radius, segments=64, ring_count=32, location=(0.0, 0.0, 0.0))
    ball = bpy.context.active_object
    ball.name = BALL_NAME
    ball.data.materials.append(_glass())

    bpy.ops.wm.ply_import(filepath=str(DRAGON_PLY))
    dragon = bpy.context.active_object
    dragon.name = DRAGON_NAME
    dragon.data.materials.clear()
    dragon.data.materials.append(_glossy())
    local = [mathutils.Vector(corner) for corner in dragon.bound_box]
    min_y = min(corner.y for corner in local)
    max_y = max(corner.y for corner in local)
    center_x = 0.5 * (min(corner.x for corner in local) + max(corner.x for corner in local))
    center_z = 0.5 * (min(corner.z for corner in local) + max(corner.z for corner in local))
    scale = dragon_height / max(max_y - min_y, 1e-6)
    # +90 deg about X sends the PLY's +Y (its tall axis) to world +Z.
    rotation = mathutils.Euler((math.pi / 2.0, 0.0, 0.0), "XYZ").to_matrix()

    def place(obj: bpy.types.Object, along_right: float, lift: float) -> None:
        obj.rotation_euler = mathutils.Euler((math.pi / 2.0, 0.0, 0.0), "XYZ") if obj is dragon else mathutils.Euler()
        obj.scale = mathutils.Vector((scale, scale, scale)) if obj is dragon else mathutils.Vector((1.0, 1.0, 1.0))
        anchor = support + right.normalized() * along_right + normal * lift
        if obj is dragon:
            # world = location + R * (scale * local). Local +Y becomes world +Z.
            obj.location = mathutils.Vector(
                (
                    anchor.x - scale * center_x,
                    anchor.y + scale * center_z,
                    anchor.z - scale * min_y,
                )
            )
        else:
            obj.location = anchor
        bpy.context.view_layer.update()

    place(ball, ball_side, ball_radius)
    place(dragon, dragon_side, 0.0)
    # The rotation variable documents the same matrix the dragon object uses.
    _ = rotation
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), copy=True)
    payload = {
        "frame": frame,
        "support_m": [float(support.x), float(support.y), float(support.z)],
        "normal": [float(normal.x), float(normal.y), float(normal.z)],
        "ball": {
            "name": BALL_NAME,
            "center_m": [float(ball.location.x), float(ball.location.y), float(ball.location.z)],
            "radius_m": ball_radius,
            "blender_bsdf": "Glass, IOR 1.5, roughness 0",
            "mitsuba_bsdf": "dielectric, int_ior 1.5, ext_ior 1.0",
        },
        "dragon": {
            "name": DRAGON_NAME,
            "ply": str(DRAGON_PLY),
            "height_m": dragon_height,
            "matrix_world": _matrix_rows(dragon),
            "blender_bsdf": "Glossy, roughness 0, copper color",
            "mitsuba_bsdf": "conductor, material Cu",
        },
    }
    placement_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"event=props_inserted ball={payload['ball']['center_m']} support={payload['support_m']} out={out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
