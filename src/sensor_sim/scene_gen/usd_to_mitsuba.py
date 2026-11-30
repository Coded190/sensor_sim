"""Build a Mitsuba scene from a room USDC bundle.

The installed Mitsuba 3.9.1 build has ``Mesh.write_ply`` and a ``ply`` plugin.
It has no ``packed`` plugin and ``Mesh.write_packed`` is absent. Packed output
is recorded as unavailable. The Y-up OBJ conversion is not applied here.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

from sensor_sim.scene_gen.light_units import area_radiance_from_watts, classify_point_emitter
from sensor_sim.scene_gen.room_scene_manifest import MATRIX_CONVENTION, SCHEMA, validate

POLARIZATION_DIELECTRIC = "polarization_aware_dielectric"
POLARIZATION_CONDUCTOR = "polarization_aware_conductor"
POLARIZATION_PLASTIC = "polarization_aware_plastic"
DEPOLARIZING = "depolarizing_approximation"


class UsdMitsubaError(RuntimeError):
    """The USD stage could not be turned into a Mitsuba scene."""


def classify_surface(*, metallic: float, roughness: float, transmission: float) -> str:
    """Separate RGB shading from whether the chosen BSDF models polarization."""
    if float(transmission) > 0.5:
        return POLARIZATION_DIELECTRIC
    if float(metallic) > 0.5:
        return POLARIZATION_CONDUCTOR
    if float(roughness) < 0.95:
        return POLARIZATION_PLASTIC
    return DEPOLARIZING


def usd_matrix_to_mitsuba(rows: list[list[float]]) -> list[list[float]]:
    """USD stores a row-vector matrix. Mitsuba multiplies column vectors."""
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise UsdMitsubaError("reason=matrix_shape")
    return np.transpose(matrix).tolist()


# Blender's unrotated Environment Texture uses Z-up equirectangular coordinates
# and treats v=0 as the bottom of the file. Mitsuba's envmap uses v=0 as the
# top of the file and +Y as that pole. This column-vector matrix is the
# rotation that makes those two lookups agree. It is not the USD dome euler
# and it is not Isaac's dome yaw.
BLENDER_ENVIRONMENT_TO_MITSUBA = [
    [0.0, 0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
]


def write_triangle_ply(path: Path, vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, normals: np.ndarray) -> None:
    """Binary little-endian triangle PLY. UV channels are ``u`` and ``v``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float u\nproperty float v\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\nend_header\n"
    )
    blob = bytearray(header.encode("ascii"))
    for vertex, normal, uv in zip(vertices, normals, uvs, strict=True):
        blob += struct.pack("<8f", float(vertex[0]), float(vertex[1]), float(vertex[2]), float(normal[0]), float(normal[1]), float(normal[2]), float(uv[0]), float(uv[1]))
    for face in faces:
        blob += struct.pack("<B3i", 3, int(face[0]), int(face[1]), int(face[2]))
    path.write_bytes(blob)


def _rows(matrix) -> list[list[float]]:
    return [[float(matrix[row][column]) for column in range(4)] for row in range(4)]


def _mul(left, right):
    return (np.asarray(left, dtype=np.float64) @ np.asarray(right, dtype=np.float64)).tolist()


def _local_matrix(prim) -> list[list[float]]:
    from pxr import Usd, UsdGeom

    xform = UsdGeom.Xformable(prim)
    if not xform:
        return _identity()
    return _rows(xform.GetLocalTransformation())


def _identity() -> list[list[float]]:
    return np.eye(4).tolist()


def _sanitize(name: str) -> str:
    return "".join(character if character.isalnum() or character == "_" else "_" for character in name)


def _triangulate(counts, indices) -> list[list[int]]:
    faces, _sources = _triangulate_indexed(counts, indices)
    return faces


def _triangulate_indexed(counts, indices) -> tuple[list[list[int]], list[int]]:
    """Triangles plus the original face index each triangle came from."""
    faces = []
    sources = []
    cursor = 0
    for face_index, count in enumerate(counts):
        polygon = list(indices[cursor : cursor + int(count)])
        cursor += int(count)
        if len(polygon) < 3:
            continue
        for offset in range(1, len(polygon) - 1):
            faces.append([int(polygon[0]), int(polygon[offset]), int(polygon[offset + 1])])
            sources.append(face_index)
    return faces, sources


def _extract_triangles(points, faces, uvs, normals, keep: np.ndarray):
    """Copy the selected triangles and compact their vertex indices."""
    chosen = np.asarray(faces, dtype=np.int32)[keep]
    used, inverse = np.unique(chosen, return_inverse=True)
    return points[used], inverse.reshape(chosen.shape), uvs[used], normals[used]


def _face_varying_split(points, faces, uvs, normals) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One vertex per corner when UVs or normals change across a face."""
    unique: dict[tuple, int] = {}
    out_v, out_u, out_n, out_f = [], [], [], []
    for face_index, face in enumerate(faces):
        remapped = []
        for corner, index in enumerate(face):
            uv = uvs[face_index * 3 + corner] if len(uvs) == len(faces) * 3 else uvs[index]
            normal = normals[face_index * 3 + corner] if len(normals) == len(faces) * 3 else normals[index]
            key = (index, tuple(np.round(uv, 6)), tuple(np.round(normal, 6)))
            if key not in unique:
                unique[key] = len(out_v)
                out_v.append(points[index])
                out_u.append(uv)
                out_n.append(normal)
            remapped.append(unique[key])
        out_f.append(remapped)
    return np.asarray(out_v, dtype=np.float64), np.asarray(out_f, dtype=np.int32), np.asarray(out_u, dtype=np.float64), np.asarray(out_n, dtype=np.float64)


def _flip_if_mirrored(vertices, faces, normals, matrix_rows) -> tuple[np.ndarray, np.ndarray]:
    if np.linalg.det(np.asarray(matrix_rows, dtype=np.float64)[:3, :3]) >= 0.0:
        return faces, normals
    return faces[:, ::-1], -normals


def read_stage_geometry(stage, bundle: Path | None = None) -> dict:
    """Read meshes and both instance kinds without flattening the stage."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    prototypes = []
    instances = []
    seen: dict[str, list[str]] = {}

    def add_mesh(prim, prototype_path: str) -> list[str]:
        if prototype_path in seen:
            return seen[prototype_path]
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
        counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
        indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
        faces, sources = _triangulate_indexed(counts, indices)
        uv_primvar = "st"
        interpolation = "vertex"
        uvs = np.zeros((len(points), 2), dtype=np.float64)
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if primvar and primvar.GetAttr().Get() is not None:
            values = np.asarray(primvar.GetAttr().Get(), dtype=np.float64)
            interpolation = str(primvar.GetInterpolation())
            indices_attr = primvar.GetIndicesAttr().Get()
            if interpolation == "faceVarying":
                uvs = values[:, :2]
            elif indices_attr is not None:
                uvs = values[np.asarray(indices_attr, dtype=np.int32), :2]
            elif len(values) == len(points):
                uvs = values[:, :2]
        normals = np.zeros((len(points), 3), dtype=np.float64)
        normal_values = mesh.GetNormalsAttr().Get()
        if normal_values is not None and len(normal_values) == len(points):
            normals = np.asarray(normal_values, dtype=np.float64)
        elif faces:
            normals = _geometric_normals(points, faces)
        if interpolation == "faceVarying":
            corner_normals = np.repeat(normals, 3, axis=0) if len(normals) == len(points) else normals
            points, faces_arr, uvs, normals = _face_varying_split(points, faces, uvs, corner_normals)
        else:
            faces_arr = np.asarray(faces, dtype=np.int32) if faces else np.zeros((0, 3), dtype=np.int32)
            if len(uvs) != len(points):
                uvs = np.zeros((len(points), 2), dtype=np.float64)
        local = _local_matrix(prim)
        pieces = _material_bind_pieces(prim, len(faces_arr), sources)
        ids = []
        for piece in pieces:
            if piece["keep"] is None:
                piece_points, piece_faces, piece_uvs, piece_normals = points, faces_arr, uvs, normals
            else:
                piece_points, piece_faces, piece_uvs, piece_normals = _extract_triangles(points, faces_arr, uvs, normals, piece["keep"])
            suffix = "" if not piece["name"] else f"_{piece['name']}"
            prototype_id = _sanitize((prototype_path.strip("/") + suffix).replace("/", "_") or "mesh")
            if prototype_id in ids:
                prototype_id = f"{prototype_id}_{len(ids)}"
            material_prim = piece["material_prim"]
            prototypes.append(
                {
                    "id": prototype_id,
                    "usd_path": prototype_path,
                    "material_prim": str(material_prim.GetPath()),
                    "prototype_local_transform": local,
                    "local_bounds": _bounds(piece_points),
                    "mesh_hash": hashlib.sha256(np.ascontiguousarray(piece_points).tobytes()).hexdigest(),
                    "vertex_count": int(len(piece_points)),
                    "face_count": int(len(piece_faces)),
                    "material_subsets": piece["meta"],
                    "uv_primvar": {"name": uv_primvar, "interpolation": interpolation},
                    "source_object": prim.GetName(),
                    "material_id": material_record_from_prim(material_prim, bundle)["id"] if bundle else None,
                    "points": piece_points,
                    "faces": piece_faces,
                    "uvs": piece_uvs,
                    "normals": piece_normals,
                }
            )
            ids.append(prototype_id)
        seen[prototype_path] = ids
        return ids

    for prim in stage.Traverse():
        if prim.IsInstanceProxy():
            continue
        instancer = UsdGeom.PointInstancer(prim)
        if instancer and prim.GetTypeName() == "PointInstancer":
            indices = [int(value) for value in (instancer.GetProtoIndicesAttr().Get() or [])]
            relations = instancer.GetPrototypesRel().GetTargets()
            groups = []
            for target in relations:
                proto_prim = stage.GetPrimAtPath(target)
                mesh_prim = proto_prim if proto_prim.GetTypeName() == "Mesh" else next((child for child in Usd.PrimRange(proto_prim) if child.GetTypeName() == "Mesh"), None)
                if mesh_prim is None:
                    continue
                groups.append(add_mesh(mesh_prim, str(mesh_prim.GetPath())))
            computed = instancer.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default())
            instancer_world = _rows(cache.GetLocalToWorldTransform(prim))
            matrices = [_mul(instancer_world, _rows(matrix)) for matrix in computed]
            invisible = [int(value) for value in (instancer.GetInvisibleIdsAttr().Get() or [])]
            inactive_attr = getattr(instancer, "GetInactiveIdsAttr", None)
            inactive = [int(value) for value in ((inactive_attr().Get() if inactive_attr else None) or [])]
            instancer_id = _sanitize(str(prim.GetPath()).strip("/"))
            if not groups or all(len(group) == 1 for group in groups):
                instances.append(
                    {
                        "kind": "point_instancer",
                        "id": instancer_id,
                        "prim_path": str(prim.GetPath()),
                        "prototypes": [group[0] for group in groups],
                        "proto_indices": indices,
                        "matrices": matrices,
                        "inactive_ids": inactive,
                        "invisible_ids": invisible,
                        "time_code": "default",
                        "prototype_transform_included": True,
                        "visible": True,
                    }
                )
            else:
                for group in groups:
                    for prototype_id in group:
                        instances.append(
                            {
                                "kind": "point_instancer",
                                "id": _sanitize(f"{instancer_id}_{prototype_id}"),
                                "prim_path": str(prim.GetPath()),
                                "prototypes": [prototype_id],
                                "proto_indices": [0 for _ in indices],
                                "matrices": matrices,
                                "inactive_ids": inactive,
                                "invisible_ids": invisible,
                                "time_code": "default",
                                "prototype_transform_included": True,
                                "visible": True,
                            }
                        )
            continue
        if prim.GetTypeName() != "Mesh":
            continue
        prototype_ids = add_mesh(prim, str(prim.GetPath()))
        parent = prim.GetParent()
        world = _rows(cache.GetLocalToWorldTransform(prim))
        local = _local_matrix(prim)
        for index, prototype_id in enumerate(prototype_ids):
            instances.append(
                {
                    "kind": "instance",
                    "id": _sanitize(str(prim.GetPath()).strip("/")) if index == 0 and len(prototype_ids) == 1 else prototype_id,
                    "prototype_id": prototype_id,
                    "usd_path": str(prim.GetPath()),
                    "parent_path": str(parent.GetPath()) if parent else "/",
                    "local_transform": local,
                    "world_transform": world,
                    "visible": True,
                    "material_override_id": None,
                }
            )
    return {"prototypes": prototypes, "instances": instances}


def _material_bind_pieces(prim, face_count: int, sources: list[int]) -> list[dict]:
    """One piece per materialBind subset, plus faces the subsets do not cover.

    Subset indices are original mesh faces. ``sources`` maps each triangle back
    to that face. A mesh with no materialBind subset stays one piece.
    """
    from pxr import UsdGeom, UsdShade

    subsets = []
    for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(prim)):
        if str(subset.GetFamilyNameAttr().Get() or "") != "materialBind":
            continue
        face_ids = {int(value) for value in (subset.GetIndicesAttr().Get() or [])}
        binding = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding()
        material = binding.GetMaterial() if binding else None
        subsets.append((subset.GetPrim().GetName(), face_ids, material.GetPrim() if material else prim))
    if not subsets:
        return [{"name": None, "keep": None, "material_prim": prim, "meta": []}]
    covered: set[int] = set()
    pieces = []
    for name, face_ids, material_prim in subsets:
        covered.update(face_ids)
        keep = np.asarray([index for index, source in enumerate(sources) if source in face_ids], dtype=np.int32)
        if len(keep) == 0:
            continue
        pieces.append({"name": name, "keep": keep, "material_prim": material_prim, "meta": [{"name": name, "face_count": int(len(keep))}]})
    remainder = np.asarray([index for index, source in enumerate(sources) if source not in covered], dtype=np.int32)
    if len(remainder):
        pieces.append({"name": None, "keep": remainder, "material_prim": prim, "meta": []})
    if not pieces:
        return [{"name": None, "keep": None, "material_prim": prim, "meta": []}]
    del face_count
    return pieces


def _geometric_normals(points, faces) -> np.ndarray:
    normals = np.zeros_like(points)
    for face in faces:
        a, b, c = points[face[0]], points[face[1]], points[face[2]]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length > 1e-12:
            normal = normal / length
        for index in face:
            normals[index] += normal
    lengths = np.linalg.norm(normals, axis=1)
    return np.divide(normals, lengths[:, None], out=np.zeros_like(normals), where=lengths[:, None] > 1e-12)


def _bounds(points: np.ndarray) -> list[list[float]]:
    if len(points) == 0:
        return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    return [points.min(axis=0).tolist(), points.max(axis=0).tolist()]


def material_record_from_prim(prim, bundle: Path) -> dict:
    """Read a Preview Surface when one is bound. Missing maps raise later, not here."""
    from pxr import UsdShade

    if prim.GetTypeName() == "Material":
        material = UsdShade.Material(prim)
    else:
        binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        material = binding[0] if isinstance(binding, tuple) else binding
    record = {
        "id": _sanitize(prim.GetName() or "material"),
        "usd_path": "",
        "albedo": [0.6, 0.6, 0.6],
        "roughness": 0.5,
        "metallic": 0.0,
        "transmission": 0.0,
        "normal": None,
        "albedo_texture": None,
        "roughness_texture": None,
        "metallic_texture": None,
        "fallback_reason": "no_bound_material" if not material else "",
    }
    if not material:
        record["polarization_class"] = classify_surface(metallic=0.0, roughness=1.0, transmission=0.0)
        return record
    record["id"] = _sanitize(str(material.GetPath()).strip("/"))
    record["usd_path"] = str(material.GetPath())
    surface = material.ComputeSurfaceSource()
    shader = surface[0] if isinstance(surface, tuple) else surface
    if not shader:
        record["fallback_reason"] = "no_surface_shader"
        record["polarization_class"] = DEPOLARIZING
        return record
    record.update(_shader_values(shader, bundle))
    _apply_transmission(record, material.GetPrim())
    record["polarization_class"] = classify_surface(
        metallic=float(record["metallic"]),
        roughness=float(record["roughness"]),
        transmission=float(record["transmission"]),
    )
    return annotate_material(record)


def _shader_values(shader, bundle: Path) -> dict:
    from pxr import Sdf, UsdShade

    values = {"albedo": [0.6, 0.6, 0.6], "roughness": 0.5, "metallic": 0.0, "transmission": 0.0, "opacity": None, "normal": None, "albedo_texture": None, "roughness_texture": None, "metallic_texture": None, "fallback_reason": ""}
    mapping = {
        "diffuseColor": "albedo",
        "roughness": "roughness",
        "metallic": "metallic",
        "opacity": "opacity",
    }
    for name, field in mapping.items():
        input_attr = shader.GetInput(name)
        if not input_attr:
            continue
        source = input_attr.GetConnectedSource()
        if source and source[0]:
            path = _texture_file(source[0], bundle)
            if field == "albedo":
                values["albedo_texture"] = path
            elif field == "roughness":
                values["roughness_texture"] = path
            elif field == "metallic":
                values["metallic_texture"] = path
            continue
        raw = input_attr.Get()
        if raw is None or field is None:
            continue
        if field == "albedo":
            values["albedo"] = [float(raw[0]), float(raw[1]), float(raw[2])]
        else:
            values[field] = float(raw)
    ior = shader.GetInput("ior")
    if ior and ior.Get() is not None and float(ior.Get()) >= 1.0:
        values["ior"] = float(ior.Get())
        values["ior_source"] = "authored"
    emission = shader.GetInput("emissiveColor")
    if emission and emission.Get() is not None:
        raw_emission = emission.Get()
        color = [float(raw_emission[0]), float(raw_emission[1]), float(raw_emission[2])]
        if any(abs(channel) > 0.0 for channel in color):
            values["emissive_color"] = color
            values["emission_conversion"] = "preview_surface_emissive_color"
    normal = shader.GetInput("normal")
    if normal and normal.GetConnectedSource() and normal.GetConnectedSource()[0]:
        values["normal"] = _texture_file(normal.GetConnectedSource()[0], bundle)
    if shader.GetIdAttr().Get() not in (None, "UsdPreviewSurface"):
        values["fallback_reason"] = f"shader_id={shader.GetIdAttr().Get()}"
    del Sdf, UsdShade
    return values


def _texture_file(shader, bundle: Path) -> str | None:
    file_input = shader.GetInput("file")
    if not file_input or file_input.Get() is None:
        return None
    asset = file_input.Get()
    raw = asset.path if hasattr(asset, "path") else str(asset)
    path = Path(raw)
    if not path.is_absolute():
        path = bundle / path
    if not path.is_file():
        raise UsdMitsubaError(f"reason=missing_texture path={raw}")
    try:
        return path.resolve().relative_to(bundle.resolve()).as_posix()
    except ValueError as exc:
        raise UsdMitsubaError(f"reason=texture_outside_bundle path={path}") from exc


def _apply_transmission(record: dict, material_prim) -> None:
    """Select dielectric from the transmission attribute or a glass opacity.

    Opacity in (0, 1) is the Exchange glass approximation. It is not a measured
    transmittance. ``sensor_sim:transmission_weight`` above 0.5 is the Principled
    socket, stored because Preview Surface has no transmission input.
    """
    weight = material_prim.GetAttribute("sensor_sim:transmission_weight").Get()
    if weight is not None and float(weight) > 0.5:
        record["transmission"] = float(weight)
        record["transmission_source"] = "sensor_sim:transmission_weight"
        return
    opacity = record.get("opacity")
    source_name = str(material_prim.GetAttribute("sensor_sim:source_material").Get() or "")
    names = f"{material_prim.GetName()} {source_name}".lower()
    if "glass" in names and opacity is not None and 0.0 < float(opacity) < 1.0:
        record["transmission"] = 1.0
        record["transmission_source"] = "glass_opacity_approximation"
        record["opacity_note"] = "opacity_is_not_transmittance"


def annotate_material(record: dict) -> dict:
    """Name optical approximations. They are warnings, not recovered measurements."""
    warnings = list(record.get("warnings") or [])
    record["spectral_source"] = "rgb_albedo_approximation"
    kind = record.get("polarization_class")
    if kind == POLARIZATION_DIELECTRIC:
        authored = record.get("ior") if record.get("ior_source") == "authored" else None
        if authored is None or float(authored) < 1.0:
            record["ior"] = 1.5
            record["ior_source"] = "fallback_1.5"
            warnings.append({"warning": "transmission_model_simplified", "ior": 1.5, "ior_source": "fallback_1.5"})
        else:
            record["ior"] = float(authored)
            warnings.append({"warning": "transmission_model_simplified", "ior": float(authored), "ior_source": "authored", "opacity_is_not_transmittance": record.get("opacity_note") == "opacity_is_not_transmittance"})
    if kind == POLARIZATION_CONDUCTOR:
        record["conductor_constants_source"] = "aluminum_fallback"
        warnings.append({"warning": "aluminum_fallback"})
    warnings.append({"warning": "clearcoat_unavailable"})
    warnings.append({"warning": "sheen_unavailable"})
    record["warnings"] = warnings
    return record


def material_conversion_failures(materials: list[dict]) -> list[dict]:
    """A nonempty fallback is a failed conversion. Named optical warnings are not."""
    failures = []
    for material in materials:
        reason = str(material.get("fallback_reason") or "")
        if reason:
            failures.append({"id": material.get("id"), "reason": reason})
    return failures


def camera_report(camera: dict) -> dict:
    """Field of view from the manifest camera. Horizontal fit is not assumed."""
    model = str(camera.get("camera_model") or camera.get("type") or "PERSP")
    focal = float(camera["lens_mm"])
    sensor_w = float(camera["sensor_width_mm"])
    sensor_h = float(camera.get("sensor_height_mm") or 0.0)
    if "sensor_fit" not in camera:
        fit = "HORIZONTAL"
        unsupported_fit = ["sensor_fit_not_recorded"]
    else:
        fit = str(camera.get("sensor_fit") or "HORIZONTAL").upper()
        unsupported_fit = []
    resolution = camera.get("resolution") or [1280, 720]
    pixel_aspect = float(camera.get("pixel_aspect") or 1.0)
    shift = [float(camera.get("shift_x") or 0.0), float(camera.get("shift_y") or 0.0)]
    unsupported = list(unsupported_fit)
    if model.upper() not in {"PERSP", "PERSPECTIVE"}:
        unsupported.append(f"camera_model={model}")
    if shift != [0.0, 0.0]:
        unsupported.append("camera_shift_not_applied")
    if fit == "VERTICAL":
        if sensor_h <= 0:
            unsupported.append("sensor_height_missing")
            fov = float(np.degrees(2.0 * np.arctan(sensor_w / (2.0 * focal))))
            axis = "x"
        else:
            fov = float(np.degrees(2.0 * np.arctan(sensor_h / (2.0 * focal))))
            axis = "y"
    elif fit == "AUTO" and sensor_h > 0:
        sensor_aspect = sensor_w / sensor_h
        resolution_aspect = (float(resolution[0]) * pixel_aspect) / float(resolution[1])
        if sensor_aspect >= resolution_aspect:
            fov = float(np.degrees(2.0 * np.arctan(sensor_w / (2.0 * focal))))
            axis = "x"
        else:
            fov = float(np.degrees(2.0 * np.arctan(sensor_h / (2.0 * focal))))
            axis = "y"
    else:
        fov = float(np.degrees(2.0 * np.arctan(sensor_w / (2.0 * focal))))
        axis = "x"
        if fit not in {"HORIZONTAL", "AUTO"}:
            unsupported.append(f"sensor_fit={fit}")
    return {
        "camera_model": model,
        "focal_length_mm": focal,
        "sensor_width_mm": sensor_w,
        "sensor_height_mm": sensor_h,
        "sensor_fit": fit,
        "fov": fov,
        "fov_axis": axis,
        "resolution": list(resolution),
        "pixel_aspect": pixel_aspect,
        "shift": shift,
        "clip": camera.get("clip"),
        "origin_m": camera.get("origin_m"),
        "forward": camera.get("forward"),
        "unsupported": unsupported,
    }


def validate_mesh_arrays(points, faces, normals, uvs, *, textured: bool, prototype_id: str) -> list[dict]:
    """Reject a prototype that cannot be drawn. A zero-area triangle is reported."""
    points = np.asarray(points, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    normals = np.asarray(normals, dtype=np.float64)
    uvs = np.asarray(uvs, dtype=np.float64)
    if len(points) == 0 or not np.isfinite(points).all():
        raise UsdMitsubaError(f"reason=invalid_positions id={prototype_id}")
    if len(faces) == 0 or int(faces.min()) < 0 or int(faces.max()) >= len(points):
        raise UsdMitsubaError(f"reason=invalid_faces id={prototype_id}")
    if len(normals) != len(points) or not np.isfinite(normals).all() or float(np.linalg.norm(normals, axis=1).min()) < 1e-8:
        raise UsdMitsubaError(f"reason=invalid_normals id={prototype_id}")
    if textured and (len(uvs) != len(points) or not np.isfinite(uvs).all() or float(np.abs(uvs).sum()) == 0.0):
        raise UsdMitsubaError(f"reason=invalid_uv id={prototype_id}")
    degenerate = 0
    positive = 0
    for face in faces:
        area = float(np.linalg.norm(np.cross(points[face[1]] - points[face[0]], points[face[2]] - points[face[0]])))
        if area < 1e-12:
            degenerate += 1
        else:
            positive += 1
    if positive == 0:
        raise UsdMitsubaError(f"reason=degenerate_triangle id={prototype_id}")
    extent = points.max(axis=0) - points.min(axis=0)
    if float(np.max(extent)) <= 0.0:
        raise UsdMitsubaError(f"reason=degenerate_bounds id={prototype_id}")
    if degenerate:
        return [{"id": prototype_id, "warning": "degenerate_triangle", "count": int(degenerate)}]
    return []


def world_bounds(local_bounds, world_transform) -> list[list[float]]:
    """Axis-aligned bounds of the local box after the row-vector world matrix."""
    minimum, maximum = np.asarray(local_bounds, dtype=np.float64)
    corners = np.array([[x, y, z, 1.0] for x in (minimum[0], maximum[0]) for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])])
    transformed = corners @ np.asarray(world_transform, dtype=np.float64)
    return [transformed[:, :3].min(axis=0).tolist(), transformed[:, :3].max(axis=0).tolist()]


def bsdf_dict(material: dict, bundle: Path) -> dict:
    """RGB BSDF for the polarized variant. Depolarizing choices are labeled."""
    kind = material.get("polarization_class") or classify_surface(
        metallic=float(material.get("metallic") or 0.0),
        roughness=float(material.get("roughness") or 0.5),
        transmission=float(material.get("transmission") or 0.0),
    )
    albedo = _bitmap_or_rgb(material.get("albedo_texture"), material.get("albedo") or [0.6, 0.6, 0.6], bundle, raw=False)
    roughness = float(material.get("roughness") or 0.5)
    if kind == POLARIZATION_CONDUCTOR:
        bsdf = {"type": "roughconductor", "material": "Al", "distribution": "beckmann", "alpha": max(roughness, 1e-3) ** 2}
    elif kind == POLARIZATION_DIELECTRIC:
        bsdf = {"type": "dielectric", "int_ior": float(material.get("ior") or 1.5), "ext_ior": 1.0}
    elif kind == POLARIZATION_PLASTIC:
        bsdf = {"type": "pplastic", "diffuse_reflectance": albedo, "alpha": max(roughness, 1e-3) ** 2, "int_ior": 1.5}
    else:
        bsdf = {"type": "diffuse", "reflectance": albedo}
    normal = material.get("normal")
    if normal:
        bsdf = {"type": "normalmap", "normalmap": {"type": "bitmap", "filename": str((bundle / normal).resolve()), "raw": True}, "bsdf": bsdf}
    return bsdf


def _bitmap_or_rgb(relative: str | None, rgb: list[float], bundle: Path, *, raw: bool):
    if not relative:
        return {"type": "rgb", "value": [float(channel) for channel in rgb]}
    path = bundle / relative
    if not path.is_file():
        raise UsdMitsubaError(f"reason=missing_texture path={relative}")
    record = {"type": "bitmap", "filename": str(path.resolve())}
    if raw:
        record["raw"] = True
    return record


def build_scene_dict(manifest: dict, bundle: Path, geometry_dir: Path, *, variant: str = "scalar_spectral_polarized", recorded_unbound: set[str] | None = None) -> dict:
    """Mitsuba dictionary. Keys have no periods. Emitters stay outside shape groups."""
    import mitsuba as mi

    mi.set_variant(variant)
    validate(manifest)
    scene = {"type": "scene", "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 5}}}
    camera = manifest["cameras"][0]
    scene["sensor"] = _sensor(camera)
    environment = manifest.get("environment") or {}
    if environment.get("type") == "constant":
        scene["environment"] = {"type": "constant", "radiance": {"type": "rgb", "value": environment["radiance"]}}
    elif environment.get("type") == "envmap" and environment.get("filename"):
        emitter = {"type": "envmap", "filename": str((bundle / environment["filename"]).resolve()), "scale": float(environment.get("scale") or 1.0)}
        if environment.get("mitsuba_to_world"):
            emitter["to_world"] = mi.ScalarTransform4f(np.asarray(environment["mitsuba_to_world"], dtype=np.float64))
        scene["environment"] = emitter
    for light in manifest["lights"]:
        if not light.get("included", True):
            continue
        key = _sanitize(light["id"])
        scene[key] = _emitter(light)
    materials = {item["id"]: item for item in manifest["materials"]}
    written = {}
    for prototype in manifest["geometry_prototypes"]:
        mesh_path = geometry_dir / f"proto_{prototype['id']}.ply"
        if not mesh_path.is_file():
            raise UsdMitsubaError(f"reason=missing_ply path={mesh_path.name}")
        material_id = prototype.get("material_id") or (manifest["materials"][0]["id"] if manifest["materials"] else None)
        material = materials.get(material_id)
        allowed_unbound = recorded_unbound or set()
        reason = "" if material is None else str(material.get("fallback_reason") or "")
        if material is None or (reason and material_id not in allowed_unbound):
            raise UsdMitsubaError(f"reason={reason or 'no_bound_material'} id={material_id}")
        group = _sanitize(f"group_{prototype['id']}_{material_id or 'none'}")
        if group not in written:
            mesh = {"type": "ply", "filename": str(mesh_path.resolve()), "bsdf": bsdf_dict(material, bundle)}
            emission = material.get("emissive_color") if material else None
            if emission and any(abs(float(channel)) > 0.0 for channel in emission):
                mesh["emitter"] = {"type": "area", "radiance": {"type": "rgb", "value": [float(channel) for channel in emission]}}
            scene[group] = {"type": "shapegroup", "mesh": mesh}
            written[group] = material_id
        prototype["shape_group"] = group
    groups = {item["id"]: item["shape_group"] for item in manifest["geometry_prototypes"]}
    for instance in manifest["instances"]:
        if instance.get("kind") == "point_instancer":
            hidden = set(instance.get("invisible_ids") or []) | set(instance.get("inactive_ids") or [])
            for index, proto_index in enumerate(instance["proto_indices"]):
                if index in hidden:
                    continue
                prototype_id = instance["prototypes"][int(proto_index)]
                key = _sanitize(f"{instance['id']}_{index}")
                scene[key] = {"type": "instance", "to_world": mi.ScalarTransform4f(np.asarray(usd_matrix_to_mitsuba(instance["matrices"][index]), dtype=np.float64)), "shapegroup": {"type": "ref", "id": groups[prototype_id]}}
            continue
        if instance.get("visible") is False:
            continue
        key = _sanitize(instance["id"])
        scene[key] = {"type": "instance", "to_world": mi.ScalarTransform4f(np.asarray(usd_matrix_to_mitsuba(instance["world_transform"]), dtype=np.float64)), "shapegroup": {"type": "ref", "id": groups[instance["prototype_id"]]}}
    if any("." in key for key in scene):
        raise UsdMitsubaError("reason=period_in_key")
    return scene


def _sensor(camera: dict) -> dict:
    import mitsuba as mi

    report = camera_report(camera)
    if any(item.startswith("camera_model=") for item in report["unsupported"]):
        raise UsdMitsubaError("reason=unsupported_camera " + ",".join(report["unsupported"]))
    origin = camera["origin_m"]
    forward = np.asarray(camera["forward"], dtype=np.float64)
    forward = forward / np.linalg.norm(forward)
    target = (np.asarray(origin, dtype=np.float64) + forward).tolist()
    width = int(report["resolution"][0])
    height = int(report["resolution"][1])
    return {
        "type": "perspective",
        "fov": report["fov"],
        "fov_axis": report["fov_axis"],
        "to_world": mi.ScalarTransform4f.look_at(origin=origin, target=target, up=camera.get("up", [0.0, 0.0, 1.0])),
        "sampler": {"type": "independent"},
        "film": {"type": "hdrfilm", "width": width, "height": height, "pixel_format": "rgb", "rfilter": {"type": "box"}},
    }


def _light_counts(lights: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for light in lights:
        kind = "portal" if light.get("cycles_portal") else str(light.get("type") or "unknown")
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def _flip_rect_to_positive_z(rows: list[list[float]]) -> list[list[float]]:
    """USD and Blender emit along local -Z. Mitsuba's rectangle emits along local +Z."""
    flipped = np.diag([1.0, -1.0, -1.0, 1.0]) @ np.asarray(rows, dtype=np.float64)
    return flipped.tolist()


def _dome_euler_deg(prim) -> list[float]:
    from pxr import UsdGeom

    xform = UsdGeom.Xformable(prim)
    for op in xform.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeRotateXYZ:
            value = op.Get()
            return [float(value[0]), float(value[1]), float(value[2])]
    return [0.0, 0.0, 0.0]


def _color_attr(prim) -> list[float]:
    from pxr import UsdLux

    color = UsdLux.LightAPI(prim).GetColorAttr().Get()
    if color is None:
        return [1.0, 1.0, 1.0]
    return [float(color[0]), float(color[1]), float(color[2])]


def _translation(prim) -> list[float]:
    from pxr import UsdGeom

    value = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()
    return [float(value[0]), float(value[1]), float(value[2])]


def _rect_record(prim) -> dict:
    from pxr import UsdGeom, UsdLux

    intensity = float(UsdLux.LightAPI(prim).GetIntensityAttr().Get() or 0.0)
    color = _color_attr(prim)
    width = float(UsdLux.RectLight(prim).GetWidthAttr().Get() or 1.0)
    height = float(UsdLux.RectLight(prim).GetHeightAttr().Get() or 1.0)
    rows = _rows(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
    area = abs(width * height) * float(np.linalg.norm(rows[0][:3])) * float(np.linalg.norm(rows[1][:3]))
    power = intensity * math.pi
    radiance = area_radiance_from_watts(power, area) if area > 0.0 else 0.0
    portal = prim.GetAttribute("sensor_sim:cycles_portal").Get() is True
    local_z = np.asarray(rows[2][:3], dtype=np.float64)
    length = float(np.linalg.norm(local_z))
    emit = [0.0, 0.0, 0.0] if length == 0.0 else (-local_z / length).tolist()
    return {
        "id": prim.GetName(),
        "type": "area",
        "included": (not portal) and area > 0.0 and power > 0.0,
        "reason": "cycles_portal" if portal else ("" if area > 0.0 else "area"),
        "cycles_portal": portal,
        "color": color,
        "power_w": power,
        "usd_intensity": intensity,
        "area_m2": area,
        "width": width,
        "height": height,
        "matrix": _flip_rect_to_positive_z(rows),
        "radiance": [channel * radiance for channel in color],
        "origin_m": [float(rows[3][index]) for index in range(3)],
        "emit_direction_world": emit,
        "conversion": "portal_excluded_power_is_intensity_times_pi" if portal else "lambertian_power_over_area_pi",
        "polarization": "unpolarized",
    }


def _sphere_record(prim) -> dict:
    from pxr import UsdLux

    intensity = float(UsdLux.LightAPI(prim).GetIntensityAttr().Get() or 0.0)
    radius = float(UsdLux.SphereLight(prim).GetRadiusAttr().Get() or 0.0)
    power = intensity * math.pi
    record = classify_point_emitter(power, radius, _translation(prim))
    record["id"] = prim.GetName()
    record["color"] = _color_attr(prim)
    record["usd_intensity"] = intensity
    record["power_source"] = "usd_intensity_times_pi"
    return record


def _dome_record(prim, bundle: Path) -> dict:
    from pxr import UsdLux

    asset = UsdLux.DomeLight(prim).GetTextureFileAttr().Get()
    raw = "" if asset is None else str(asset.path if hasattr(asset, "path") else asset)
    if "color_204204204" in raw:
        raise UsdMitsubaError(f"reason=gray_dome path={raw}")
    if not raw:
        raise UsdMitsubaError("reason=dome_texture_missing")
    path = Path(raw)
    if not path.is_absolute():
        path = bundle / raw
    if not path.is_file():
        raise UsdMitsubaError(f"reason=missing_texture path={raw}")
    try:
        filename = path.resolve().relative_to(bundle.resolve()).as_posix()
    except ValueError as exc:
        raise UsdMitsubaError(f"reason=texture_outside_bundle path={path}") from exc
    intensity = float(UsdLux.LightAPI(prim).GetIntensityAttr().Get() or 0.0)
    return {
        "type": "envmap",
        "filename": filename,
        "scale": intensity,
        "color": _color_attr(prim),
        "usd_euler_deg": _dome_euler_deg(prim),
        "mitsuba_to_world": BLENDER_ENVIRONMENT_TO_MITSUBA,
        "conversion": "blender_environment_texture_rotation_0",
        "polarization": "unpolarized",
        "reason": "",
    }


def lights_from_stage(stage, bundle: Path) -> tuple[list[dict] | None, dict | None]:
    """Sphere, rect, and dome lights authored on the stage.

    Returns ``(None, None)`` when the stage has none of those lights, so a
    bundle that still carries a Blender sidecar keeps that sidecar. A rect
    marked ``sensor_sim:cycles_portal`` stays in the list and is not an emitter.
    """
    bundle = Path(bundle)
    lights: list[dict] = []
    environment = None
    found = False
    for prim in stage.Traverse():
        kind = prim.GetTypeName()
        if kind == "DomeLight":
            found = True
            environment = _dome_record(prim, bundle)
        elif kind == "SphereLight":
            found = True
            lights.append(_sphere_record(prim))
        elif kind == "RectLight":
            found = True
            lights.append(_rect_record(prim))
    if not found:
        return None, None
    return lights, environment


def _emitter(light: dict) -> dict:
    color = light.get("color") or [1.0, 1.0, 1.0]
    if light["type"] == "point":
        return {"type": "point", "position": light["position"], "intensity": {"type": "rgb", "value": [float(channel) * float(light["intensity"]) for channel in color]}}
    if light["type"] == "sphere":
        return {"type": "sphere", "center": light["position"], "radius": float(light["radius_m"]), "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [float(channel) * float(light["radiance"]) for channel in color]}}}
    if light["type"] == "directional":
        return {"type": "directional", "direction": light["direction"], "irradiance": {"type": "rgb", "value": [float(channel) * float(light["irradiance"]) for channel in color]}}
    import mitsuba as mi

    return {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f(np.asarray(usd_matrix_to_mitsuba(light["matrix"]), dtype=np.float64)),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": light["radiance"]}},
    }


def _mapping_row(prototype: dict, instance: dict, geometry: Path, index: int | None = None) -> dict:
    transform = instance["matrices"][index] if index is not None else instance.get("world_transform")
    return {
        "source_usd_mesh_id": prototype.get("usd_path"),
        "prototype_id": prototype["id"],
        "ply": str(geometry / f"proto_{prototype['id']}.ply"),
        "material_id": prototype.get("material_id"),
        "instance_id": instance["id"] if index is None else f"{instance['id']}_{index}",
        "local_bounds": prototype.get("local_bounds"),
        "world_bounds": world_bounds(prototype["local_bounds"], transform) if transform else None,
        "world_transform": transform,
    }


def adapt(bundle: Path, mitsuba_dir: Path, *, manifest: dict | None = None, variant: str = "scalar_spectral_polarized", recorded_unbound: set[str] | None = None) -> dict:
    """Write PLY prototypes and a Mitsuba scene dict. Packed meshes are not available."""
    bundle = Path(bundle)
    mitsuba_dir = Path(mitsuba_dir)
    geometry = mitsuba_dir / "geometry"
    geometry.mkdir(parents=True, exist_ok=True)
    if manifest is None:
        manifest = json.loads((bundle / "room_scene_manifest.json").read_text(encoding="utf-8"))
    geometry_cache = manifest.pop("_geometry", None)
    if geometry_cache:
        pairs = zip(manifest["geometry_prototypes"], geometry_cache, strict=True)
    else:
        from pxr import Usd

        stage = Usd.Stage.Open(str(bundle / "scene.usdc"))
        extracted = {item["id"]: item for item in read_stage_geometry(stage, bundle)["prototypes"]}
        pairs = ((prototype, extracted[prototype["id"]]) for prototype in manifest["geometry_prototypes"])
    geometry_warnings = []
    for prototype, payload in pairs:
        points = payload["points"]
        faces = payload["faces"]
        normals = payload["normals"]
        faces, normals = _flip_if_mirrored(points, faces, normals, prototype["prototype_local_transform"])
        if len(normals) != len(points) or float(np.linalg.norm(np.asarray(normals, dtype=np.float64), axis=1).min()) < 1e-8:
            normals = _geometric_normals(points, faces)
            geometry_warnings.append({"id": prototype["id"], "warning": "normals_recomputed_because_authored_normals_were_zero"})
        lengths = np.linalg.norm(np.asarray(normals, dtype=np.float64), axis=1)
        if (lengths < 1e-8).any():
            normals = np.asarray(normals, dtype=np.float64).copy()
            normals[lengths < 1e-8] = np.array([0.0, 0.0, 1.0])
            geometry_warnings.append({"id": prototype["id"], "warning": "unreferenced_or_degenerate_vertices_given_unit_normal", "count": int((lengths < 1e-8).sum())})
        material = next((item for item in manifest["materials"] if item["id"] == prototype.get("material_id")), {})
        textured = bool(material.get("albedo_texture") or material.get("normal"))
        geometry_warnings.extend(validate_mesh_arrays(points, faces, normals, payload["uvs"], textured=textured, prototype_id=prototype["id"]))
        write_triangle_ply(geometry / f"proto_{prototype['id']}.ply", points, faces, payload["uvs"], normals)
    allowed_unbound = recorded_unbound or set()
    failures = [item for item in material_conversion_failures(manifest["materials"]) if item["id"] not in allowed_unbound]
    if failures:
        raise UsdMitsubaError("reason=material_fallback " + ",".join(f"{item['id']}:{item['reason']}" for item in failures))
    scene = build_scene_dict(manifest, bundle, geometry, variant=variant, recorded_unbound=allowed_unbound)
    mapping = []
    prototypes_by_id = {item["id"]: item for item in manifest["geometry_prototypes"]}
    for instance in manifest["instances"]:
        if instance.get("kind") == "point_instancer":
            for index, proto_index in enumerate(instance.get("proto_indices") or []):
                prototype = prototypes_by_id[instance["prototypes"][int(proto_index)]]
                mapping.append(_mapping_row(prototype, instance, geometry, index=index))
            continue
        mapping.append(_mapping_row(prototypes_by_id[instance["prototype_id"]], instance, geometry))
    report = {
        "adapter": "usd_to_mitsuba",
        "mitsuba_packed": "unavailable_plugin_not_in_mitsuba_3_9_1",
        "mesh_write_api": "write_ply",
        "matrix_convention": MATRIX_CONVENTION,
        "schema": SCHEMA,
        "prototypes": len(manifest["geometry_prototypes"]),
        "instances": len(manifest["instances"]),
        "ply": sorted(path.name for path in geometry.glob("*.ply")),
        "mapping": mapping,
        "geometry_warnings": geometry_warnings,
        "polarization": [{"id": item["id"], "class": item.get("polarization_class"), "fallback_reason": item.get("fallback_reason", ""), "warnings": item.get("warnings", []), "spectral_source": item.get("spectral_source", "")} for item in manifest["materials"]],
        "camera_lighting": {
            "camera": camera_report(manifest["cameras"][0]),
            "lights": manifest["lights"],
            "environment": manifest.get("environment"),
        },
        "emitters": "unpolarized",
        "point_instancer_on_this_stage": any(item.get("kind") == "point_instancer" for item in manifest["instances"]),
        "light_counts": _light_counts(manifest["lights"]),
        "portals_excluded": sum(1 for light in manifest["lights"] if light.get("cycles_portal") and not light.get("included", True)),
        "dome": {"filename": (manifest.get("environment") or {}).get("filename"), "scale": (manifest.get("environment") or {}).get("scale"), "usd_euler_deg": (manifest.get("environment") or {}).get("usd_euler_deg")},
        "subset_splits": [{"id": item["id"], "usd_path": item.get("usd_path"), "material_id": item.get("material_id"), "material_subsets": item.get("material_subsets")} for item in manifest["geometry_prototypes"] if item.get("material_subsets")],
        "material_fallbacks": material_conversion_failures(manifest["materials"]),
    }
    (mitsuba_dir / "reports").mkdir(parents=True, exist_ok=True)
    (mitsuba_dir / "reports" / "adapter_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return scene
