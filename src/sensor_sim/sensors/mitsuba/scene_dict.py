"""Build a Mitsuba scene dictionary from a scene bundle manifest.

Trimmed from the former USD-to-Mitsuba converter: only the parts that load a
bundle (meshes, materials, lights, camera) are kept.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, cast

import numpy as np

from sensor_sim.scenes.manifest import validate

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


def write_triangle_ply(
    path: Path, vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray, normals: np.ndarray
) -> None:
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
        blob += struct.pack(
            "<8f",
            float(vertex[0]),
            float(vertex[1]),
            float(vertex[2]),
            float(normal[0]),
            float(normal[1]),
            float(normal[2]),
            float(uv[0]),
            float(uv[1]),
        )
    for face in faces:
        blob += struct.pack("<B3i", 3, int(face[0]), int(face[1]), int(face[2]))
    path.write_bytes(blob)


def sanitize_id(name: str) -> str:
    return "".join(character if character.isalnum() or character == "_" else "_" for character in name)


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


def bsdf_dict(material: dict, bundle: Path) -> dict:
    """RGB BSDF for the polarized variant. Depolarizing choices are labeled."""
    kind = material.get("polarization_class") or classify_surface(
        metallic=float(material.get("metallic") or 0.0),
        roughness=float(material.get("roughness") or 0.5),
        transmission=float(material.get("transmission") or 0.0),
    )
    albedo = _bitmap_or_rgb(
        material.get("albedo_texture"), material.get("albedo") or [0.6, 0.6, 0.6], bundle, raw=False
    )
    roughness = float(material.get("roughness") or 0.5)
    if kind == POLARIZATION_CONDUCTOR:
        bsdf = {
            "type": "roughconductor",
            "material": "Al",
            "distribution": "beckmann",
            "alpha": max(roughness, 1e-3) ** 2,
        }
    elif kind == POLARIZATION_DIELECTRIC:
        bsdf = {"type": "dielectric", "int_ior": float(material.get("ior") or 1.5), "ext_ior": 1.0}
    elif kind == POLARIZATION_PLASTIC:
        bsdf = {"type": "pplastic", "diffuse_reflectance": albedo, "alpha": max(roughness, 1e-3) ** 2, "int_ior": 1.5}
    else:
        bsdf = {"type": "diffuse", "reflectance": albedo}
    normal = material.get("normal")
    if normal:
        bsdf = {
            "type": "normalmap",
            "normalmap": {"type": "bitmap", "filename": str((bundle / normal).resolve()), "raw": True},
            "bsdf": bsdf,
        }
    if material.get("two_sided"):
        bsdf = {"type": "twosided", "bsdf": bsdf}
    return bsdf


def _bitmap_or_rgb(relative: str | None, rgb: list[float], bundle: Path, *, raw: bool):
    if not relative:
        return {"type": "rgb", "value": [float(channel) for channel in rgb]}
    path = bundle / relative
    if not path.is_file():
        raise UsdMitsubaError(f"reason=missing_texture path={relative}")
    record: dict[str, Any] = {"type": "bitmap", "filename": str(path.resolve())}
    if raw:
        record["raw"] = True
    return record


def build_scene_dict(
    manifest: dict,
    bundle: Path,
    geometry_dir: Path,
    *,
    variant: str = "scalar_spectral_polarized",
    recorded_unbound: set[str] | None = None,
) -> dict:
    """Mitsuba dictionary. Keys have no periods. Emitters stay outside shape groups."""
    import mitsuba

    mi = cast(Any, mitsuba)  # Variant-specific constructors are installed at runtime.

    mi.set_variant(variant)
    validate(manifest)
    scene = {"type": "scene", "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 8}}}
    camera = manifest["cameras"][0]
    scene["sensor"] = _sensor(camera)
    environment = manifest.get("environment") or {}
    if environment.get("type") == "constant":
        scene["environment"] = {"type": "constant", "radiance": {"type": "rgb", "value": environment["radiance"]}}
    elif environment.get("type") == "envmap" and environment.get("filename"):
        emitter = {
            "type": "envmap",
            "filename": str((bundle / environment["filename"]).resolve()),
            "scale": float(environment.get("scale") or 1.0),
        }
        if environment.get("mitsuba_to_world"):
            emitter["to_world"] = mi.ScalarTransform4f(np.asarray(environment["mitsuba_to_world"], dtype=np.float64))
        scene["environment"] = emitter
    for light in manifest["lights"]:
        if not light.get("included", True):
            continue
        key = sanitize_id(light["id"])
        scene[key] = _emitter(light)
    materials = {item["id"]: item for item in manifest["materials"]}
    written = {}
    for prototype in manifest["geometry_prototypes"]:
        mesh_path = geometry_dir / f"proto_{prototype['id']}.ply"
        if not mesh_path.is_file():
            raise UsdMitsubaError(f"reason=missing_ply path={mesh_path.name}")
        material_id = prototype.get("material_id") or (
            manifest["materials"][0]["id"] if manifest["materials"] else None
        )
        material = materials.get(material_id)
        allowed_unbound = recorded_unbound or set()
        reason = "" if material is None else str(material.get("fallback_reason") or "")
        if material is None or (reason and material_id not in allowed_unbound):
            raise UsdMitsubaError(f"reason={reason or 'no_bound_material'} id={material_id}")
        group = sanitize_id(f"group_{prototype['id']}_{material_id or 'none'}")
        if group not in written:
            mesh = {"type": "ply", "filename": str(mesh_path.resolve()), "bsdf": bsdf_dict(material, bundle)}
            emission = material.get("emissive_color") if material else None
            if emission and any(abs(float(channel)) > 0.0 for channel in emission):
                mesh["emitter"] = {
                    "type": "area",
                    "radiance": {"type": "rgb", "value": [float(channel) for channel in emission]},
                }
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
                key = sanitize_id(f"{instance['id']}_{index}")
                scene[key] = {
                    "type": "instance",
                    "to_world": mi.ScalarTransform4f(
                        np.asarray(usd_matrix_to_mitsuba(instance["matrices"][index]), dtype=np.float64)
                    ),
                    "shapegroup": {"type": "ref", "id": groups[prototype_id]},
                }
            continue
        if instance.get("visible") is False:
            continue
        key = sanitize_id(instance["id"])
        group = groups[instance["prototype_id"]]
        if instance["id"] != instance["prototype_id"]:
            # Keep per-instance colors and material overrides independent.
            from copy import deepcopy

            original = group
            group = f"group_{key}_room"
            scene[group] = deepcopy(scene[original])
        scene[key] = {
            "type": "instance",
            "to_world": mi.ScalarTransform4f(
                np.asarray(usd_matrix_to_mitsuba(instance["world_transform"]), dtype=np.float64)
            ),
            "shapegroup": {"type": "ref", "id": group},
        }
    if any("." in key for key in scene):
        raise UsdMitsubaError("reason=period_in_key")
    return scene


def _sensor(camera: dict) -> dict:
    import mitsuba

    mi = cast(Any, mitsuba)  # Variant-specific constructors are installed at runtime.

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
        "film": {
            "type": "hdrfilm",
            "width": width,
            "height": height,
            "pixel_format": "rgb",
            "rfilter": {"type": "box"},
        },
    }


def _emitter(light: dict) -> dict:
    color = light.get("color") or [1.0, 1.0, 1.0]
    if light["type"] == "point":
        return {
            "type": "point",
            "position": light["position"],
            "intensity": {"type": "rgb", "value": [float(channel) * float(light["intensity"]) for channel in color]},
        }
    if light["type"] == "sphere":
        return {
            "type": "sphere",
            "center": light["position"],
            "radius": float(light["radius_m"]),
            "emitter": {
                "type": "area",
                "radiance": {"type": "rgb", "value": [float(channel) * float(light["radiance"]) for channel in color]},
            },
        }
    if light["type"] == "directional":
        return {
            "type": "directional",
            "direction": light["direction"],
            "irradiance": {"type": "rgb", "value": [float(channel) * float(light["irradiance"]) for channel in color]},
        }
    import mitsuba

    mi = cast(Any, mitsuba)  # Variant-specific constructors are installed at runtime.

    return {
        "type": "rectangle",
        "to_world": mi.ScalarTransform4f(np.asarray(usd_matrix_to_mitsuba(light["matrix"]), dtype=np.float64)),
        "emitter": {"type": "area", "radiance": {"type": "rgb", "value": light["radiance"]}},
    }
