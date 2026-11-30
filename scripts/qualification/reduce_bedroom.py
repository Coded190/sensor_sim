"""Rebuild the reduced Bedroom stage on the CPU.

The 2.6 GB official USDC is opened with OpenUSD on the CPU. It is not sent to
the GPU. Vertices stay in world space and the instance transform is identity,
which is recorded on the stage. Source UVs are copied when they match the
points. Otherwise a non-zero box projection is generated and named. Bake PNGs
are bound only when the source material names that file.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

from sensor_sim.scene_gen.light_units import point_intensity_from_watts
from sensor_sim.scene_gen.usd_to_mitsuba import _triangulate, write_triangle_ply

ROOT = Path("/home/cmoore/sensor_sim/dataset/qualification/pipeline_section_snapshots/room_import/Bedroom_full_43")
SOURCE = ROOT / "work/official/export_scene.blend/export_scene.usdc"
KEEP = ("wall", "floor", "ceiling", "door", "window", "bed", "wardrobe", "closet", "desk", "shelf", "dresser")
SKIP = ("trinket", "plant", "book", "clutter", "nature")


def _keep(name: str) -> bool:
    text = name.lower()
    if any(token in text for token in SKIP):
        return False
    return any(token in text for token in KEEP)


def _stable_id(name: str) -> str:
    return hashlib.sha256(f"Bedroom_full_43|{name}".encode("utf-8")).hexdigest()[:16]


def _normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(points)
    for face in faces:
        edge = np.cross(points[face[1]] - points[face[0]], points[face[2]] - points[face[0]])
        length = np.linalg.norm(edge)
        if length > 1e-12:
            edge = edge / length
        normals[face] += edge
    lengths = np.linalg.norm(normals, axis=1)
    normals = np.divide(normals, lengths[:, None], out=np.zeros_like(normals), where=lengths[:, None] > 1e-12)
    normals[lengths <= 1e-12] = np.array([0.0, 0.0, 1.0])
    return normals


def _triangulated_corner_uvs(values: np.ndarray, counts: list[int]) -> np.ndarray | None:
    """UVs for the triangles produced by ``_triangulate``, one triplet per triangle."""
    cursor = 0
    corners = []
    for count in counts:
        polygon = values[cursor : cursor + count]
        cursor += count
        if len(polygon) != count or count < 3:
            return None
        for offset in range(1, count - 1):
            corners.extend((polygon[0, :2], polygon[offset, :2], polygon[offset + 1, :2]))
    if cursor != len(values):
        return None
    return np.asarray(corners, dtype=np.float64)


def _uvs(prim, points: np.ndarray, world_points: np.ndarray, counts: list[int], face_count: int) -> tuple[np.ndarray, str, str]:
    """Return UVs, interpolation, and where they came from. Zeros are not used."""
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if primvar and primvar.GetAttr().Get() is not None:
        values = np.asarray(primvar.GetAttr().Get(), dtype=np.float64)
        interpolation = str(primvar.GetInterpolation())
        if interpolation in {"vertex", "varying"} and len(values) == len(points) and float(np.abs(values[:, :2]).sum()) > 0.0:
            return values[:, :2], "vertex", "source_vertex"
        if interpolation == "faceVarying":
            corners = _triangulated_corner_uvs(values, counts)
            if corners is not None and len(corners) == face_count * 3 and float(np.abs(corners).sum()) > 0.0:
                return corners, "faceVarying", "source_face_varying"
    span = np.ptp(world_points[:, :2], axis=0)
    span[span < 1e-6] = 1.0
    generated = (world_points[:, :2] - world_points[:, :2].min(axis=0)) / span
    return generated, "vertex", "generated_box_because_source_uv_missing"


def _texture_names(prim) -> list[str]:
    binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    material = binding[0] if isinstance(binding, tuple) else binding
    if not material:
        return []
    names = []
    for child in Usd.PrimRange(material.GetPrim()):
        shader = UsdShade.Shader(child)
        if not shader:
            continue
        file_input = shader.GetInput("file")
        if file_input and file_input.Get() is not None:
            names.append(Path(file_input.Get().path).name)
    return names


def _bind_preview(dest_stage, mesh_prim, texture_names: list[str], textures_dir: Path, material_id: str) -> str:
    available = {name: textures_dir / name for name in texture_names if (textures_dir / name).is_file()}
    albedo = next((name for name in available if "albedo" in name), None)
    if albedo is None:
        return ""
    material = UsdShade.Material.Define(dest_stage, f"/World/Materials/{material_id}")
    shader = UsdShade.Shader.Define(dest_stage, f"/World/Materials/{material_id}/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(dest_stage, f"/World/Materials/{material_id}/Albedo")
    reader.CreateIdAttr("UsdUVTexture")
    reader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"textures/{albedo}"))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "rgb")
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh_prim)
    UsdShade.MaterialBindingAPI(mesh_prim).Bind(material)
    for role in ("roughness", "normal", "metallic"):
        match = next((name for name in available if role in name), None)
        if match is None:
            continue
        extra = UsdShade.Shader.Define(dest_stage, f"/World/Materials/{material_id}/{role}")
        extra.CreateIdAttr("UsdUVTexture")
        extra.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f"textures/{match}"))
        channel = "rgb" if role == "normal" else "r"
        target = {"roughness": "roughness", "metallic": "metallic", "normal": "normal"}[role]
        shader.CreateInput(target, Sdf.ValueTypeNames.Float if role != "normal" else Sdf.ValueTypeNames.Normal3f).ConnectToSource(extra.ConnectableAPI(), channel)
    return albedo


def _point_lights(dest, metadata: dict) -> int:
    count = 0
    for light in metadata.get("lights") or []:
        if light.get("blender_type") != "POINT":
            continue
        path = "/World/Lights/" + "".join(character if character.isalnum() or character == "_" else "_" for character in light["id"])
        sphere = UsdLux.SphereLight.Define(dest, path)
        origin = light["origin_m"]
        sphere.AddTranslateOp().Set(Gf.Vec3d(*origin))
        energy = float(light.get("energy") or 0.0)
        sphere.CreateIntensityAttr(point_intensity_from_watts(energy))
        sphere.CreateColorAttr(Gf.Vec3f(*light.get("color") or [1.0, 1.0, 1.0]))
        sphere.CreateRadiusAttr(0.05)
        count += 1
    return count


def main() -> None:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "bundle"
    output.mkdir(parents=True, exist_ok=True)
    textures = output / "textures"
    textures.mkdir(parents=True, exist_ok=True)
    geometry = output / "mitsuba_geometry"
    geometry.mkdir(parents=True, exist_ok=True)
    staging = output / "scene.staging.usdc"
    if staging.exists():
        staging.unlink()
    if (output / "scene.usdc").exists():
        (output / "scene.usdc").unlink()
    stage = Usd.Stage.Open(str(SOURCE))
    dest = Usd.Stage.CreateNew(str(staging))
    UsdGeom.SetStageUpAxis(dest, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(dest, 1.0)
    world = UsdGeom.Xform.Define(dest, "/World")
    dest.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(dest, "/World/Lights")
    UsdGeom.Scope.Define(dest, "/World/Materials")
    cache = UsdGeom.XformCache()
    source_textures = ROOT / "work" / "textures"
    kept, omitted = [], []
    copied_textures: set[str] = set()
    seen_ids: set[str] = set()
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        if not _keep(prim.GetName()):
            omitted.append({"name": prim.GetName(), "reason": "reduced_bedroom_keeps_architecture_and_large_furniture"})
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
        if len(points) < 3:
            omitted.append({"name": prim.GetName(), "reason": "fewer_than_3_vertices"})
            continue
        counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
        indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
        faces = np.asarray(_triangulate(counts, indices), dtype=np.int32)
        if len(faces) == 0:
            omitted.append({"name": prim.GetName(), "reason": "no_triangles"})
            continue
        world_matrix = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float64).T
        homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        world_points = (world_matrix @ homogeneous.T).T[:, :3]
        normals = _normals(world_points, faces)
        uvs, uv_interpolation, uv_source = _uvs(prim, points, world_points, counts, len(faces))
        stable = _stable_id(prim.GetName())
        if stable in seen_ids:
            raise SystemExit(f"reason=stable_id_collision name={prim.GetName()}")
        seen_ids.add(stable)
        safe = "".join(character if character.isalnum() or character == "_" else "_" for character in prim.GetName())
        defined = UsdGeom.Mesh.Define(dest, f"/World/{safe}")
        defined.CreatePointsAttr([Gf.Vec3f(*point) for point in world_points.tolist()])
        defined.CreateFaceVertexCountsAttr([3] * len(faces))
        defined.CreateFaceVertexIndicesAttr([int(index) for face in faces for index in face])
        defined.CreateNormalsAttr([Gf.Vec3f(*normal) for normal in normals.tolist()])
        defined.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        token = UsdGeom.Tokens.faceVarying if uv_interpolation == "faceVarying" else UsdGeom.Tokens.vertex
        primvar = UsdGeom.PrimvarsAPI(defined.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, token)
        primvar.Set([Gf.Vec2f(float(uv[0]), float(uv[1])) for uv in np.asarray(uvs).reshape(-1, 2)])
        ply_uvs = uvs if uv_interpolation == "vertex" else np.zeros((len(world_points), 2))
        if uv_interpolation == "faceVarying":
            from sensor_sim.scene_gen.usd_to_mitsuba import _face_varying_split

            world_points, faces, ply_uvs, normals = _face_varying_split(world_points, faces, uvs, normals)
            defined.CreatePointsAttr([Gf.Vec3f(*point) for point in world_points.tolist()])
            defined.CreateFaceVertexCountsAttr([3] * len(faces))
            defined.CreateFaceVertexIndicesAttr([int(index) for face in faces for index in face])
            defined.CreateNormalsAttr([Gf.Vec3f(*normal) for normal in normals.tolist()])
            primvar.SetInterpolation(UsdGeom.Tokens.vertex)
            primvar.Set([Gf.Vec2f(float(uv[0]), float(uv[1])) for uv in ply_uvs])
        defined.GetPrim().SetCustomDataByKey("stable_id", stable)
        defined.GetPrim().SetCustomDataByKey("vertex_space", "world")
        defined.GetPrim().SetCustomDataByKey("instance_transform", "identity")
        defined.GetPrim().SetCustomDataByKey("uv_source", uv_source)
        names = _texture_names(prim)
        for name in names:
            source_file = source_textures / name
            if source_file.is_file() and name not in copied_textures:
                shutil.copy2(source_file, textures / name)
                copied_textures.add(name)
        albedo = _bind_preview(dest, defined.GetPrim(), names, textures, safe)
        write_triangle_ply(geometry / f"proto_{safe}.ply", world_points, faces, ply_uvs, normals)
        kept.append({"name": prim.GetName(), "stable_id": stable, "vertices": int(len(world_points)), "faces": int(len(faces)), "uv_source": uv_source, "albedo": albedo, "ply": f"proto_{safe}.ply"})
        print(f"event=kept name={prim.GetName()} uv={uv_source} albedo={albedo or 'none'}", flush=True)
    metadata = json.loads((ROOT / "work/source_metadata.json").read_text(encoding="utf-8"))
    point_lights = _point_lights(dest, metadata)
    dest.GetRootLayer().Save()
    final = output / "scene.usdc"
    staging.replace(final)
    previous = json.loads((ROOT / "bundle" / "reduction_report.json").read_text(encoding="utf-8")) if (ROOT / "bundle" / "reduction_report.json").is_file() else {}
    report = {
        "status": "reduced",
        "label": "reduced",
        "vertex_space": "world",
        "instance_transform": "identity",
        "reason_for_world_space": "The reduced stage bakes the USD local-to-world matrix into the points once. Mitsuba must use an identity to_world for these meshes.",
        "source_usd_bytes": SOURCE.stat().st_size,
        "reduced_usd_bytes": final.stat().st_size,
        "kept_mesh_count_before": previous.get("kept_mesh_count"),
        "kept_mesh_count": len(kept),
        "count_change_explanation": "Same keep and skip tokens. A count change means a mesh was dropped for too few vertices or triangles, which is listed in omitted.",
        "omitted_mesh_count": len(omitted),
        "preview_materials_bound": sum(1 for row in kept if row["albedo"]),
        "point_lamps_included": point_lights,
        "diagnostic_distant_light": "absent_real_point_lamps_are_in_the_stage" if point_lights else "not_removed_because_point_lamps_missing",
        "gpu_load": "not_loaded_on_gpu",
        "kept": kept,
        "omitted": omitted,
        "camera": metadata["cameras"][0],
    }
    (output / "reduction_report.json").write_text(json.dumps(report) + "\n", encoding="utf-8")
    print(f"event=bedroom_reduced kept={len(kept)} lights={point_lights} bytes={final.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
