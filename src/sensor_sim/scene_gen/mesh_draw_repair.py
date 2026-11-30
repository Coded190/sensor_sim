"""Two mesh edits used to find which property RTX is dropping.

Each edit is applied to named meshes on a stage copy. Opacity and authored
material inputs are left unchanged.
"""

from __future__ import annotations

import numpy as np
from pxr import Gf, Usd, UsdGeom


def _targets(stage: Usd.Stage, names: set[str]):
    for prim in stage.Traverse():
        if prim.GetTypeName() == "Mesh" and prim.GetName() in names:
            yield prim


def drop_geom_subsets(stage: Usd.Stage, names: set[str]) -> int:
    removed = 0
    for prim in list(_targets(stage, names)):
        for subset in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(prim)):
            stage.RemovePrim(subset.GetPrim().GetPath())
            removed += 1
    return removed


def replace_with_vertex_normals(stage: Usd.Stage, names: set[str]) -> int:
    changed = 0
    for prim in _targets(stage, names):
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
        normals = np.zeros_like(points)
        corners = points[faces]
        face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        np.add.at(normals, faces[:, 0], face_normals)
        np.add.at(normals, faces[:, 1], face_normals)
        np.add.at(normals, faces[:, 2], face_normals)
        length = np.linalg.norm(normals, axis=1)
        normals[length > 1e-8] /= length[length > 1e-8, None]
        normals[length <= 1e-8] = (0.0, 0.0, 1.0)
        mesh.CreateNormalsAttr([Gf.Vec3f(*value) for value in normals])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        changed += 1
    return changed


def restore_material_subsets(stage: Usd.Stage, mesh_name: str, slot_names: tuple[str, ...], face_slots: np.ndarray) -> dict:
    """Bind one GeomSubset per slot. face_slots is the triangulated material index."""
    from pxr import UsdShade

    prim = next(_targets(stage, {mesh_name}))
    mesh = UsdGeom.Mesh(prim)
    if UsdGeom.Subset.GetAllGeomSubsets(mesh):
        raise RuntimeError(f"{mesh_name} already has subsets")
    faces = len(mesh.GetFaceVertexCountsAttr().Get())
    if len(face_slots) != faces:
        raise RuntimeError(f"{mesh_name} face count {faces} != {len(face_slots)}")
    counts = {}
    for slot, name in enumerate(slot_names):
        face_ids = [int(value) for value in np.nonzero(face_slots == slot)[0]]
        subset = UsdGeom.Subset.CreateGeomSubset(
            mesh,
            name,
            UsdGeom.Tokens.face,
            face_ids,
            "materialBind",
            UsdGeom.Tokens.nonOverlapping,
        )
        material = UsdShade.Material(stage.GetPrimAtPath(f"/World/_materials/{name}"))
        if not material.GetPrim().IsValid():
            raise RuntimeError(f"missing material {name}")
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
        UsdShade.MaterialBindingAPI(subset.GetPrim()).Bind(material)
        counts[name] = len(face_ids)
    valid, reason = UsdGeom.Subset.ValidateFamily(UsdGeom.Imageable(prim), UsdGeom.Tokens.face, "materialBind")
    if not valid:
        raise RuntimeError(reason)
    return counts


def detach_subset_as_mesh(stage: Usd.Stage, mesh_name: str, subset_name: str, mesh_suffix: str = "_glass") -> str:
    """Move one subset's faces onto a sibling mesh with that subset's material.

    RTX drops every fragment of a mesh when one materialBind subset has
    opacity 0. The sibling keeps that material, including opacity 0, and the
    remaining subsets stay on the original mesh.
    """
    from pxr import Gf, UsdGeom, UsdShade, Vt

    prim = next(_targets(stage, {mesh_name}))
    mesh = UsdGeom.Mesh(prim)
    chosen = None
    for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        if subset.GetPrim().GetName() == subset_name:
            chosen = subset
    if chosen is None:
        raise RuntimeError(f"{subset_name} not on {mesh_name}")
    binding = UsdShade.MaterialBindingAPI(chosen.GetPrim()).GetDirectBinding()
    material = binding.GetMaterial() if binding else None
    if not material:
        raise RuntimeError(f"{subset_name} has no material")
    face_ids = np.asarray(chosen.GetIndicesAttr().Get(), dtype=np.int64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    if not np.all(counts == 3):
        raise RuntimeError(f"{mesh_name} is not all triangles")
    keep = np.ones(len(counts), dtype=bool)
    keep[face_ids] = False
    corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)

    def _corners(mask: np.ndarray) -> np.ndarray:
        return corners[np.repeat(mask, 3)]

    def _face_varying(values, mask: np.ndarray):
        array = np.asarray(values)
        return array[np.repeat(mask, 3)]

    def _vec3(rows) -> Vt.Vec3fArray:
        return Vt.Vec3fArray([Gf.Vec3f(float(row[0]), float(row[1]), float(row[2])) for row in rows])

    glass_corners = _corners(~keep)
    used = np.unique(glass_corners)
    point_remap = np.full(len(points), -1, dtype=np.int64)
    point_remap[used] = np.arange(len(used))
    new_path = prim.GetParent().GetPath().AppendChild(f"{mesh_name}{mesh_suffix}")
    sibling = UsdGeom.Mesh.Define(stage, new_path)
    sibling.CreatePointsAttr(_vec3(points[used]))
    sibling.CreateFaceVertexCountsAttr(Vt.IntArray([3] * int((~keep).sum())))
    sibling.CreateFaceVertexIndicesAttr(Vt.IntArray(point_remap[glass_corners].tolist()))
    sibling.CreateDoubleSidedAttr(bool(mesh.GetDoubleSidedAttr().Get()))
    sibling.CreateOrientationAttr(mesh.GetOrientationAttr().Get())
    sibling.CreateSubdivisionSchemeAttr(mesh.GetSubdivisionSchemeAttr().Get() or UsdGeom.Tokens.none)
    normals = mesh.GetNormalsAttr().Get()
    if normals:
        sibling.CreateNormalsAttr(_vec3(_face_varying(normals, ~keep)))
        sibling.SetNormalsInterpolation(mesh.GetNormalsInterpolation())
    for name in ("primvars:st", "primvars:uv_map", "primvars:sharp_face"):
        attr = prim.GetAttribute(name)
        values = attr.Get() if attr else None
        if not values:
            continue
        primvar = UsdGeom.Primvar(attr)
        if primvar.GetInterpolation() == UsdGeom.Tokens.faceVarying:
            taken = _face_varying(values, ~keep)
        elif primvar.GetInterpolation() == UsdGeom.Tokens.uniform:
            taken = np.asarray(values)[~keep]
        else:
            continue
        created = sibling.GetPrim().CreateAttribute(name, attr.GetTypeName())
        created.Set(taken.tolist())
        UsdGeom.Primvar(created).SetInterpolation(primvar.GetInterpolation())
    UsdShade.MaterialBindingAPI.Apply(sibling.GetPrim())
    UsdShade.MaterialBindingAPI(sibling.GetPrim()).Bind(material)

    remap = np.full(len(counts), -1, dtype=np.int64)
    remap[np.nonzero(keep)[0]] = np.arange(int(keep.sum()))
    body_corners = _corners(keep)
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * int(keep.sum())))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(body_corners.tolist()))
    if normals:
        mesh.GetNormalsAttr().Set(_vec3(_face_varying(normals, keep)))
    for name in ("primvars:st", "primvars:uv_map", "primvars:sharp_face"):
        attr = prim.GetAttribute(name)
        values = attr.Get() if attr else None
        if not values:
            continue
        primvar = UsdGeom.Primvar(attr)
        if primvar.GetInterpolation() == UsdGeom.Tokens.faceVarying:
            attr.Set(_face_varying(values, keep).tolist())
        elif primvar.GetInterpolation() == UsdGeom.Tokens.uniform:
            attr.Set(np.asarray(values)[keep].tolist())
    stage.RemovePrim(chosen.GetPrim().GetPath())
    for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        old = np.asarray(subset.GetIndicesAttr().Get(), dtype=np.int64)
        subset.GetIndicesAttr().Set(Vt.IntArray(remap[old].tolist()))
    valid, reason = UsdGeom.Subset.ValidateFamily(UsdGeom.Imageable(prim), UsdGeom.Tokens.face, "materialBind")
    if not valid:
        raise RuntimeError(reason)
    return str(new_path)
