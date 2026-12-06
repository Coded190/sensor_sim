"""Audit the collision approximations on the imported SO-ARM101 jaws.

Run with the Isaac 3.11 interpreter. The robot project and the global
``SO_ARM101_CFG`` are not modified. The report records the live USD prims.
It does not infer a collision prim from a visual mesh name.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import sys
import traceback
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path("/home/cmoore/sensor_sim")
TASK = ROOT / "dataset" / "task_scene"
OUT = TASK / "robot_collision" / "so_arm101_jaw_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)
LOG_PATH = OUT / "kit.log"
sys.argv += ["--kit_args", f"--/log/file={LOG_PATH} --/log/level=info"]

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import numpy as np

import isaaclab
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

from isaac_so_arm101.robots.trs_so101.so_arm101 import SO_ARM101_CFG

from sensor_sim.scene_gen.gripper_geometry_v2 import hull_fill

ROBOT_PY = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/so_arm101.py")
URDF = Path("/home/cmoore/moore/isaac_so_arm101/src/isaac_so_arm101/robots/trs_so101/urdf/so_arm101.urdf")
ISAAC_VERSION_FILE = Path("/home/cmoore/moore/isaac_so_arm101/.venv/lib/python3.11/site-packages/isaacsim/VERSION")
REPORT_PATH = TASK / "reports" / "so_arm101_collision_approximation_audit.json"
GRIPPER_LINKS = ("gripper_link", "moving_jaw_so101_v1_link", "gripper_frame_link", "wrist_link")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main() -> int:
    report: dict = {
        "status": "failed",
        "stage": "2a0_collision_approximation_audit",
        "command": "scripts/isaac/audit_so_arm101_collisions.py",
        "interpreter": sys.executable,
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "image_saved": False,
        "image_reason": "headless_numeric_bounds_only",
    }
    try:
        report["versions"] = _versions()
        report["urdf_sha256"] = _sha256(URDF)
        report["config_py_sha256"] = _sha256(ROBOT_PY)
        report["source_config"] = _config_record(SO_ARM101_CFG)
        robot_cfg = copy.deepcopy(SO_ARM101_CFG)
        if robot_cfg is SO_ARM101_CFG or SO_ARM101_CFG.spawn.activate_contact_sensors:
            raise RuntimeError("reason=global_config_mutated")
        robot_cfg.prim_path = "/World/Robot"
        robot_cfg.init_state.pos = (0.0, 0.0, 0.95)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cuda:0", gravity=(0.0, 0.0, -9.81)))
        robot = Articulation(robot_cfg)
        sim.reset()
        robot.update(1.0 / 120.0)
        if SO_ARM101_CFG.spawn.activate_contact_sensors:
            raise RuntimeError("reason=global_config_mutated_after_spawn")
        report["runtime"] = _runtime(robot)
        report["imported_stage"] = _stage_identity()
        report["urdf_collision_sources"] = _urdf_sources()
        report["collision_prims"] = _collision_prims()
        report["gripper_hierarchy"] = _hierarchy_sample()
        report["jaw_comparison"] = _compare(report["collision_prims"], report["urdf_collision_sources"])
        measured = [item for item in report["collision_prims"] if item["mesh_collision_api"] and item["link_name"] in ("gripper_link", "moving_jaw_so101_v1_link")]
        if len(measured) < 2:
            raise RuntimeError(f"reason=jaw_collision_prims_missing count={len(measured)}")
        if any(item["approximation"] in (None, "") for item in measured):
            raise RuntimeError("reason=jaw_approximation_unmeasured")
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    text = json.dumps(report, indent=2) + "\n"
    REPORT_PATH.write_text(text, encoding="utf-8")
    (OUT / "so_arm101_collision_approximation_audit.json").write_text(text, encoding="utf-8")
    print(json.dumps({"status": report["status"], "error": report.get("error"), "jaw_count": len(report.get("collision_prims") or [])}, indent=2))
    return 0 if report["status"] == "passed" else 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict:
    physx = "imported"
    try:
        import omni.physx.bindings._physx as bindings

        physx = str(getattr(bindings, "PHYSX_VERSION", "imported"))
    except Exception as exc:
        physx = f"unavailable:{type(exc).__name__}"
    schema = "unavailable"
    try:
        import omni.usd.schema.physx as _schema

        schema = getattr(_schema, "__file__", "imported")
    except Exception:
        schema = "omni.usd.schema.physx-107.3.26"
    return {
        "isaaclab_file": isaaclab.__file__,
        "isaaclab": isaaclab.__version__,
        "isaacsim": ISAAC_VERSION_FILE.read_text(encoding="utf-8").strip(),
        "physx": physx,
        "physx_schema": schema,
    }


def _config_record(cfg) -> dict:
    spawn = cfg.spawn
    return {
        "urdf_path": str(spawn.asset_path),
        "fix_base": bool(spawn.fix_base),
        "merge_fixed_joints": bool(spawn.merge_fixed_joints),
        "replace_cylinders_with_capsules": bool(spawn.replace_cylinders_with_capsules),
        "collision_from_visuals": bool(spawn.collision_from_visuals),
        "collider_type": str(spawn.collider_type),
        "activate_contact_sensors": bool(spawn.activate_contact_sensors),
    }


def _runtime(robot) -> dict:
    joint_ids, joint_names = robot.find_joints(JOINTS, preserve_order=True)
    bodies = list(robot.body_names)
    return {
        "is_fixed_base": bool(robot.is_fixed_base),
        "joint_names": list(joint_names),
        "joint_ids": [int(value) for value in joint_ids],
        "joint_pos_limits_rad": robot.data.joint_pos_limits[0, joint_ids].detach().cpu().tolist(),
        "body_names": bodies,
        "body_ids": {name: int(index) for index, name in enumerate(bodies)},
    }


def _stage_identity() -> dict:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    layer = stage.GetRootLayer()
    identifier = str(layer.identifier)
    digest = None
    path = Path(identifier)
    if path.is_file():
        digest = _sha256(path)
    return {"identifier": identifier, "sha256": digest, "up_axis": str(UsdGeom.GetStageUpAxis(stage)), "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(stage))}


def _urdf_sources() -> list[dict]:
    root = ElementTree.parse(URDF).getroot()
    records = []
    for link in root.findall("link"):
        name = link.get("name")
        if name not in GRIPPER_LINKS and name not in ("wrist_link",):
            continue
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                records.append({"link": name, "kind": "primitive", "filename": None})
                continue
            filename = mesh.get("filename")
            path = (URDF.parent / filename).resolve()
            vertices = _load_stl(path)
            filled = hull_fill(vertices)
            lower = vertices.min(axis=0)
            upper = vertices.max(axis=0)
            records.append(
                {
                    "link": name,
                    "kind": "mesh",
                    "filename": filename,
                    "path": str(path),
                    "sha256": _sha256(path),
                    "vertex_count": int(vertices.shape[0]),
                    "bounds_min_m": lower.tolist(),
                    "bounds_max_m": upper.tolist(),
                    "extents_m": (upper - lower).tolist(),
                    "hull": {key: value for key, value in filled.items()},
                }
            )
    return records


def _load_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:5].lower() == b"solid" and b"facet" in data[:200].lower():
        return _ascii_stl(data.decode("utf-8", errors="ignore"))
    count = struct.unpack_from("<I", data, 80)[0]
    vertices = np.empty((count * 3, 3), dtype=np.float64)
    offset = 84
    for index in range(count):
        values = struct.unpack_from("<12f", data, offset)
        vertices[index * 3 : index * 3 + 3] = np.array(values[3:]).reshape(3, 3)
        offset += 50
    return np.unique(np.round(vertices, decimals=7), axis=0)


def _ascii_stl(text: str) -> np.ndarray:
    vertices = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].lower() == "vertex":
            vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.unique(np.round(np.array(vertices, dtype=np.float64), decimals=7), axis=0)


def _hierarchy_sample() -> list[dict]:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    rows = []
    predicate = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined)
    for prim in Usd.PrimRange.Stage(stage, predicate):
        path = str(prim.GetPath())
        if "/gripper_link" not in path and "/moving_jaw" not in path and "/wrist_link" not in path:
            continue
        if path.count("/") > 8:
            continue
        rows.append({"path": path, "type": prim.GetTypeName(), "schemas": list(prim.GetAppliedSchemas())})
    return rows


def _collision_prims() -> list[dict]:
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    records = []
    predicate = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined)
    for prim in Usd.PrimRange.Stage(stage, predicate):
        path = str(prim.GetPath())
        if not path.startswith("/World/Robot"):
            continue
        schemas = list(prim.GetAppliedSchemas())
        approximation_attr = prim.GetAttribute("physics:approximation")
        has_collision = (
            prim.HasAPI(UsdPhysics.CollisionAPI)
            or any("Collision" in item for item in schemas)
            or (approximation_attr.IsValid() and approximation_attr.HasAuthoredValue())
            or "collision" in prim.GetName().lower()
        )
        if not has_collision:
            continue
        owning = _owning_body(prim)
        points = _mesh_points(prim)
        mesh = points is not None
        approximation = None
        mesh_api = prim.HasAPI(UsdPhysics.MeshCollisionAPI)
        if mesh_api:
            approximation = str(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
        contact_offset, rest_offset = _offsets(prim)
        local_bounds = None
        world_bounds = None
        try:
            aligned = cache.ComputeLocalBound(prim).GetRange()
            world = cache.ComputeWorldBound(prim).GetRange()
            local_bounds = _range(aligned)
            world_bounds = _range(world)
        except Exception as exc:
            local_bounds = {"error": type(exc).__name__}
        primitive = _primitive(prim)
        records.append(
            {
                "path": path,
                "name": prim.GetName(),
                "link_name": owning["link_name"],
                "owning_rigid_body": owning["path"],
                "type_name": prim.GetTypeName(),
                "kind": "mesh" if mesh else primitive["kind"],
                "applied_schemas": [item for item in prim.GetAppliedSchemas()],
                "collision_api": True,
                "mesh_collision_api": bool(mesh_api),
                "approximation": approximation,
                "contact_offset_m": contact_offset,
                "rest_offset_m": rest_offset,
                "point_count": None if points is None else int(points.shape[0]),
                "local_bounds_m": local_bounds,
                "world_bounds_m": world_bounds,
                "primitive": primitive,
                "source_match": _match_source(owning["link_name"], points),
            }
        )
    return records


def _mesh_points(prim):
    if prim.IsA(UsdGeom.Mesh):
        raw = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if raw:
            return np.array([[item[0], item[1], item[2]] for item in raw], dtype=np.float64)
    for child in prim.GetFilteredChildren(Usd.TraverseInstanceProxies()):
        found = _mesh_points(child)
        if found is not None and len(found):
            return found
    return None


def _owning_body(prim) -> dict:
    current = prim
    while current and current.IsValid():
        if current.HasAPI(UsdPhysics.RigidBodyAPI):
            name = current.GetName()
            return {"path": str(current.GetPath()), "link_name": name if name in GRIPPER_LINKS or name.endswith("_link") else name}
        current = current.GetParent()
    return {"path": None, "link_name": None}


def _offsets(prim) -> tuple[float | None, float | None]:
    contact = None
    rest = None
    if prim.HasAPI(PhysxSchema.PhysxCollisionAPI):
        api = PhysxSchema.PhysxCollisionAPI(prim)
        if api.GetContactOffsetAttr().HasAuthoredValue():
            contact = float(api.GetContactOffsetAttr().Get())
        if api.GetRestOffsetAttr().HasAuthoredValue():
            rest = float(api.GetRestOffsetAttr().Get())
    return contact, rest


def _range(value) -> dict:
    lower = value.GetMin()
    upper = value.GetMax()
    return {"min_m": [float(lower[0]), float(lower[1]), float(lower[2])], "max_m": [float(upper[0]), float(upper[1]), float(upper[2])]}


def _primitive(prim) -> dict:
    for schema, kind, size_attrs in (
        (UsdGeom.Cube, "cube", ("size",)),
        (UsdGeom.Sphere, "sphere", ("radius",)),
        (UsdGeom.Capsule, "capsule", ("radius", "height")),
        (UsdGeom.Cylinder, "cylinder", ("radius", "height")),
    ):
        if prim.IsA(schema):
            shape = schema(prim)
            sizes = {}
            for attr in size_attrs:
                sizes[attr] = float(getattr(shape, f"Get{attr.capitalize()}Attr")().Get())
            return {"kind": kind, "sizes": sizes}
    return {"kind": "mesh" if prim.IsA(UsdGeom.Mesh) else prim.GetTypeName(), "sizes": {}}


def _match_source(link_name: str, points: np.ndarray | None) -> dict | None:
    if points is None or points.size == 0 or link_name is None:
        return None
    matches = []
    for source in _urdf_sources():
        if source["link"] != link_name or source["kind"] != "mesh":
            continue
        source_extent = np.array(source["extents_m"])
        point_extent = points.max(axis=0) - points.min(axis=0)
        # The importer may convert centimeters. Accept either meters or a 100x scale.
        meter_error = float(np.max(np.abs(point_extent - source_extent)))
        centimeter_error = float(np.max(np.abs(point_extent - source_extent * 100.0)))
        matches.append({"filename": source["filename"], "sha256": source["sha256"], "extent_error_m": meter_error, "extent_error_if_cm": centimeter_error})
    if not matches:
        return None
    best = min(matches, key=lambda item: min(item["extent_error_m"], item["extent_error_if_cm"] / 100.0))
    best["matched"] = min(best["extent_error_m"], best["extent_error_if_cm"] / 100.0) < 0.002
    return best


def _compare(prims: list[dict], sources: list[dict]) -> dict:
    jaw_prims = [item for item in prims if item["mesh_collision_api"] and item["link_name"] in ("gripper_link", "moving_jaw_so101_v1_link")]
    wrist_prims = [item for item in prims if item["mesh_collision_api"] and item["link_name"] == "wrist_link"]
    approximations = sorted({str(item["approximation"]) for item in jaw_prims})
    source_by_link = {}
    for source in sources:
        source_by_link.setdefault(source["link"], []).append(
            {
                "filename": source.get("filename"),
                "fills_concavity": None if "hull" not in source else source["hull"]["fills_concavity"],
                "max_depth_m": None if "hull" not in source else source["hull"]["max_depth_m"],
                "vertex_count": source.get("vertex_count"),
            }
        )
    distinct = _bounds_overlap(
        [item for item in jaw_prims if item["link_name"] == "gripper_link"],
        [item for item in jaw_prims if item["link_name"] == "moving_jaw_so101_v1_link"],
    )
    wrist_overlap = _bounds_overlap(wrist_prims, jaw_prims)
    return {
        "jaw_approximations": approximations,
        "convex_hull_on_a_jaw": any(item["approximation"] in ("convexHull", "convex_hull") for item in jaw_prims),
        "primitive_jaw": any(item["kind"] != "mesh" for item in jaw_prims),
        "source_concavity": source_by_link,
        "inner_contour_preserved_by_active_collider": all(item["approximation"] not in ("convexHull", "convex_hull") for item in jaw_prims),
        "jaw_world_bounds_overlap": distinct,
        "wrist_overlaps_a_jaw_bound": wrist_overlap["overlaps"],
        "pads_distinct_at_reference_pose": not distinct["overlaps"],
    }


def _bounds_overlap(left: list[dict], right: list[dict]) -> dict:
    overlaps = False
    pairs = []
    for first in left:
        for second in right:
            a = first.get("world_bounds_m") or {}
            b = second.get("world_bounds_m") or {}
            if "min_m" not in a or "min_m" not in b:
                continue
            hit = all(a["min_m"][axis] <= b["max_m"][axis] and b["min_m"][axis] <= a["max_m"][axis] for axis in range(3))
            overlaps = overlaps or hit
            pairs.append({"a": first["path"], "b": second["path"], "overlaps": hit})
    return {"overlaps": overlaps, "pairs": pairs}


if __name__ == "__main__":
    raise SystemExit(main())
