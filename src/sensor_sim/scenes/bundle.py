"""Scene bundles: the on-disk room format (manifest plus PLY geometry) that every backend reads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.scenes.manifest import MATRIX_CONVENTION, SCHEMA, validate
from sensor_sim.utils.events import event_line

SCENES = ("kitchen1", "diningroom", "ultramodern")


def bundle_dir(root: Path, scene: str) -> Path:
    return Path(root) / "reports/rss_place_t/bundles" / scene


def require_bundle(root: Path, scene: str) -> dict:
    """Load a room manifest. A missing file does not start a proxy train."""
    path = bundle_dir(root, scene) / "room_scene_manifest.json"
    if not path.is_file():
        event_line("scene_bundle_missing", scene=scene, path=str(path))
        raise ClosedLoopError(f"reason=scene_bundle_missing path={path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    try:
        validate(manifest)
    except Exception as exc:
        event_line("scene_bundle_missing", scene=scene, path=str(path), detail=str(exc))
        raise ClosedLoopError(f"reason=scene_bundle_missing path={path}") from exc
    roles = {str(item.get("dynamic_role", "")) for item in manifest.get("instances", [])}
    if not any(role.startswith("panda") for role in roles) or "t" not in roles:
        event_line("scene_bundle_missing", scene=scene, path=str(path), detail="dynamic_ids")
        raise ClosedLoopError(f"reason=scene_bundle_missing path={path}")
    geometry = path.parent / "geometry"
    for prototype in manifest["geometry_prototypes"]:
        ply = geometry / f"proto_{prototype['id']}.ply"
        if not ply.is_file():
            event_line("scene_bundle_missing", scene=scene, path=str(ply))
            raise ClosedLoopError(f"reason=scene_bundle_missing path={ply}")
    return manifest


def abort_if_bundle_missing(root: Path, scene: str, out: Path | None = None) -> None:
    """Refuse to write a metrics file when the Mitsuba bundle is absent."""
    try:
        require_bundle(root, scene)
    except ClosedLoopError as exc:
        if out is not None and Path(out).exists():
            raise ClosedLoopError(f"reason=metrics_written path={out}") from exc
        raise


def _eye() -> list[list[float]]:
    return np.eye(4).tolist()


def write_triangle_ply(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    """Binary PLY with normals and a zero uv, the layout ``write_triangle_ply`` in usd_to_mitsuba uses."""
    from sensor_sim.sensors.mitsuba.scene_dict import write_triangle_ply as _write

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    normals = np.zeros_like(vertices)
    normals[:, 2] = 1.0
    uvs = np.zeros((len(vertices), 2), dtype=np.float64)
    _write(path, vertices, faces, uvs, normals)


def write_bundle(root: Path, scene: str, meshes: dict[str, tuple[np.ndarray, np.ndarray, str]]) -> Path:
    """Write a schema-valid bundle. ``meshes`` maps an id to vertices, faces, and a dynamic role.

    ``dynamic_role`` is ``panda_hand``, another ``panda_*`` name, or ``t``.
    """
    folder = bundle_dir(root, scene)
    geometry = folder / "geometry"
    geometry.mkdir(parents=True, exist_ok=True)
    (folder / "scene.usdc").write_text("#usda 1.0\n", encoding="utf-8")
    prototypes = []
    instances = []
    for mesh_id, (vertices, faces, role) in meshes.items():
        write_triangle_ply(geometry / f"proto_{mesh_id}.ply", vertices, faces)
        points = np.asarray(vertices, dtype=np.float64)
        prototypes.append(
            {
                "id": mesh_id,
                "usd_path": f"/World/{mesh_id}",
                "prototype_local_transform": _eye(),
                "local_bounds": [points.min(axis=0).tolist(), points.max(axis=0).tolist()],
                "mesh_hash": str(points.shape[0]),
                "material_subsets": [],
                "uv_primvar": "st",
                "source_object": mesh_id,
                "material_id": "room",
            }
        )
        instances.append(
            {
                "id": mesh_id,
                "prototype_id": mesh_id,
                "usd_path": f"/World/{mesh_id}",
                "parent_path": "/World",
                "local_transform": _eye(),
                "world_transform": _eye(),
                "visible": True,
                "dynamic_role": role,
            }
        )
    manifest = {
        "schema": SCHEMA,
        "matrix_convention": MATRIX_CONVENTION,
        "scene": scene,
        "stage": {"file": "scene.usdc", "encoding": "usdc", "up_axis": "Z", "meters_per_unit": 1.0},
        "geometry_prototypes": prototypes,
        "instances": instances,
        "materials": [
            {
                "id": "room",
                "polarization_class": "diffuse",
                "albedo": [0.6, 0.6, 0.6],
                "roughness": 0.5,
                "metallic": 0.0,
                "transmission": 0.0,
            }
        ],
        "textures": [],
        "cameras": [
            {
                "camera_model": "PERSP",
                "lens_mm": 35.0,
                "sensor_width_mm": 36.0,
                "sensor_height_mm": 24.0,
                "sensor_fit": "HORIZONTAL",
                "resolution": [512, 512],
                "origin_m": [0.0, -1.5, 1.2],
                "forward": [0.0, 1.0, -0.4],
                "up": [0.0, 0.0, 1.0],
            }
        ],
        "lights": [],
        "environment": {"type": "constant", "radiance": [1.0, 1.0, 1.0]},
    }
    validate(manifest)
    destination = folder / "room_scene_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


def bundle_meshes(root: Path, scene: str) -> list[dict]:
    """Room meshes only. The URDF is the arm and ``tee.obj`` is the dynamic T.

    Marker meshes (``place_t_base``, ``place_t_t``, ``place_t_goal``,
    ``place_t_goal_pose``) and the schema's panda and t stubs stay out.
    """
    manifest = require_bundle(root, scene)
    geometry = bundle_dir(root, scene) / "geometry"
    records = []
    for instance in manifest["instances"]:
        role = str(instance.get("dynamic_role", ""))
        if role.startswith("panda") or role in {"t", "marker"}:
            continue
        mesh_id = instance["prototype_id"]
        ply = geometry / f"proto_{mesh_id}.ply"
        from sensor_sim.utils.mesh_io import read_ply_mesh

        mesh = read_ply_mesh(ply)
        vertices = np.asarray(mesh["vertices"], dtype=np.float64)
        faces = [[int(corner[0]) for corner in face] for face in mesh["corners"]]
        transform = np.asarray(instance["world_transform"], dtype=np.float64)
        homogeneous = np.concatenate([vertices, np.ones((len(vertices), 1))], axis=1)
        world = (transform @ homogeneous.T).T[:, :3]
        records.append({"id": instance["id"], "role": role, "vertices": world, "faces": faces})
    event_line(
        "bundle_meshes", scene=scene, count=len(records), roles=",".join(sorted({item["role"] for item in records}))
    )
    return records
