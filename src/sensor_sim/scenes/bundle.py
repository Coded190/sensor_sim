"""Scene bundles: the on-disk room format (manifest plus PLY geometry) that every backend reads."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.scenes.manifest import MATRIX_CONVENTION, SCHEMA, validate
from sensor_sim.utils.events import event_line

COLORS_FILE = "colors.json"
SCENES = ("kitchen1", "diningroom", "ultramodern")


def bundle_dir(root: Path, scene: str) -> Path:
    from sensor_sim.scenes.versions import resolved

    return resolved(Path(root) / "scenes" / scene) / "bundle"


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


def write_triangle_ply(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
) -> None:
    """Binary PLY with one normal and one texture coordinate (zero without ``uvs``) per vertex.

    Without ``normals`` every face gets its own three vertices and its true direction, so it is flat-shaded.
    The renderers shade with these normals: until 2026-12-12 they were all +z, which turned ceilings black.
    """
    from sensor_sim.sensors.mitsuba.scene_dict import write_triangle_ply as _write

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    uvs = np.zeros((len(vertices), 2)) if uvs is None else np.asarray(uvs, dtype=np.float64)
    if normals is None:
        uvs = uvs[faces].reshape(-1, 2)
        corners = vertices[faces]
        normals = np.repeat(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), 3, axis=0)
        vertices = corners.reshape(-1, 3)
        faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float64)
    if normals.shape != vertices.shape:
        raise ValueError(f"reason=normals_shape vertices={vertices.shape} normals={normals.shape}")
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    _write(path, vertices, faces, uvs, normals)


def write_bundle(
    root: Path,
    scene: str,
    meshes: dict[str, tuple[np.ndarray, np.ndarray, str]],
    normals: dict[str, np.ndarray] | None = None,
    uvs: dict[str, np.ndarray] | None = None,
) -> Path:
    """Write a schema-valid bundle. ``meshes`` maps an id to vertices, faces, and a dynamic role.

    ``normals`` maps an id to one shading normal per vertex. A mesh without them is flat-shaded.
    ``uvs`` maps an id to one texture coordinate per vertex, for ``write_colors``.

    ``dynamic_role`` is ``panda_hand``, another ``panda_*`` name, or ``t``.
    """
    folder = Path(root) / "scenes" / scene / "bundle"
    geometry = folder / "geometry"
    geometry.mkdir(parents=True, exist_ok=True)
    for stale in geometry.glob("proto_*.ply"):  # an earlier export may have had more meshes
        stale.unlink()
    (folder / "scene.usdc").write_text("#usda 1.0\n", encoding="utf-8")
    prototypes = []
    instances = []
    for mesh_id, (vertices, faces, role) in meshes.items():
        write_triangle_ply(
            geometry / f"proto_{mesh_id}.ply", vertices, faces, (normals or {}).get(mesh_id), (uvs or {}).get(mesh_id)
        )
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
                "visible": role == "room",  # the arm and T entries are stubs; the loop renders its own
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
                # Room meshes are often open or wound inward; a one-sided surface is black from behind.
                "two_sided": True,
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


def write_colors(root: Path, scene: str, images: dict[str, np.ndarray], glass: dict[str, dict] | None = None) -> Path:
    """Write ``colors.json`` and the textures: the surface colors that ``sensors.room_colors`` turns on.

    ``images`` maps a mesh id to a linear color image, top row first. A 1 x 1 image is one color. The
    manifest keeps its gray material, so a run without the setting renders as before.

    ``glass`` maps a mesh id to ``{"tint": linear RGB per surface, "ior", "solid"}`` and replaces its image.
    """
    from PIL import Image

    folder = Path(root) / "scenes" / scene / "bundle"
    textures = folder / "textures"
    textures.mkdir(exist_ok=True)
    for stale in textures.glob("*.jpg"):
        stale.unlink()
    record = {}
    for mesh_id, image in images.items():
        if glass and mesh_id in glass:
            record[mesh_id] = {"glass": glass[mesh_id]}
            continue
        if image.shape[:2] == (1, 1):
            record[mesh_id] = {"albedo": [round(float(value), 4) for value in image[0, 0]]}
            continue
        linear = np.clip(np.asarray(image, dtype=np.float64), 0.0, 1.0)
        encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        path = textures / f"{mesh_id}.jpg"
        Image.fromarray(np.round(encoded * 255.0).astype(np.uint8)).save(path, quality=90, subsampling=0)
        record[mesh_id] = {"texture": f"textures/{path.name}"}
    destination = folder / COLORS_FILE
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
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
        world = (homogeneous @ transform)[:, :3]
        records.append({"id": instance["id"], "role": role, "vertices": world, "faces": faces})
    event_line(
        "bundle_meshes", scene=scene, count=len(records), roles=",".join(sorted({item["role"] for item in records}))
    )
    return records
