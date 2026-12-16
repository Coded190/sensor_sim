"""Scene source: hand-placed markers in a Blender room layout.

Workflow per room (folder ``<data>/scenes/<room>/``):

1. ``build_setup``  copy ``room.blend`` to ``setup.blend`` with the robot, the T and
   marker empties (``place_t_base``, ``place_t_t``, ``place_t_goal``) at the
   current placement.
2. Move the markers in Blender and save ``setup.blend``.
3. ``read_setup``   read the markers back, fit the arm joints to the posed arm mesh,
   and write ``placement.json`` and ``arm_fit.json``.
4. ``export``       write the scene bundle (manifest + PLY geometry) from ``setup.blend``.
5. ``fit_check``    optional picture of the fitted arm in the room.

Blender runs as a subprocess on the scripts in ``bpy/``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sensor_sim.paths import blender_bin, cache_root, data_root
from sensor_sim.scenes.base import SCENE_SOURCES, SceneSource
from sensor_sim.utils.events import event_line

BPY = Path(__file__).parent / "bpy"


@cache
def _check_blender(binary: Path) -> None:
    if not binary.is_file():
        raise FileNotFoundError(f"Blender not found at {binary}; set SENSOR_SIM_BLENDER")
    version = subprocess.check_output([str(binary), "--version"], text=True).splitlines()[0]
    if version.split()[:2] != ["Blender", "4.5.9"]:
        raise ValueError(f"{binary}: expected Blender 4.5.9, found {version}")


def _blender(*args: str) -> None:
    binary = blender_bin()
    _check_blender(binary)
    # Without the exit code a failed script looks like success, and the caller reads an older run's files.
    subprocess.run([str(binary), "--background", "--python-exit-code", "1", *args], check=True)


def build_setup(scene: str) -> Path:
    """Write ``setup.blend``: ``room.blend`` plus the arm, the T and the marker empties."""
    from sensor_sim.robots.franka.placement import base_matrix
    from sensor_sim.robots.franka.spec import PANDA_URDF, load_panda
    from sensor_sim.scenes.goal_outline import GOAL_OUTLINE_COLOR, goal_outline
    from sensor_sim.scenes.layout import load_obj, tee_local_vertices
    from sensor_sim.scenes.preview_geometry import arm_triangles, t_triangles, write_obj

    folder = data_root() / "scenes" / scene
    room_blend = folder / "room.blend"
    if not room_blend.is_file():
        event_line("place_setup", reason="scene_missing", scene=scene, path=str(room_blend))
        raise FileNotFoundError(f"reason=scene_missing path={room_blend}")
    record = json.loads((folder / "placement.json").read_text(encoding="utf-8"))
    model = load_panda(PANDA_URDF)
    mesh_dir = folder / "layout_mesh"
    base = base_matrix(record["base_position_m"], record["base_yaw_rad"])
    joints = np.asarray(record["joints_rad"], dtype=np.float64)
    goal = np.asarray(record["goal_position_m"], dtype=np.float64)
    # The T starts at the goal yaw. A new room has no T position yet, so its T starts above the goal.
    start = np.asarray(record.get("t_position_m", goal + np.array([0.0, 0.0, 0.01])), dtype=np.float64)
    arm = mesh_dir / "arm.obj"
    tee = mesh_dir / "tee.obj"
    write_obj(arm, arm_triangles(model, joints, base, 0.04, scale=float(record.get("arm_scale", 1.0))))
    write_obj(
        tee,
        t_triangles(start, float(record["goal_yaw_rad"]), scale=float(record.get("t_scale", 1.0))),
    )
    out = folder / "setup.blend"
    manifest = {
        "base": record["base_position_m"],
        "base_yaw": record["base_yaw_rad"],
        "goal": record["goal_position_m"],
        "goal_yaw": record["goal_yaw_rad"],
        "tee": start.tolist(),
        "arm_scale": float(record.get("arm_scale", 1.0)),
        "t_scale": float(record.get("t_scale", 1.0)),
        "arm_obj": arm.name,  # paths are relative to the manifest, so it works in any checkout
        "tee_obj": tee.name,
        "out": f"../{out.name}",
    }
    if "goal_outline_surface_z_m" in record:
        vertices, faces = load_obj(tee)
        local = tee_local_vertices(vertices, manifest["tee"], float(manifest["goal_yaw"]))
        outline = goal_outline(record, {"vertices": local, "faces": faces})
        if outline is not None:
            manifest["goal_outline"] = {
                "vertices": outline["vertices"].tolist(),
                "faces": outline["faces"],
                "color": GOAL_OUTLINE_COLOR,
            }
    manifest_path = mesh_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _blender(str(room_blend), "--python", str(BPY / "place_setup.py"), "--", str(manifest_path))
    return out


def read_setup(scene: str) -> dict:
    """Read the markers from ``setup.blend``, fit the arm joints, update ``placement.json`` and ``arm_fit.json``."""
    from sensor_sim.robots.franka.placement import REACH_M, base_matrix, fit_arm_to_cloud
    from sensor_sim.robots.franka.spec import PANDA_URDF, load_panda
    from sensor_sim.scenes.placement import write_placement

    folder = data_root() / "scenes" / scene
    blend = folder / "setup.blend"
    if not blend.is_file():
        event_line("place_setup_read", reason="setup_missing", scene=scene, path=str(blend))
        raise FileNotFoundError(f"reason=setup_missing path={blend}")
    dumped = folder / "layout_mesh" / "empties.json"
    dumped.parent.mkdir(parents=True, exist_ok=True)
    _blender(str(blend), "--python", str(BPY / "read_markers.py"), "--", str(dumped))
    empties = json.loads(dumped.read_text(encoding="utf-8"))
    cloud = np.load(dumped.with_suffix(".npz"))["vertices"]
    path = folder / "placement.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    _apply(record, empties, load_panda(PANDA_URDF), cloud, base_matrix, fit_arm_to_cloud, REACH_M)
    # Rest the T and the goal on the room surface under them; xy and yaw stay as authored.
    from sensor_sim.scenes.support import snap_placement

    record = snap_placement(scene, record)
    (folder / "arm_fit.json").write_text(
        json.dumps(
            {
                "scene": scene,
                "gripper_fit_m": record.get("gripper_fit_m"),
                "arm_fit_median_m": record.get("arm_fit_median_m"),
                "passed": int(float(record.get("gripper_fit_m", 1.0)) <= 0.02),
                "joints_source": record.get("joints_source"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_placement(scene, record)
    event_line(
        "place_setup_apply",
        scene=scene,
        base=record["base_position_m"],
        goal=record["goal_position_m"],
        arm_scale=record["arm_scale"],
        t_scale=record["t_scale"],
        status=record["status"],
        reason=record.get("reason", ""),
    )
    return record


def _apply(record: dict, empties: dict, model, cloud: np.ndarray, base_matrix, fit_arm_to_cloud, reach_m) -> None:
    """Base and markers come from the blend. Joints are fit to ``place_t_base``, not to the goal."""
    base = empties["place_t_base"]
    goal = empties["place_t_goal"]
    tee = empties["place_t_t"]
    record["base_position_m"] = base["location"]
    record["base_yaw_rad"] = float(base["yaw"])
    record["goal_position_m"] = goal["location"]
    record["goal_yaw_rad"] = float(goal["yaw"])
    record["arm_scale"] = float(base["scale"][0])
    record["t_scale"] = float(tee["scale"][0])
    record["t_position_m"] = tee["location"]
    distance = float(np.linalg.norm(np.asarray(goal["location"][:2]) - np.asarray(base["location"][:2])))
    record["distance_m"] = distance
    pose = base_matrix(base["location"], float(base["yaw"]))
    fitted = fit_arm_to_cloud(model, cloud, pose, initial=record.get("joints_rad"))
    record["joints_rad"] = fitted["joints"].tolist()
    record["gripper_m"] = fitted["finger_m"]
    record["joints_source"] = "fit_place_t_base"
    record["arm_fit_median_m"] = fitted["median_m"]
    record["gripper_fit_m"] = fitted["gripper_m"]
    if distance > reach_m:
        record["status"] = "unset"
        record["reason"] = "unreachable"
        return
    if fitted["gripper_m"] > 0.02 or fitted["median_m"] > 0.02:
        record["status"] = "unset"
        record["reason"] = "arm_fit_rejected"
        return
    record["status"] = "measured_from_setup_blend"
    record["reason"] = ""


def _extract(blend: Path, cache_dir: Path) -> Path:
    """Always rebake external assets. Commit only complete, content-addressed extractions."""
    from sensor_sim.scenes.versions import digest, fingerprint, writer

    source = digest(blend)
    with writer(cache_dir), TemporaryDirectory(dir=cache_dir) as tmp:
        stage = Path(tmp) / "assets"
        stage.mkdir()
        _blender("--python", str(BPY / "export_bundle.py"), "--", str(blend), str(stage))
        if digest(blend) != source:
            raise ValueError("blend changed during extraction")
        for item in json.loads((stage / "extracted.json").read_text())["meshes"]:
            for field in ("vertices", "normals", "faces", *(("uv", "image") if item["role"] == "room" else ())):
                array = np.load(stage / f"{item['id']}_{field}.npy")
                if not array.size or not np.isfinite(array).all():
                    raise ValueError(f"invalid {field} in {item['name']}")
        key = fingerprint(stage)
        dest = cache_dir / key
        if not dest.exists():
            stage.rename(dest)
        if fingerprint(dest) != key:
            raise ValueError(f"cache mismatch {dest}")
        return dest


def _assemble(extracted: Path, root: Path, scene: str) -> Path:
    from sensor_sim.scenes.bundle import write_bundle, write_colors
    from sensor_sim.scenes.versions import digest

    payload = json.loads((extracted / "extracted.json").read_text(encoding="utf-8"))
    meshes, normals, uvs, images, glass, transforms, names = {}, {}, {}, {}, {}, {}, {}
    for item in payload["meshes"]:
        key = item["id"]
        if key in names:
            raise ValueError(f"duplicate instance {key}")
        names[key] = item["name"]
        normal = np.load(extracted / f"{key}_normals.npy")
        vertices = np.load(extracted / f"{key}_vertices.npy")
        faces = np.load(extracted / f"{key}_faces.npy")
        if item.get("transform") is not None:
            # Recover local coordinates from Blender's world-space bake. USD uses row vectors.
            matrix = np.asarray(item["transform"])
            linear = matrix[:3, :3]
            vertices = (vertices - matrix[:3, 3]) @ np.linalg.inv(linear).T
            normal = normal @ linear
            if np.linalg.det(linear) < 0:
                faces = faces[:, ::-1]
            transforms[key] = matrix.T.tolist()
        normals[key] = normal
        meshes[key] = (vertices, faces, item["role"])
        if item["role"] == "room":
            uvs[key] = np.load(extracted / f"{key}_uv.npy") * [1.0, -1.0] + [0.0, 1.0]
            images[key] = np.load(extracted / f"{key}_image.npy")
            if item.get("glass"):
                glass[key] = item["glass"]
    path = write_bundle(root, scene, meshes, normals, uvs)
    write_colors(root, scene, images, glass)
    manifest = json.loads(path.read_text())
    unique = {}
    for proto, instance in zip(manifest["geometry_prototypes"], manifest["instances"], strict=True):
        key = instance["id"]
        instance["source_object"] = proto["source_object"] = names[key]
        if key in transforms:
            instance["world_transform"] = instance["local_transform"] = transforms[key]
        ply = path.parent / "geometry" / f"proto_{key}.ply"
        proto["mesh_hash"] = digest(ply)
        identity = (instance["dynamic_role"], proto["mesh_hash"])
        if identity in unique:
            instance["prototype_id"] = unique[identity]["id"]
            ply.unlink()
        else:
            unique[identity] = proto
    manifest["geometry_prototypes"] = list(unique.values())
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return path.parent


def _publish_room(room: Path, extracted: Path) -> Path:
    from sensor_sim.scenes.bundle import bundle_meshes
    from sensor_sim.scenes.layout import load_setup_tee
    from sensor_sim.scenes.support import RoomRaycaster, snap_to_support
    from sensor_sim.scenes.versions import activate, fingerprint, validate_room, writer

    scene = room.name
    versions = room / ".versions"
    versions.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=versions) as tmp:
        root = Path(tmp)
        stage = root / "scenes" / scene
        _assemble(extracted, root, scene)
        for name in ("materials.json", "lighting.json", "lighting_colors.json", "arm_fit.json"):
            if (room / name).is_file():
                shutil.copyfile(room / name, stage / name)
        if (room / "layout_mesh").exists():
            shutil.copytree(room / "layout_mesh", stage / "layout_mesh")
        if (room / "placement.json").is_file():
            original = json.loads((room / "placement.json").read_text())
            tee = load_setup_tee(root, scene)
            snapped = snap_to_support(original, RoomRaycaster(bundle_meshes(root, scene)), tee["vertices"])
            changes = {
                k: {"old": original.get("support_snap", {}).get(k, {}).get("mesh"), "new": v["mesh"]}
                for k, v in snapped["support_snap"].items()
            }
            (stage / "support-migration.json").write_text(json.dumps(changes, indent=2))
            (stage / "placement.json").write_text(json.dumps(snapped, indent=2, allow_nan=False))
        validate_room(root, scene)
        key = fingerprint(stage)
        with writer(versions):
            if not (versions / key).exists():
                stage.rename(versions / key)
        return activate(room, key) / "bundle"


def export_bundle(scene: str) -> Path:
    """Publish a new snapshot without modifying current readers or the authoring files."""
    from sensor_sim.sensors.mitsuba.build import require_reuse_graph

    room = data_root() / "scenes" / scene
    blend = room / "setup.blend"
    if not blend.is_file():
        blend = room / "room.blend"
    if not blend.is_file():
        raise FileNotFoundError(f"reason=scene_bundle_missing path={blend}")
    require_reuse_graph()
    extracted = _extract(blend, cache_root() / "blender_extract" / scene)
    path = _publish_room(room, extracted)
    event_line("bundle_ready", scene=scene, path=str(path))
    return path


def fit_check(scene: str, out_dir: Path) -> Path:
    """Render the fitted arm in ``setup.blend`` (camera framed for kitchen1). Returns the PNG path."""
    from sensor_sim.robots.franka.control import panda_model
    from sensor_sim.robots.franka.placement import base_matrix
    from sensor_sim.scenes.placement import load_placement
    from sensor_sim.scenes.preview_geometry import arm_triangles

    room = load_placement(scene)
    base = base_matrix(room["base_position_m"], float(room["base_yaw_rad"]))
    joints = np.asarray(room["joints_rad"], dtype=np.float64)
    out_dir.mkdir(parents=True, exist_ok=True)
    obj = out_dir / f"fitted_arm_{scene}.obj"
    triangles = arm_triangles(panda_model(), joints, base, float(room.get("gripper_m", 0.0)))
    lines = [f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in triangles]
    lines += [f"f {i + 1} {i + 2} {i + 3}" for i in range(0, len(triangles), 3)]
    obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    prefix = out_dir / f"fit_check_{scene}"
    _blender(
        str(data_root() / "scenes" / scene / "setup.blend"),
        "--python",
        str(BPY / "fit_check.py"),
        "--",
        str(obj),
        str(prefix),
    )
    png = prefix.with_suffix(".png")
    event_line("fit_check_png", scene=scene, path=str(png), gripper_fit_m=room.get("gripper_fit_m"))
    return png


@SCENE_SOURCES.register("blender_layout")
class BlenderLayout(SceneSource):
    name = "blender_layout"

    def build(self, scene: str) -> Path:
        return build_setup(scene)

    def read(self, scene: str) -> None:
        read_setup(scene)

    def fit_check(self, scene: str, out_dir: Path) -> Path:
        return fit_check(scene, out_dir)

    def export(self, scene: str) -> Path:
        return export_bundle(scene)
