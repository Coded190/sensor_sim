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

import numpy as np

from sensor_sim.paths import blender_bin, cache_root, data_root, scene_root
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
    from sensor_sim.scenes.placement import placement_path
    from sensor_sim.scenes.preview_geometry import arm_triangles, t_triangles, write_obj

    folder = scene_root(scene)
    room_blend = folder / "room.blend"
    if not room_blend.is_file():
        event_line("place_setup", reason="scene_missing", scene=scene, path=str(room_blend))
        raise FileNotFoundError(f"reason=scene_missing path={room_blend}")
    record = json.loads(placement_path(scene).read_text(encoding="utf-8"))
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
    from sensor_sim.scenes.placement import placement_path, write_placement

    folder = scene_root(scene)
    blend = folder / "setup.blend"
    if not blend.is_file():
        event_line("place_setup_read", reason="setup_missing", scene=scene, path=str(blend))
        raise FileNotFoundError(f"reason=setup_missing path={blend}")
    dumped = folder / "layout_mesh" / "empties.json"
    dumped.parent.mkdir(parents=True, exist_ok=True)
    _blender(str(blend), "--python", str(BPY / "read_markers.py"), "--", str(dumped))
    empties = json.loads(dumped.read_text(encoding="utf-8"))
    cloud = np.load(dumped.with_suffix(".npz"))["vertices"]
    path = placement_path(scene)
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


def export_bundle(scene: str) -> Path:
    """Write ``<data>/scenes/<scene>/bundle`` from ``setup.blend``, or from ``room.blend`` without one."""
    from sensor_sim.errors import ClosedLoopError
    from sensor_sim.scenes.bundle import require_bundle, write_bundle, write_colors
    from sensor_sim.scenes.placement import load_placement, placement_path, write_placement
    from sensor_sim.scenes.support import snap_placement
    from sensor_sim.sensors.mitsuba.build import require_reuse_graph

    blend = scene_root(scene) / "setup.blend"
    if not blend.is_file():  # the markers that setup.blend adds are not exported anyway
        blend = scene_root(scene) / "room.blend"
    if not blend.is_file():
        event_line("scene_bundle_missing", scene=scene, path=str(blend))
        raise FileNotFoundError(f"reason=scene_bundle_missing path={blend}")
    extracted = cache_root() / "blender_extract" / scene
    shutil.rmtree(extracted, ignore_errors=True)
    extracted.mkdir(parents=True)
    _blender("--python", str(BPY / "export_bundle.py"), "--", str(blend), str(extracted))
    if not (extracted / "extracted.json").is_file():
        event_line("scene_bundle_missing", scene=scene, path=str(extracted), detail="blend_extract_failed")
        raise FileNotFoundError(f"reason=scene_bundle_missing path={extracted}")
    payload = json.loads((extracted / "extracted.json").read_text(encoding="utf-8"))
    meshes, normals, uvs, images, glass = {}, {}, {}, {}, {}
    for item in payload["meshes"]:
        normals[item["id"]] = np.load(extracted / f"{item['id']}_normals.npy")
        vertices = np.load(extracted / f"{item['id']}_vertices.npy")
        faces = np.load(extracted / f"{item['id']}_faces.npy")
        meshes[item["id"]] = (vertices, faces, item["role"])
        if item["role"] == "room":
            # Blender counts v from the bottom of the image, Mitsuba from the top for PLY meshes.
            uvs[item["id"]] = np.load(extracted / f"{item['id']}_uv.npy") * [1.0, -1.0] + [0.0, 1.0]
            images[item["id"]] = np.load(extracted / f"{item['id']}_image.npy")
            if item.get("glass"):
                glass[item["id"]] = item["glass"]
    try:
        require_reuse_graph()
    except ClosedLoopError as exc:
        event_line("reuse_graph_unavailable", scene=scene, detail=str(exc))
        raise
    path = write_bundle(data_root(), scene, meshes, normals, uvs)
    write_colors(data_root(), scene, images, glass)
    require_bundle(data_root(), scene)
    event_line("bundle_ready", scene=scene, path=str(path), meshes=len(meshes))
    if placement_path(scene).is_file():
        # Mesh ids change with the geometry, and the placement names the mesh under the T.
        write_placement(scene, snap_placement(scene, load_placement(scene)))
    return path.parent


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
    _blender(str(scene_root(scene) / "setup.blend"), "--python", str(BPY / "fit_check.py"), "--", str(obj), str(prefix))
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
