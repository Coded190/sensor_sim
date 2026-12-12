"""SO-ARM101 visual meshes for the Mitsuba wrist scene.

One OBJ is written per unique STL under ``<cache>/robot_meshes`` (see ``paths.cache_root``).
The kitchen bundle and the USDC are not touched. An instance pose is
``visual_world``: ``T_world_link @ T_link_visual @ S``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sensor_sim.paths import cache_root
from sensor_sim.robots.franka.spec import PANDA_URDF
from sensor_sim.robots.kinematics import MeshElement, RobotModel, visual_world
from sensor_sim.sensors.mitsuba.scene_dict import sanitize_id as _sanitize
from sensor_sim.utils.events import LOGGER
from sensor_sim.utils.mesh_io import load_stl, write_obj

MESH_DIR = cache_root() / "robot_meshes"


MATERIAL_RGB = {
    "3d_printed": (1.0, 0.82, 0.12),
    "sts3215": (0.1, 0.1, 0.1),
}


FALLBACK_RGB = (0.7, 0.7, 0.7)


@dataclass(frozen=True)
class ArmVisual:
    """One Mitsuba instance of a URDF visual."""

    key: str
    group: str
    link: str
    element: MeshElement
    rgb: tuple[float, float, float]


def material_rgb(name: str | None) -> tuple[float, float, float]:
    """URDF material name to diffuse RGB. An unknown name is the gray fallback."""
    if name in MATERIAL_RGB:
        return MATERIAL_RGB[name]
    LOGGER.info(f"event=mesh_material_missing material={name}")
    return FALLBACK_RGB


def cache_obj(stl_path: Path, dest_dir: Path = MESH_DIR) -> Path:
    """Convert one STL to OBJ. A newer OBJ is left in place."""
    stl_path = Path(stl_path)
    dest = Path(dest_dir) / f"{stl_path.stem}.obj"
    if dest.is_file() and dest.stat().st_mtime >= stl_path.stat().st_mtime:
        return dest
    mesh = load_stl(stl_path)
    faces = [list(map(int, face)) for face in np.asarray(mesh["faces"])]
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.with_name(f".{dest.name}.{os.getpid()}")
    staging.write_bytes(write_obj(np.asarray(mesh["vertices"], dtype=np.float64), faces, name=stl_path.stem))
    staging.replace(dest)  # atomic: a parallel process never reads a half-written mesh
    LOGGER.info(f"event=robot_mesh_obj stl={stl_path.name} obj={dest}")
    return dest


def visual_matrix(link_matrix: np.ndarray, element: MeshElement, *, hide: bool) -> np.ndarray:
    """Instance ``to_world``. A hidden visual is parked under the floor."""
    if hide:
        hidden = np.diag([1e-4, 1e-4, 1e-4, 1.0])
        hidden[2, 3] = -10.0
        return hidden
    return visual_world(np.asarray(link_matrix, dtype=np.float64), element)


def mesh_file(filename: str, urdf_path: Path) -> Path:
    """STL path for one URDF mesh.

    ``package://franka_description/...`` resolves beside the Panda URDF.
    A ``.dae`` visual uses the collision STL of the same stem. SO-101 paths
    stay relative to the URDF directory.
    """
    text = str(filename)
    if text.startswith("package://"):
        from sensor_sim.robots.franka.spec import package_path

        path = package_path(text, Path(urdf_path))
    else:
        path = Path(urdf_path).parent / text
    if path.suffix.lower() == ".dae":
        collision = Path(str(path).replace("/visual/", "/collision/")).with_suffix(".stl")
        if not collision.is_file():
            raise FileNotFoundError(f"reason=panda_mesh_missing path={collision}")
        return collision
    if not path.is_file():
        raise FileNotFoundError(f"reason=mesh_missing path={path}")
    return path


def arm_visuals(model: RobotModel, *, urdf_path: Path = PANDA_URDF, dest_dir: Path = MESH_DIR) -> list[ArmVisual]:
    """One record per URDF visual. Shapegroups are shared by STL and material."""
    groups: dict[tuple[str, str], str] = {}
    records = []
    for element in model.visuals:
        rgb = material_rgb(element.material)
        stl = mesh_file(element.filename, urdf_path)
        obj = cache_obj(stl, dest_dir)
        material = element.material or "fallback"
        group_id = (str(obj), material)
        if group_id not in groups:
            groups[group_id] = f"grp_{_sanitize(obj.stem)}_{_sanitize(material)}"
        key = f"dyn_{_sanitize(element.link)}_{element.index}"
        records.append(ArmVisual(key=key, group=groups[group_id], link=element.link, element=element, rgb=rgb))
    LOGGER.info(
        f"event=arm_meshes visuals={len(records)} shapegroups={len(groups)} dir={dest_dir}",
    )
    return records
