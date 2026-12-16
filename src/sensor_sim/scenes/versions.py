"""Immutable room snapshots. A reader process pins its first selection per room."""

import fcntl
import hashlib
import json
import re
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(folder: Path) -> str:
    index = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"unexpected link {path}")
        if path.is_file():
            index[path.relative_to(folder).as_posix()] = digest(path)
    return hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()


@contextmanager
def writer(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def checked(room: Path, key: str) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError(f"invalid version {key}")
    version = room / ".versions" / key
    if not version.is_dir() or version.is_symlink() or fingerprint(version) != key:
        raise ValueError(f"damaged room {version}")
    return version


_pin_lock = Lock()


def resolved(room: Path) -> Path:
    # functools.cache alone permits two simultaneous first reads of different versions.
    with _pin_lock:
        return _pinned(room.resolve())


@cache
def _pinned(room: Path) -> Path:
    pointer = room / "current"
    try:
        key = pointer.read_text().strip()
    except FileNotFoundError:
        return room
    return checked(room, key)


def activate(room: Path, key: str) -> Path:
    """Select a verified previous version, or 'legacy' for the original tracked room."""
    with writer(room / ".versions"), TemporaryDirectory(dir=room) as stage:
        if key == "legacy":
            if not (room / "bundle/room_scene_manifest.json").is_file():
                raise ValueError("no legacy bundle")
            (room / "current").unlink(missing_ok=True)
            return room
        version = checked(room, key)
        pointer = Path(stage) / "current"
        pointer.write_text(key + "\n")
        pointer.replace(room / "current")
        return version


def validate_room(root: Path, scene: str) -> None:
    import numpy as np
    from PIL import Image

    from sensor_sim.scenes.bundle import require_bundle
    from sensor_sim.utils.mesh_io import read_ply_mesh

    room = root / "scenes" / scene
    folder = room / "bundle"
    manifest = require_bundle(root, scene)
    if manifest["scene"] != scene or manifest["stage"]["meters_per_unit"] != 1:
        raise ValueError("room identity or units")
    ids = set()
    for proto in manifest["geometry_prototypes"]:
        key = proto["id"]
        path = folder / "geometry" / f"proto_{key}.ply"
        if key in ids or digest(path) != proto["mesh_hash"] or proto["material_id"] != "room":
            raise ValueError(f"invalid prototype {key}")
        ids.add(key)
        mesh = read_ply_mesh(path)
        if not all(np.isfinite(mesh[field]).all() for field in ("normals", "texcoords")):
            raise ValueError(f"invalid vertex attributes {key}")
        points = np.asarray(mesh["vertices"])
        bounds = [points.min(0), points.max(0)]
        if not np.isfinite(bounds).all() or not np.allclose(bounds, proto["local_bounds"], atol=1e-6):
            raise ValueError(f"invalid bounds {key}")
        if not mesh["corners"] or any(not 0 <= c[0] < len(points) for face in mesh["corners"] for c in face):
            raise ValueError(f"invalid faces {key}")
    instances = manifest["instances"]
    if len({i["id"] for i in instances}) != len(instances) or {i["prototype_id"] for i in instances} != ids:
        raise ValueError("invalid instance references")
    colors = json.loads((folder / "colors.json").read_text())
    if set(colors) != {i["id"] for i in instances if i["dynamic_role"] == "room"}:
        raise ValueError("missing room materials")
    for key, color in colors.items():
        if "texture" in color:
            if color["texture"] != f"textures/{key}.jpg":
                raise ValueError(f"invalid texture {key}")
            with Image.open(folder / color["texture"]) as image:
                image.load()
        elif "glass" in color:
            if not color["glass"]["ior"] > 1:
                raise ValueError(f"invalid glass {key}")
        elif len(color["albedo"]) != 3:
            raise ValueError(f"invalid color {key}")
    if (room / "materials.json").exists():
        for key in json.loads((room / "materials.json").read_text()).get("shapes", {}):
            if key not in colors:
                raise ValueError(f"migrate material override {key} to a stable instance ID")
    if (room / "placement.json").exists():
        for snap in json.loads((room / "placement.json").read_text())["support_snap"].values():
            if snap["mesh"] not in colors:
                raise ValueError("invalid placement reference")
    json.dumps([manifest, colors], allow_nan=False)
