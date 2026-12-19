"""Content identity for scene inputs and observation settings."""

import hashlib
import json
from pathlib import Path

from sensor_sim.config import ExperimentConfig, to_dict
from sensor_sim.errors import ClosedLoopError
from sensor_sim.paths import panda_urdf, scene_root, visionsim_root
from sensor_sim.sensors.policy_inputs import LAYOUT_VERSION


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        if path.suffix == ".json":
            return _digest(json.load(handle))
        return hashlib.file_digest(handle, "sha256").hexdigest()


def scene_provenance(config: ExperimentConfig, scene: str) -> dict:
    room = scene_root(scene)
    paths = []
    if config.sim.type != "fake":
        paths = [
            path
            for path in room.rglob("*")
            if path.is_file()
            and (path.parts[len(room.parts)] in {"bundle", "layout_mesh"} or path.parent == room)
            and path.suffix.lower()
            in {".json", ".ply", ".obj", ".png", ".jpg", ".jpeg", ".exr", ".usd", ".usdc", ".mtl"}
        ]
    files = {str(path.relative_to(room)): _file_digest(path) for path in sorted(paths)}
    if "materials.json" in files:
        materials = json.loads((room / "materials.json").read_text())
        files["materials.json"] = _digest({key: materials.get(key) for key in ("tee", "shapes", "room_face_normals")})
    resolved = to_dict(config)
    sensor_dir = Path(__file__).resolve().parents[1] / "sensors"
    sensor_sources = (
        "camera_noise.py",
        "temporal.py",
        "analyzer.py",
        "emulated.py",
        "measurements.py",
        "methods.py",
        "policy_inputs.py",
        "mitsuba/backend.py",
        "mitsuba/variant.py",
        "mitsuba/wrist.py",
    )

    scene_fields = {
        "schema": 1,
        "room": scene,
        "backend": config.sim.type,
        "source": config.scene_source,
        "task": resolved["task"],
        "robot": resolved["robot"],
        "robot_urdf_sha256": _file_digest(panda_urdf()) if paths else None,
        "challenge": config.sensors.challenge,
        "challenge_model": _file_digest(Path(__file__).with_name("challenges.py")),
        "files": files,
    }
    if not config.task.development_starts:
        scene_fields["task"].pop("development_starts", None)
    if config.task.sampler:
        from sensor_sim.scenes.reduced import CELLS
        from sensor_sim.sim import directional

        if config.sensors.challenge in CELLS:
            scene_fields["raised"] = {
                name: _file_digest(Path(__file__).with_name(name)) for name in ("reduced.py", "goal_outline.py")
            }
            sensor_sources += ("stream.py", "film_control.py")
        scene_fields["sampler"] = {
            "splits": directional.splits(config.task.sampler),
            "implementation": _file_digest(Path(directional.__file__)),
        }
    else:
        scene_fields["task"].pop("sampler", None)
    model = visionsim_root() / "visionsim/emulate/dvs/v2e/emulator.py"
    sensor_fields = {
        "layout": LAYOUT_VERSION,
        "implementation": {name: _file_digest(sensor_dir / name) for name in sensor_sources},
        "settings": {key: value for key, value in resolved["sensors"].items() if key != "challenge"},
        "event_model": _file_digest(model) if model.is_file() else None,
    }
    return {
        "scene": scene_fields,
        "scene_sha256": _digest(scene_fields),
        "observations": sensor_fields,
        "observations_sha256": _digest(sensor_fields),
    }


def require_provenance(expected: dict, actual: dict | None, artifact: Path, *, required: bool) -> None:
    if actual is None:
        if required:
            raise ClosedLoopError(f"reason=missing_scene_provenance artifact={artifact}")
        return
    for component in ("scene", "observations"):
        key = f"{component}_sha256"
        if expected[key] != actual.get(key):
            before, after = actual.get(component, {}), expected[component]
            changed = sorted(field for field in before.keys() | after.keys() if before.get(field) != after.get(field))
            raise ClosedLoopError(
                f"reason=scene_provenance_mismatch artifact={artifact} component={component} "
                f"fields={','.join(changed)} expected={expected[key]} actual={actual.get(key)}"
            )
