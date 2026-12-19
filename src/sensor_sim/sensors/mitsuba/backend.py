"""One wrist Stokes render. The kitchen is loaded once.

Mesh ``to_world`` is not in ``scene.traverse()`` on Mitsuba 3.9.1. An instance's
``to_world`` is. The arm is one instance per URDF visual. The T is two aluminum
cube instances, tilted 60 degrees, so the oblique reflection produces S1 and S2.
A new pose writes those instance parameters and calls ``params.update()``. The
static kitchen instances and the ceiling panel are left alone. OptiX denoises
RGB and S0 only."""

from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from sensor_sim.scenes.artifacts import plate_tilt
from sensor_sim.sensors.camera_noise import luminance
from sensor_sim.sensors.mitsuba.scene_dict import sanitize_id as _sanitize
from sensor_sim.sensors.mitsuba.variant import CHANNEL_NAMES, VARIANT, scene_variant
from sensor_sim.utils.events import LOGGER
from sensor_sim.utils.profiler import span

WRIST_WIDTH = 512


WRIST_HEIGHT = 288


NEAR_CLIP_M = 0.01
"""Mitsuba starts each camera ray on this plane in front of the lens, and the depth AOV counts from there."""


CUBE_HALF_M = 0.02


_VARIANT_LOCK = threading.RLock()
_BOUND: dict[int, tuple] = {}


_VISUALS: dict[int, list] = {}


_TEE_MESH: set[int] = set()


class MitsubaStepError(RuntimeError):
    """A wrist reload or render failed. The message starts with ``reason=``."""


def source_mitsuba_build(module_file: str) -> bool:
    """True when this process imported the local Mitsuba source tree.

    An editable install loads a ``site-packages`` extension. ``direct_url.json``
    still names ``third_party/mitsuba3`` (or a legacy ``src/mitsuba3`` path).
    """
    path = module_file.replace("\\", "/")
    if "third_party/mitsuba3" in path or "src/mitsuba3" in path or "mitsuba-reuse-graph" in path:
        return True
    dist = Path(module_file).resolve().parent.parent / "mitsuba-3.9.1.dist-info" / "direct_url.json"
    if not dist.is_file():
        return False
    url = json.loads(dist.read_text(encoding="utf-8")).get("url", "").replace("\\", "/")
    return "third_party/mitsuba3" in url or "src/mitsuba3" in url


GUIDE_AOV = "albedo:albedo,sh_normal:sh_normal"


ALBEDO_NAMES = ("albedo.R", "albedo.G", "albedo.B")


NORMAL_NAMES = ("sh_normal.X", "sh_normal.Y", "sh_normal.Z")


def enable_denoise_guides(scene: dict) -> bool:
    """Wrap the path integrator so the film also carries albedo and normals.

    The path plugin has no ``aovs`` property. An ``aov`` integrator in front of
    it writes those channels, and the Stokes integrator forwards them after the
    12 Stokes values. The saved EXR drops the guides and keeps the 15
    ``CHANNEL_NAMES``.
    """
    integrator = scene.get("integrator")
    nested = integrator.get("integrator") if isinstance(integrator, dict) else None
    if not isinstance(nested, dict) or nested.get("type") != "path":
        return False
    integrator["integrator"] = {"type": "aov", "aovs": GUIDE_AOV, "path": nested}
    LOGGER.info("event=denoise_guides enabled=1 aovs=albedo,sh_normal")
    return True


def enable_reuse_graph(scene: dict, module_file: str) -> bool:
    """Turn on recorded-graph replay for the source build only.

    The installed wheel rejects an unknown integrator property, so a wheel
    import leaves the dict alone.
    """
    integrator = scene.get("integrator")
    if not source_mitsuba_build(module_file) or not isinstance(integrator, dict):
        return False
    integrator["reuse_graph"] = True
    LOGGER.info("event=reuse_graph enabled=1")
    return True


MATERIALS_FILE = "materials.json"
# Half diffuse orange, half smooth copper. The copper mirrors the room, so the T
# polarizes only where the surfaces it reflects are lit (``room_face_normals``).
TEE_BSDF = {
    "type": "blendbsdf",
    "weight": 0.5,
    "bsdf_0": {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.8, 0.35, 0.1]}},
    "bsdf_1": {"type": "conductor", "material": "Cu"},
}


def scene_materials(bundle: Path) -> dict:
    """``<scene>/materials.json`` next to the bundle: per-instance BSDF overrides and the T's BSDF.

    The bundle tags the whole room ``diffuse``, which depolarizes. The file can
    make chosen surfaces polarizing plastic and sets the T's BSDF. Without a
    file the room stays as bundled and the T gets ``TEE_BSDF``.
    """
    path = Path(bundle).parent / MATERIALS_FILE
    if not path.is_file():
        return {"shapes": {}, "tee": dict(TEE_BSDF), "room_face_normals": False}
    record = json.loads(path.read_text(encoding="utf-8"))
    return {
        "shapes": dict(record.get("shapes") or {}),
        "tee": dict(record.get("tee") or TEE_BSDF),
        "room_face_normals": bool(record.get("room_face_normals", False)),
    }


def override_bsdf(current: dict, override: dict) -> dict:
    """The override BSDF, keeping the current diffuse reflectance as the plastic's diffuse layer."""
    kind = override["bsdf"]
    if current.get("type") in ("normalmap", "twosided"):
        return {**current, "bsdf": override_bsdf(current["bsdf"], override)}
    reflectance = current.get("reflectance") or current.get("diffuse_reflectance") or {"type": "rgb", "value": 0.5}
    alpha = max(float(override.get("roughness", 0.3)), 1e-3) ** 2
    if kind == "pplastic":
        plastic = {
            "type": "pplastic",
            "diffuse_reflectance": reflectance,
            "alpha": alpha,
            "int_ior": float(override.get("ior", 1.5)),
        }
        if "distribution" in override:
            plastic["distribution"] = str(override["distribution"])
        return plastic
    if kind == "roughconductor":
        return {"type": "roughconductor", "material": override.get("material", "Al"), "alpha": alpha}
    if kind == "diffuse":
        return {"type": "diffuse", "reflectance": reflectance}
    raise MitsubaStepError(f"reason=unknown_material_override bsdf={kind}")


ROOM_MATERIALS = ("pplastic", "diffuse")
ROOM_PLASTIC_DISTRIBUTION = "ggx"
ROOM_PLASTIC_ROUGHNESS = 0.4
ROOM_PLASTIC_IOR = 1.5
ROOM_PLASTIC = {
    "bsdf": "pplastic",
    "distribution": ROOM_PLASTIC_DISTRIBUTION,
    "roughness": ROOM_PLASTIC_ROUGHNESS,
    "ior": ROOM_PLASTIC_IOR,
}
"""The matte room surfaces as polarizing plastic (sensor method audit B1, decided 2026-12-18).

Mitsuba's ``diffuse`` depolarizes, so until then the room gave no diffuse polarization and the approximate
stack's diffuse Fresnel formula modeled physics the physical render lacked. ``pplastic`` follows Baek et al.
2018: a microfacet specular lobe times the Fresnel reflection Mueller matrix, over a depolarized diffuse layer
seen through Fresnel transmission, which polarizes diffuse light as the approximate formula assumes. GGX is
Baek's distribution (Mitsuba defaults to Beckmann). Roughness 0.4 (alpha 0.16) is the middle of the audit's
0.3-0.5 for painted and laminated surfaces, and index 1.5 is the approximate stack's ``REFRACTIVE_INDEX``.
Both are ASSUMED: no surface of the room was measured. The bundle's albedo stays the diffuse reflectance.
Mitsuba documents ``pplastic`` as not energy conserving: the specular lobe adds to the full diffuse albedo."""


_ROOM_GROUPS: dict[int, tuple[str, ...]] = {}
"""The room's shape groups of each scene dict, recorded at load before the arm, the T and the goal are added."""


def _innermost(bsdf: dict | None) -> dict:
    node = bsdf or {}
    while node.get("type") in ("normalmap", "twosided"):
        node = node["bsdf"]
    return node


def apply_room_material(scene: dict, material: str) -> int:
    """Make every matte (``diffuse``) room surface ``ROOM_PLASTIC``. Returns the number of meshes changed.

    Call before the arm, the T and the lights are added: every shape group present then is room geometry.
    Glass, metal and surfaces the bundle already made glossy keep their BSDF; ``materials.json`` overrides
    apply afterwards. ``diffuse`` keeps the bundle's matte surfaces (renders before 2026-12-18).
    """
    if material not in ROOM_MATERIALS:
        raise MitsubaStepError(f"reason=unknown_room_material material={material}")
    room = tuple(key for key, node in scene.items() if isinstance(node, dict) and node.get("type") == "shapegroup")
    _ROOM_GROUPS[id(scene)] = room
    if material == "diffuse":
        return 0
    changed = 0
    for key in room:
        mesh = scene[key].get("mesh")
        if isinstance(mesh, dict) and _innermost(mesh.get("bsdf")).get("type") == "diffuse":
            mesh["bsdf"] = override_bsdf(mesh["bsdf"], ROOM_PLASTIC)
            changed += 1
    LOGGER.info(f"event=room_material material={material} meshes={changed}")
    return changed


ARM_MATERIALS = ("pplastic", "diffuse")


def apply_arm_material(scene: dict, material: str) -> int:
    """Make the arm's painted links ``ROOM_PLASTIC`` (``pplastic``, default since 2026-12-18) or keep them matte.

    Paint is a dielectric binder over pigment, so its specular reflection polarizes (Fresnel) like the room's
    painted surfaces; no measurement of the Panda's finish was found, so the room's assumed roughness and index
    apply. The link colours stay the diffuse reflectance. Returns the number of link meshes changed.
    """
    if material not in ARM_MATERIALS:
        raise MitsubaStepError(f"reason=unknown_arm_material material={material}")
    if material == "diffuse":
        return 0
    changed = 0
    for group in {record.group for record in _VISUALS.get(id(scene), [])}:
        mesh = scene[group]["mesh"]
        if _innermost(mesh.get("bsdf")).get("type") == "diffuse":
            mesh["bsdf"] = override_bsdf(mesh["bsdf"], ROOM_PLASTIC)
            changed += 1
    LOGGER.info(f"event=arm_material material={material} meshes={changed}")
    return changed


def arm_bsdf_counts(scene: dict) -> dict[str, int]:
    """Innermost BSDF type of every arm link mesh, for the readback."""
    counts: dict[str, int] = {}
    for group in {record.group for record in _VISUALS.get(id(scene), [])}:
        kind = str(_innermost(scene[group]["mesh"].get("bsdf")).get("type", "none"))
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def room_bsdf_counts(scene: dict) -> dict[str, int]:
    """Innermost BSDF type of every room mesh, for the readback. The arm's painted links are not room surfaces."""
    counts: dict[str, int] = {}
    keys = _ROOM_GROUPS.get(id(scene))
    if keys is None:
        keys = tuple(key for key, node in scene.items() if isinstance(node, dict) and node.get("type") == "shapegroup")
    for key in keys:
        node = scene.get(key)
        if isinstance(node, dict) and isinstance(node.get("mesh"), dict):
            kind = str(_innermost(node["mesh"].get("bsdf")).get("type", "none"))
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def apply_material_overrides(scene: dict, shapes: dict, *, room_face_normals: bool = False) -> list[str]:
    """Replace the BSDF of each named instance's shape group (or plain shape). Returns the ids changed.

    ``room_face_normals`` flat-shades every room mesh, because the vertex normals
    in the kitchen1 bundle are wrong: many are more than 60 degrees off their
    face. With them the ceiling renders black, and polarized BSDFs
    (``pplastic``, ``roughconductor``) give NaN pixels; ``diffuse`` masks those.
    """

    def mesh_of(shape_id: str) -> dict:
        node = scene.get(shape_id)
        if not isinstance(node, dict):
            raise MitsubaStepError(f"reason=material_override_missing shape={shape_id}")
        if node.get("type") == "instance":
            return scene[node["shapegroup"]["id"]]["mesh"]
        return node

    if room_face_normals:
        for key, node in scene.items():
            if isinstance(node, dict) and node.get("type") == "shapegroup" and key.endswith("_room"):
                node["mesh"]["face_normals"] = True
    changed = []
    for shape_id, override in shapes.items():
        mesh = mesh_of(shape_id)
        if "bsdf" in override:
            mesh["bsdf"] = override_bsdf(mesh.get("bsdf") or {}, override)
        if "face_normals" in override:
            mesh["face_normals"] = bool(override["face_normals"])
        changed.append(shape_id)
    LOGGER.info(
        f"event=material_overrides shapes={','.join(changed) or 'none'} room_face_normals={int(room_face_normals)}"
    )
    return changed


def apply_room_colors(scene: dict, bundle: Path) -> None:
    """Give every room mesh its Blender color, texture or glass from ``colors.json``."""
    from sensor_sim.scenes.bundle import COLORS_FILE

    path = Path(bundle) / COLORS_FILE
    if not path.is_file():
        raise MitsubaStepError(f"reason=room_colors_missing path={path}; run `sensor-sim scenes export` first")
    for mesh_id, color in json.loads(path.read_text(encoding="utf-8")).items():
        mesh = scene[scene[mesh_id]["shapegroup"]["id"]]["mesh"]
        if "glass" in color:
            mesh["bsdf"] = glass_bsdf(color["glass"])
            continue
        if "texture" in color:
            reflectance = {"type": "bitmap", "filename": str((Path(bundle) / color["texture"]).resolve())}
        else:
            reflectance = {"type": "rgb", "value": color["albedo"]}
        mesh["bsdf"] = {"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": reflectance}}


def glass_bsdf(glass: dict) -> dict:
    """Smooth glass. A closed body refracts; an open sheet stands for a whole pane and only reflects and tints.

    Both polarize the light they reflect and transmit (Fresnel), unlike the matte room.
    """
    return {
        "type": "dielectric" if glass["solid"] else "thindielectric",
        "int_ior": float(glass["ior"]),
        "ext_ior": 1.0,
        "specular_transmittance": {"type": "rgb", "value": glass["tint"]},
    }


def load_kitchen_scene(
    bundle: Path,
    geometry_dir: Path,
    link_names: list[str],
    *,
    room_colors: bool = False,
    room_material: str = "pplastic",
    arm_material: str = "pplastic",
) -> dict:
    """Build the kitchen dict once and add the arm meshes, the room lighting (``lighting.json``), and the T."""
    import mitsuba as mi

    from sensor_sim.robots.franka.spec import PANDA_URDF
    from sensor_sim.robots.kinematics import load_urdf
    from sensor_sim.scenes.artifacts import add_ceiling_panel
    from sensor_sim.scenes.lighting import apply_lighting, load_lighting
    from sensor_sim.sensors.mitsuba.scene_dict import build_scene_dict

    bundle = Path(bundle)
    manifest = json.loads((bundle / "room_scene_manifest.json").read_text(encoding="utf-8"))
    unbound = {item["id"] for item in manifest.get("materials", []) if item.get("fallback_reason")}
    try:
        scene = build_scene_dict(manifest, bundle, Path(geometry_dir), variant=VARIANT, recorded_unbound=unbound)
    except Exception as exc:
        raise MitsubaStepError(f"reason=mitsuba_load_failed detail={exc}") from exc
    if room_colors:
        apply_room_colors(scene, bundle)
    apply_room_material(scene, room_material)
    materials = scene_materials(bundle)
    apply_material_overrides(scene, materials["shapes"], room_face_normals=materials["room_face_normals"])
    ensure_dynamic(scene, link_names, model=load_urdf(PANDA_URDF), urdf_path=PANDA_URDF)
    apply_arm_material(scene, arm_material)
    lighting = load_lighting(bundle.parent, room_colors)
    if lighting is None:
        add_ceiling_panel(scene)
    else:
        apply_lighting(scene, lighting)
    enable_reuse_graph(scene, mi.__file__)
    enable_denoise_guides(scene)
    return scene


def _using_scene_variant(fn):
    """Keep variant selection and use atomic across stereo and stream threads."""
    from functools import wraps

    @wraps(fn)
    def call(scene, *args, **kwargs):
        with _VARIANT_LOCK:
            return fn(scene, *args, **kwargs)

    return call


@_using_scene_variant
def ensure_dynamic(scene: dict, link_names: list[str], model=None, urdf_path=None) -> None:
    """Add the T cubes, and the arm visuals when ``model`` is given.

    Without a model, each name in ``link_names`` stays a gray cube. That path
    is the small fixture and the instance-pose test. The kitchen loader passes
    the URDF model, and those cubes are not installed.
    """

    from sensor_sim.sensors.mitsuba.variant import require_variant

    require_variant(scene_variant(scene))
    # Copper conductor. Aluminum was polarized but gray. Red plastic is
    # colored but its diffuse lobe does not polarize.
    copper = {"type": "conductor", "material": "Cu"}
    if model is not None and id(scene) not in _VISUALS:
        _install_visuals(scene, model, urdf_path=urdf_path)
    elif model is None and id(scene) not in _VISUALS:
        gray = {"type": "diffuse", "reflectance": {"type": "rgb", "value": [0.7, 0.7, 0.7]}}
        for name in link_names:
            _install_instance(scene, f"dyn_{_sanitize(name)}", gray)
    _install_instance(scene, "dyn_t_stem", copper)
    _install_instance(scene, "dyn_t_bar", copper)


@_using_scene_variant
def apply_snapshot(scene: dict, snapshot: dict) -> dict:
    """Copy the arm, the T, and the wrist sensor. Static shapegroups stay put."""
    import mitsuba as mi

    try:
        if "goal_transform" in snapshot:
            if "grp_goal" not in scene:
                if id(scene) in _BOUND:
                    raise MitsubaStepError("reason=stale_goal_scene")
                scene["grp_goal"] = {"type": "shapegroup", "mesh": scene.pop("goal_outline")}
            scene["goal_outline"] = {
                "type": "instance",
                "shapegroup": {"type": "ref", "id": "grp_goal"},
                "to_world": mi.ScalarTransform4f(snapshot["goal_transform"]),
            }
        elif "grp_goal" in scene:
            raise MitsubaStepError("reason=missing_dynamic_goal")
        wrist = snapshot["wrist_camera"]
        scene["sensor"] = {
            "type": "perspective",
            "fov": float(wrist["fov_deg"]),
            "fov_axis": "x",
            "near_clip": NEAR_CLIP_M,
            "to_world": mi.ScalarTransform4f.look_at(
                origin=list(wrist["origin_m"]), target=list(wrist["target_m"]), up=list(wrist["up"])
            ),
            "sampler": {"type": "independent"},
            "film": {
                "type": "hdrfilm",
                "width": int(wrist.get("width", WRIST_WIDTH)),
                "height": int(wrist.get("height", WRIST_HEIGHT)),
                "pixel_format": "rgb",
                "rfilter": {"type": "box"},
            },
        }
        origin = np.asarray(wrist["origin_m"], dtype=np.float64)
        forward = np.asarray(wrist["target_m"], dtype=np.float64) - origin
        forward = forward / np.linalg.norm(forward)
        _write_arm(scene, snapshot, origin, forward, bound=False)
        pose = np.asarray(snapshot["t_matrix"], dtype=np.float64)
        if id(scene) in _TEE_MESH:
            scene["dyn_t_stem"]["to_world"] = mi.ScalarTransform4f(pose)
            scene["dyn_t_bar"]["to_world"] = mi.ScalarTransform4f(_hidden_cube())
        else:
            stem, bar = _t_piece_matrices(pose)
            scene["dyn_t_stem"]["to_world"] = mi.ScalarTransform4f(stem)
            scene["dyn_t_bar"]["to_world"] = mi.ScalarTransform4f(bar)
        _push_pose(scene, snapshot)
    except MitsubaStepError:
        raise
    except Exception as exc:
        raise MitsubaStepError(f"reason=mitsuba_reload_failed detail={exc}") from exc
    return {"usd_reread": False, "ply_rewritten": False, "scene_reloaded": False}


@_using_scene_variant
def load_bound_scene(scene: dict):
    """``load_dict`` once. Later poses use the traversed instance parameters."""
    import mitsuba as mi

    from sensor_sim.sensors.mitsuba.variant import require_variant

    require_variant(scene_variant(scene))
    try:
        with span("mi.load_dict"):
            # OptiX thread reordering crashes long runs with CUDA_ERROR_ILLEGAL_ADDRESS (driver 595.99.02).
            # Without it 30,855 renders passed; with it the same test crashed after about 2,000.
            # Images differ no more than between two identical runs.
            loaded = mi.load_dict({**scene, "allow_thread_reordering": False})
    except Exception as exc:
        text = str(exc).lower()
        if "out of memory" in text or "outofmemory" in text:
            raise MitsubaStepError(f"reason=mitsuba_oom detail={exc}") from exc
        raise MitsubaStepError(f"reason=mitsuba_load_failed detail={exc}") from exc
    _BOUND[id(scene)] = (loaded, mi.traverse(loaded))
    return loaded


def release_scene(scene: dict) -> None:
    """Forget the loaded scene and the per-dict records of ``scene``.

    Dr.Jit keeps every live shape, BSDF and emitter in one registry per
    process, and a graph record covers the whole registry. A scene that stays
    in ``_BOUND`` after its session makes every later record and replay
    slower. The tables are keyed by ``id(scene)``, so an entry that outlives
    its dict could also be matched by a new scene at the same address.
    """
    _BOUND.pop(id(scene), None)
    _ITOF.pop(id(scene), None)
    _ROOM_GROUPS.pop(id(scene), None)
    _VISUALS.pop(id(scene), None)
    _TEE_MESH.discard(id(scene))


def enable_distance_aov(scene: dict) -> None:
    """Append a depth AOV. The channel name on the film is ``depth.T``."""
    integrator = scene.get("integrator")
    nested = integrator.get("integrator") if isinstance(integrator, dict) else None
    if not isinstance(nested, dict) or nested.get("type") != "aov":
        raise MitsubaStepError("reason=distance_missing")
    aovs = str(nested.get("aovs", ""))
    if "depth:depth" not in aovs.split(","):
        nested["aovs"] = f"{aovs},depth:depth" if aovs else "depth:depth"
    LOGGER.info("event=distance_aov enabled=1 channel=depth.T")


def lens_distance(sensor, depth: np.ndarray) -> np.ndarray:
    """Distance from the lens to each hit, from the depth AOV. Pixels that hit nothing stay 0.

    ``perspective`` moves every ray origin to the near clip plane, so the AOV is short by
    ``near_clip / cos(angle to the optical axis)``: 10 mm at the image centre, 15 mm at the
    corner of the 77.3 degree view.
    """
    import mitsuba as mi

    depth = np.asarray(depth, dtype=np.float64)
    height, width = depth.shape
    fov = float(np.asarray(mi.traverse(sensor)["x_fov"]).reshape(-1)[0])
    half = np.tan(np.radians(fov) / 2.0)
    xs = ((np.arange(width) + 0.5) / width * 2.0 - 1.0) * half
    ys = ((np.arange(height) + 0.5) / height * 2.0 - 1.0) * half * height / width
    skipped = float(sensor.near_clip()) * np.sqrt(1.0 + xs[None, :] ** 2 + ys[:, None] ** 2)
    return np.where(depth > 0.0, depth + skipped, 0.0)


def render_wrist(scene: dict, exr_path: Path, spp: int, seed: int) -> np.ndarray:
    """Render the already loaded scene, denoise, and write the EXR."""
    return render_wrist_products(scene, exr_path, spp, seed)["stokes"]


@_using_scene_variant
def render_wrist_products(scene: dict, exr_path: Path | None, spp: int, seed: int) -> dict:
    """RGB-denoised 15-channel Stokes film plus ``depth.T`` when the AOV is enabled.

    ``distance_m`` is None when the loaded integrator has no depth channel.
    The closed loop treats that as ``reason=distance_missing``.
    """
    import mitsuba as mi

    try:
        if id(scene) not in _BOUND:
            load_bound_scene(scene)
        loaded, _params = _BOUND[id(scene)]
        mi.set_log_level(mi.LogLevel.Info)
        with span("mi.render", spp=int(spp)):
            # Dispatch on the loaded scene. Switching the global variant per frame reloads Python plugins.
            raw = np.array(loaded.integrator().render(loaded, spp=int(spp), seed=int(seed)))
        names = film_channel_names(loaded)
        distance = None
        if "depth.T" in names:
            distance = lens_distance(loaded.sensors()[0], raw[:, :, names.index("depth.T")])
        with span("optix_denoise"):
            denoised = denoise_wrist_render(loaded, raw)
    except MitsubaStepError:
        raise
    except Exception as exc:
        text = str(exc).lower()
        if "out of memory" in text or "outofmemory" in text:
            raise MitsubaStepError(f"reason=mitsuba_oom detail={exc}") from exc
        raise MitsubaStepError(f"reason=mitsuba_reload_failed detail={exc}") from exc
    if exr_path is not None:
        write_stokes(denoised, exr_path)
    LOGGER.info(
        f"event=wrist_products spp={int(spp)} seed={int(seed)} "
        f"stokes={tuple(denoised.shape)} distance={None if distance is None else tuple(distance.shape)}",
    )
    return {"stokes": denoised, "distance_m": distance}


def film_channel_names(loaded) -> list[str]:
    """RGB from the film, then the integrator AOV names."""
    return ["R", "G", "B"] + [str(name) for name in loaded.integrator().aov_names()]


def split_stokes_and_guides(
    image: np.ndarray, names: list[str]
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return the 15 Stokes channels, plus albedo and world normals when present."""
    if image.ndim != 3 or image.shape[2] != len(names):
        raise MitsubaStepError(f"reason=stokes_channel_count shape={getattr(image, 'shape', None)} names={len(names)}")
    bad = ~np.isfinite(image)
    fraction = float(bad.mean()) if bad.size else 0.0
    if fraction > 0.01:
        raise MitsubaStepError(f"reason=stokes_nonfinite fraction={fraction:.6g}")
    if fraction > 0.0:
        LOGGER.info(f"event=stokes_nonfinite fraction={fraction:.6g} replaced=0")
        image = np.array(image, dtype=np.float32, copy=True)
        image[bad] = 0.0
    index = {name: position for position, name in enumerate(names)}
    missing = [name for name in CHANNEL_NAMES if name not in index]
    if missing:
        raise MitsubaStepError(f"reason=stokes_channel_count missing={','.join(missing)}")
    stokes = np.stack([image[:, :, index[name]] for name in CHANNEL_NAMES], axis=-1).astype(np.float32, copy=True)
    if not all(name in index for name in ALBEDO_NAMES + NORMAL_NAMES):
        return stokes, None, None
    albedo = np.stack([image[:, :, index[name]] for name in ALBEDO_NAMES], axis=-1).astype(np.float32, copy=True)
    normals = np.stack([image[:, :, index[name]] for name in NORMAL_NAMES], axis=-1).astype(np.float32, copy=True)
    np.clip(albedo, 0.0, None, out=albedo)
    return stokes, albedo, normals


ALBEDO_DARK = 1e-3


def fill_dark_albedo(albedo: np.ndarray, threshold: float = ALBEDO_DARK) -> tuple[np.ndarray, float]:
    """Replace near-black albedo pixels with 1.

    ``dark_fraction`` is the fraction of pixels whose mean albedo is below
    ``threshold``. Those pixels become ``(1, 1, 1)``. OptiX uses that as the
    metal reflectance when the first-hit diffuse albedo is empty.
    """
    filled = np.array(albedo, dtype=np.float32, copy=True)
    dark = filled.mean(axis=2) < float(threshold)
    filled[dark] = 1.0
    return filled, float(dark.mean())


def denoise_wrist_render(loaded, image: np.ndarray) -> np.ndarray:
    """Denoise beauty RGB only. The returned array is the 15 linear Stokes channels."""

    names = film_channel_names(loaded)
    stokes, albedo, normals = split_stokes_and_guides(image, names)
    to_sensor = None
    if albedo is not None and normals is not None:
        to_sensor = loaded.sensors()[0].world_transform().inverse()
    LOGGER.info(
        f"event=denoise_guides used={int(to_sensor is not None)} channels={image.shape[2]}",
    )
    return denoise_stokes_image(stokes, albedo=albedo, normals=normals, to_sensor=to_sensor)


def denoise_stokes_image(
    image: np.ndarray,
    *,
    albedo: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    to_sensor=None,
) -> np.ndarray:
    """Denoise beauty RGB while keeping the four Stokes triplets together.

    The policy divides box-averaged S1 and S2 by S0. Filtering only S0
    changes that sample support and propagates OptiX variation into both
    ratios. Leave S0 through S3 on the same raw polarized paths.
    """
    import mitsuba as mi

    if image.ndim != 3 or image.shape[2] != 15:
        raise MitsubaStepError(f"reason=stokes_channel_count shape={image.shape}")
    guided = albedo is not None and normals is not None
    if guided and to_sensor is None:
        raise MitsubaStepError("reason=denoise_guides_missing_transform")
    mi = getattr(mi, VARIANT, mi)
    height, width, _channels = image.shape
    denoiser = mi.OptixDenoiser(mi.ScalarVector2u(width, height), albedo=guided, normals=guided)
    denoised = np.array(image, dtype=np.float32, copy=True)
    albedo_tensor = mi.TensorXf(np.ascontiguousarray(albedo, dtype=np.float32)) if guided else None
    normal_tensor = mi.TensorXf(np.ascontiguousarray(normals, dtype=np.float32)) if guided else None
    block = denoised[:, :, :3]
    offset = np.minimum(block.min(axis=(0, 1)), 0.0).astype(np.float32)
    shifted = mi.TensorXf(np.ascontiguousarray(block - offset, dtype=np.float32))
    restored = denoiser(shifted, albedo_tensor, normal_tensor, to_sensor) if guided else denoiser(shifted)
    block[:] = np.asarray(restored, dtype=np.float32) + offset
    if not np.isfinite(denoised).all():
        raise MitsubaStepError("reason=stokes_nonfinite")
    return denoised


def arm_visuals(scene: dict) -> list:
    """Visual records installed on this scene dict. Empty when the arm is still cubes."""
    return list(_VISUALS.get(id(scene), []))


def _install_visuals(scene: dict, model, urdf_path=None) -> None:
    import mitsuba as mi

    from sensor_sim.robots.franka.meshes import arm_visuals as build_visuals
    from sensor_sim.robots.franka.spec import PANDA_URDF

    records = build_visuals(model, urdf_path=PANDA_URDF if urdf_path is None else Path(urdf_path))
    groups: dict[str, dict] = {}
    for record in records:
        groups.setdefault(
            record.group,
            {
                "type": "shapegroup",
                "mesh": {
                    "type": "obj",
                    "filename": str(_obj_for(record)),
                    "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(record.rgb)}},
                },
            },
        )
    for group, plugin in groups.items():
        scene[group] = plugin
    for record in records:
        scene[record.key] = {
            "type": "instance",
            "to_world": mi.ScalarTransform4f(),
            "shapegroup": {"type": "ref", "id": record.group},
        }
    _VISUALS[id(scene)] = records


def _obj_for(record) -> Path:
    from sensor_sim.robots.franka.meshes import MESH_DIR

    return MESH_DIR / f"{Path(record.element.filename).stem}.obj"


def _write_arm(
    scene: dict, snapshot: dict, origin: np.ndarray, forward: np.ndarray, *, bound: bool, params=None
) -> None:
    """Write every arm instance. Visuals use ``visual_world``. Cubes stay the fixture path."""
    import mitsuba as mi

    from sensor_sim.robots.franka.meshes import visual_matrix

    records = _VISUALS.get(id(scene))
    if records:
        for record in records:
            rows = snapshot["link_matrices"].get(record.link)
            if rows is None:
                continue
            hide = record.link == "gripper_frame_link" and _occludes_wrist(rows, origin, forward)
            if hide:
                LOGGER.info(f"event=wrist_link_hidden link={record.link} visual={record.key}")
            matrix = visual_matrix(np.asarray(rows, dtype=np.float64), record.element, hide=hide)
            if bound:
                key = f"{record.key}.to_world"
                if key in params:
                    params[key] = getattr(mi, scene_variant(scene)).Transform4f(matrix)
            else:
                scene[record.key]["to_world"] = mi.ScalarTransform4f(matrix)
        return
    for name, rows in snapshot["link_matrices"].items():
        key = f"dyn_{_sanitize(name)}"
        if not bound and key not in scene:
            continue
        if bound and f"{key}.to_world" not in params:
            continue
        matrix = link_cube_matrix(rows)
        if _occludes_wrist(rows, origin, forward):
            matrix = _hidden_cube()
            if not bound:
                LOGGER.info(f"event=wrist_link_hidden link={name}")
        if bound:
            params[f"{key}.to_world"] = getattr(mi, scene_variant(scene)).Transform4f(matrix)
        else:
            scene[key]["to_world"] = mi.ScalarTransform4f(matrix)


def install_tee_mesh(scene: dict, obj_path: Path, bsdf: dict | None = None) -> None:
    """Replace the T cubes with one instance of the centered setup mesh (``TEE_BSDF`` unless ``bsdf``)."""
    import mitsuba as mi

    scene["grp_dyn_t_stem"] = {
        "type": "shapegroup",
        "mesh": {"type": "obj", "filename": str(obj_path), "face_normals": True, "bsdf": dict(bsdf or TEE_BSDF)},
    }
    scene["dyn_t_stem"] = {
        "type": "instance",
        "to_world": mi.ScalarTransform4f(),
        "shapegroup": {"type": "ref", "id": "grp_dyn_t_stem"},
    }
    if "dyn_t_bar" in scene:
        scene["dyn_t_bar"]["to_world"] = mi.ScalarTransform4f(_hidden_cube())
    _TEE_MESH.add(id(scene))
    LOGGER.info(f"event=mitsuba_t mesh={obj_path} instance=dyn_t_stem")


def rgb_integrator(reuse_graph: bool, *, normals: bool = False) -> dict:
    """Path tracing plus depth and albedo AOVs, and shading normals when ``normals``.

    iToF, approximate polarization and the event denoiser read the normals; the AOV pass costs little
    next to the path kernel.

    ``AOVIntegrator::render`` renders its inner integrator with that
    integrator's own ``render`` before the AOV pass, so the inner path tracer
    needs ``reuse_graph`` too. Without it every call re-traces the path kernel
    (about 6 s for kitchen1) and only the cheap AOV pass is replayed.
    """
    path: dict = {"type": "path"}
    aovs = "depth:depth,albedo:albedo" + (",sh_normal:sh_normal" if normals else "")
    integrator: dict = {"type": "aov", "aovs": aovs, "integrator": path}
    if reuse_graph:
        path["reuse_graph"] = True
        integrator["reuse_graph"] = True
    return integrator


def clone_rgb_scene(scene: dict) -> dict:
    """A path-traced copy. Stereo, iToF, and events render this scene, not the Stokes film."""
    import copy

    cloned = copy.deepcopy(scene)
    cloned["integrator"] = rgb_integrator(bool(scene.get("integrator", {}).get("reuse_graph")))
    if id(scene) in _TEE_MESH:
        _TEE_MESH.add(id(cloned))
    return cloned


def rgb_channel_map(width: int, aov: list[str]) -> dict[str, int]:
    """Map Mitsuba channel names onto a developed RGB film.

    ``aov_names()`` lists ``integrator.R/G/B/A`` plus the requested AOVs. An
    ``hdrfilm`` with ``pixel_format=rgb`` stores RGB, not the alpha channel, so
    a 7-wide image is RGB, ``depth.T``, and three albedo channels.
    """
    names = [str(name) for name in aov]
    if width == len(names):
        return {name: index for index, name in enumerate(names)}
    if width == 3 + len(names):
        return {name: 3 + index for index, name in enumerate(names)} | {"R": 0, "G": 1, "B": 2}
    without_alpha = [name for name in names if name != "integrator.A"]
    if width == len(without_alpha):
        return {name: index for index, name in enumerate(without_alpha)}
    extras = [name for name in names if not name.startswith("integrator.")]
    if width == 3 + len(extras):
        return {name: 3 + index for index, name in enumerate(extras)} | {"R": 0, "G": 1, "B": 2}
    mapped = {"R": 0, "G": 1, "B": 2}
    if "depth.T" in names and width > 3:
        mapped["depth.T"] = 3
    return mapped


@lru_cache(maxsize=2)
def _guided_denoiser(width: int, height: int):
    """One denoiser per film size. Building it takes 6-55 ms and using it about 1 ms."""
    import mitsuba as mi

    mi = mi.cuda_ad_rgb
    return mi.OptixDenoiser(mi.ScalarVector2u(width, height), albedo=True, normals=True)


def denoise_rgb(loaded, rgb: np.ndarray, albedo: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """OptiX-denoised radiance, guided by the albedo and normals of the same render."""
    import mitsuba as mi

    mi = mi.cuda_ad_rgb
    height, width = rgb.shape[:2]
    denoiser = _guided_denoiser(width, height)
    films = [mi.TensorXf(np.ascontiguousarray(film, dtype=np.float32)) for film in (rgb, albedo, normals)]
    restored = np.asarray(denoiser(*films, loaded.sensors()[0].world_transform().inverse()), dtype=np.float64)
    if not np.isfinite(restored).all():
        raise MitsubaStepError("reason=event_denoise_nonfinite")
    return np.maximum(restored, 0.0)


@_using_scene_variant
def render_rgb_products(
    scene: dict, spp: int, seed: int, *, denoise_intensity: bool = False, denoise_color: bool = False
) -> dict:
    """RGB, lens distance, albedo, and (when the AOV is on) world shading normals from the path-traced wrist scene.

    ``intensity`` is Rec. 709 luminance. ``denoise_intensity`` takes it from a denoised copy of
    the film, for the event cameras: when the view moves, the render noise of two 32 spp frames
    fires as many events as the motion. ``rgb`` is denoised only with ``denoise_color``, the cheap approximate
    render tier (``sensors.approximate_render: cheap``); the luminance then comes from the denoised colour.
    """

    try:
        if id(scene) not in _BOUND:
            load_bound_scene(scene)
        loaded, _params = _BOUND[id(scene)]
        with span("mi.render", spp=int(spp)):
            # Dispatch on the loaded scene. Switching the global variant per frame reloads Python plugins.
            raw = np.array(loaded.integrator().render(loaded, spp=int(spp), seed=int(seed)))
        aov = [str(name) for name in loaded.integrator().aov_names()]
        channels = rgb_channel_map(int(raw.shape[-1]), aov)
        LOGGER.info(
            f"event=rgb_channels width={raw.shape[-1]} "
            + " ".join(f"{name}={index}" for name, index in channels.items()),
        )
    except MitsubaStepError:
        raise
    except Exception as exc:
        text = str(exc).lower()
        if "out of memory" in text or "outofmemory" in text:
            raise MitsubaStepError(f"reason=mitsuba_oom detail={exc}") from exc
        raise MitsubaStepError(f"reason=mitsuba_reload_failed detail={exc}") from exc
    rgb = np.asarray(raw[:, :, :3], dtype=np.float64)
    distance = lens_distance(loaded.sensors()[0], raw[:, :, channels["depth.T"]]) if "depth.T" in channels else None
    albedo_rgb = None
    if all(name in channels for name in ALBEDO_NAMES):
        albedo_rgb = np.stack([raw[:, :, channels[name]] for name in ALBEDO_NAMES], axis=-1)
        albedo = albedo_rgb.mean(axis=-1)
    else:
        albedo = np.clip(rgb.mean(axis=-1), 0.0, 1.0)
        LOGGER.info("event=rgb_albedo source=rgb_mean")
    normals = None
    if all(name in channels for name in NORMAL_NAMES):
        normals = np.stack([raw[:, :, channels[name]] for name in NORMAL_NAMES], axis=-1).astype(np.float64)
    if denoise_color:
        if albedo_rgb is None or normals is None:
            raise MitsubaStepError("reason=color_denoise_guides_missing")
        with span("optix_denoise"):
            rgb = np.asarray(denoise_rgb(loaded, rgb, albedo_rgb, normals), dtype=np.float64)
    intensity = luminance(rgb)
    if denoise_intensity and not denoise_color:
        if albedo_rgb is None or normals is None:
            raise MitsubaStepError("reason=event_denoise_guides_missing")
        with span("optix_denoise"):
            # Events threshold scalar brightness. Give OptiX three identical luminance channels.
            gray = np.repeat(intensity[..., None], 3, axis=-1)
            intensity = luminance(denoise_rgb(loaded, gray, albedo_rgb, normals))
    LOGGER.info(
        f"event=rgb_products spp={int(spp)} seed={int(seed)} rgb={tuple(rgb.shape)} "
        f"denoise_intensity={int(denoise_intensity)} denoise_color={int(denoise_color)} "
        f"distance={None if distance is None else tuple(distance.shape)}",
    )
    return {
        "rgb": rgb.astype(np.float32),
        "distance_m": None if distance is None else distance.astype(np.float64),
        "albedo": np.asarray(albedo, dtype=np.float64),
        "intensity": intensity,
        "normals": normals,
    }


ITOF_AOVS = "depth:depth,albedo:albedo,sh_normal:sh_normal"

_ITOF: dict[int, dict] = {}
"""Per loaded RGB scene: the iToF camera, its traversed parameters and its AOV integrator. Reusing them lets the
``reuse_graph`` patch replay the recorded kernel; a new camera per call re-traced it (1.3 s per snapshot, measured
on kitchen1 2026-12-18)."""


@_using_scene_variant
def render_itof_samples(scene: dict, factor: int, seed: int) -> dict:
    """Lens distance, albedo and world normals of ``factor`` × ``factor`` point samples per wrist pixel.

    The camera is the scene's current wrist sensor with a film ``factor`` times larger, a box filter and one
    sample per sub-pixel, so every sub-pixel value is one ray's first hit, not an average. The physical iToF
    turns each sample into taps and box-averages the taps, which sums the returns of a pixel the way the
    sensor does. The pixel-averaged depth AOV instead gave one mean depth at an edge (sensor method audit,
    2026-12-18). Rendered on the loaded RGB scene, after ``apply_snapshot`` moved it to the centre view.
    """
    import mitsuba as mi

    from sensor_sim.sensors.mitsuba.variant import require_variant

    if int(factor) < 1:
        raise MitsubaStepError(f"reason=itof_subpixels factor={factor}")
    variant = scene_variant(scene)
    require_variant(variant)
    if id(scene) not in _BOUND:
        load_bound_scene(scene)
    loaded, _params = _BOUND[id(scene)]
    wrist_dict = scene["sensor"]
    width, height = int(wrist_dict["film"]["width"]), int(wrist_dict["film"]["height"])
    key = (width, height, int(factor), float(wrist_dict["fov"]), float(wrist_dict.get("near_clip", 0.01)))
    try:
        entry = _ITOF.get(id(scene))
        if entry is None or entry["key"] != key:
            # Mitsuba transforms do not deep-copy; only the film and sampler change, so copy those dicts.
            sensor_dict = dict(wrist_dict)
            sensor_dict["film"] = dict(wrist_dict["film"], width=width * int(factor), height=height * int(factor))
            sensor_dict["film"]["rfilter"] = {"type": "box"}
            sensor_dict["sampler"] = {"type": "independent", "sample_count": 1}
            with span("mi.load_dict", what="itof_sensor"):
                sensor = mi.load_dict(sensor_dict)
                integrator = mi.load_dict({"type": "aov", "aovs": ITOF_AOVS, "reuse_graph": True})
            entry = {"key": key, "sensor": sensor, "params": mi.traverse(sensor), "integrator": integrator}
            _ITOF[id(scene)] = entry
        else:
            # The bound wrist camera already holds this snapshot's centre view (``_push_pose``).
            entry["params"]["to_world"] = loaded.sensors()[0].world_transform()
            entry["params"].update()
        sensor, integrator = entry["sensor"], entry["integrator"]
        with span("mi.render", spp=1, what="itof"):
            raw = np.array(integrator.render(loaded, sensor, seed=int(seed), spp=1))
    except Exception as exc:
        text = str(exc).lower()
        if "out of memory" in text or "outofmemory" in text:
            raise MitsubaStepError(f"reason=mitsuba_oom detail={exc}") from exc
        raise MitsubaStepError(f"reason=itof_render_failed detail={exc}") from exc
    channels = rgb_channel_map(int(raw.shape[-1]), [str(name) for name in integrator.aov_names()])
    missing = [name for name in ("depth.T", *ALBEDO_NAMES, *NORMAL_NAMES) if name not in channels]
    if missing:
        raise MitsubaStepError(f"reason=itof_channels missing={','.join(missing)} width={raw.shape[-1]}")
    distance = lens_distance(sensor, raw[:, :, channels["depth.T"]])
    albedo = np.stack([raw[:, :, channels[name]] for name in ALBEDO_NAMES], axis=-1).mean(axis=-1)
    normals = np.stack([raw[:, :, channels[name]] for name in NORMAL_NAMES], axis=-1)
    LOGGER.info(f"event=itof_samples factor={int(factor)} film={width}x{height} samples={tuple(distance.shape)}")
    return {
        "distance_m": np.asarray(distance, dtype=np.float64),
        "albedo": np.asarray(albedo, dtype=np.float64),
        "normals": np.asarray(normals, dtype=np.float64),
        "factor": int(factor),
    }


def render_itof_phasor(
    scene: dict,
    *,
    frequencies_hz: tuple[float, ...],
    max_depth: int,
    spp: int,
    seed: int,
    light_offset_m: float,
) -> dict:
    """Per-pixel returned power and phasors of a point illuminator beside the lens (physical iToF, C1).

    Traces ``spp`` camera rays per wrist pixel, box-filtered, from the bound RGB scene's current wrist camera.
    At every surface vertex up to ``max_depth`` (Mitsuba's convention: 2 is direct light only, 3 adds one
    interreflection) it connects to an isotropic point light ``light_offset_m`` from the lens along the camera's
    x axis, tests visibility, and adds ``w = throughput x BSDF x cos / r^2 x pi`` with path length ``l`` from the
    lens to the light. ``w`` equals VisionSIM's ``albedo cos / d^2`` for a Lambertian first hit with the light at
    the lens. The NIR reflectance is assumed equal to the mean of the RGB BSDF value. Scene lights are not used:
    they add only the DC ambient term of the tap model. Returns ``power`` (H x W), ``real`` and ``imag``
    (F x H x W) of ``sum w e^{i 2 pi f l / c}``, the first-hit diffuse ``albedo`` and mean first-hit ``distance_m``
    from the lens (0 where nothing was hit).
    """
    from sensor_sim.sensors.mitsuba.variant import require_variant

    if int(max_depth) < 2 or int(spp) < 1:
        raise MitsubaStepError(f"reason=itof_phasor max_depth={max_depth} spp={spp}")
    require_variant(scene_variant(scene))
    if id(scene) not in _BOUND:
        load_bound_scene(scene)
    loaded, _params = _BOUND[id(scene)]
    try:
        out = trace_itof_phasor(
            loaded,
            loaded.sensors()[0],
            frequencies_hz=frequencies_hz,
            max_depth=max_depth,
            spp=spp,
            seed=seed,
            light_offset_m=light_offset_m,
        )
    except MitsubaStepError:
        raise
    except Exception as exc:
        text = str(exc).lower()
        if "out of memory" in text or "outofmemory" in text:
            raise MitsubaStepError(f"reason=mitsuba_oom detail={exc}") from exc
        raise MitsubaStepError(f"reason=itof_phasor_failed detail={exc}") from exc
    LOGGER.info(
        f"event=itof_phasor film={out['power'].shape[1]}x{out['power'].shape[0]} spp={int(spp)} "
        f"max_depth={int(max_depth)} frequencies_hz={','.join(str(int(f)) for f in frequencies_hz)}"
    )
    return out


def _phasor_paths(loaded, sensor, seed, lens, light, width, height, spp, frequencies_hz, max_depth):
    """Per-sample phasor sums of ``trace_itof_phasor``. Pure Dr.Jit, so ``dr.freeze`` can record and replay it."""
    import drjit as dr
    import mitsuba as mi

    from sensor_sim.sensors.itof_phasor import SPEED_OF_LIGHT

    count = width * height * spp
    index = dr.arange(mi.UInt32, count)
    rng = mi.PCG32(size=count, initstate=index, initseq=mi.UInt64(seed))
    pixel = index // spp
    position = mi.Vector2f(mi.Float(pixel % width), mi.Float(pixel // width)) + mi.Vector2f(
        rng.next_float32(), rng.next_float32()
    )
    aperture = mi.Point2f(rng.next_float32(), rng.next_float32())
    ray, _ = sensor.sample_ray(0.0, rng.next_float32(), position / mi.Vector2f(width, height), aperture)
    context = mi.BSDFContext()
    throughput = mi.Spectrum(1.0)
    active = mi.Bool(True)
    length = mi.Float(0.0)
    previous = mi.Point3f(lens)
    power = mi.Float(0.0)
    real = [mi.Float(0.0) for _ in frequencies_hz]
    imag = [mi.Float(0.0) for _ in frequencies_hz]
    albedo = mi.Float(0.0)
    first = mi.Float(0.0)
    for depth in range(max_depth - 1):
        si = loaded.ray_intersect(ray, active)
        active &= si.is_valid()
        length += dr.select(active, dr.norm(si.p - previous), 0.0)
        previous = mi.Point3f(si.p)
        bsdf = si.bsdf(ray)
        if depth == 0:
            first = dr.select(active, length, 0.0)
            albedo = dr.select(active, dr.mean(bsdf.eval_diffuse_reflectance(si, active)), 0.0)
        towards = light - si.p
        squared = dr.squared_norm(towards)
        distance = dr.sqrt(squared)
        direction = towards / distance
        visible = active & ~loaded.ray_test(si.spawn_ray_to(light), active)
        value = bsdf.eval(context, si, si.to_local(direction), visible)
        weight = dr.select(visible, dr.mean(throughput * value) * dr.pi / squared, 0.0)
        power += weight
        total = length + distance
        for k, frequency in enumerate(frequencies_hz):
            angle = (2.0 * dr.pi * float(frequency) / SPEED_OF_LIGHT) * total
            real[k] += weight * dr.cos(angle)
            imag[k] += weight * dr.sin(angle)
        if depth + 2 < max_depth:
            sample, sample_weight = bsdf.sample(
                context, si, rng.next_float32(), mi.Point2f(rng.next_float32(), rng.next_float32()), active
            )
            throughput *= sample_weight
            active &= dr.any(dr.mean(sample_weight) > 0.0)
            ray = si.spawn_ray(si.to_world(sample.wo))
    return power, real, imag, albedo, first


_FROZEN_PHASOR: dict = {}
"""``dr.freeze`` of ``_phasor_paths``, made once. Tracing the scene's BSDF calls cost 0.8 s per snapshot on kitchen1
even with every kernel cached (2026-12-18); the frozen function replays the recording instead."""


def trace_itof_phasor(loaded, sensor, *, frequencies_hz, max_depth, spp, seed, light_offset_m) -> dict:
    """The tracer of ``render_itof_phasor`` on a loaded ``mi.Scene`` and sensor (``cuda_ad_rgb``)."""
    import drjit as dr
    import mitsuba as mi

    size = sensor.film().crop_size()
    width, height = int(size[0]), int(size[1])
    to_world = sensor.world_transform()
    lens = mi.Point3f(to_world @ mi.Point3f(0.0, 0.0, 0.0))
    side = dr.normalize(to_world @ mi.Vector3f(1.0, 0.0, 0.0))
    forward = dr.normalize(to_world @ mi.Vector3f(0.0, 0.0, 1.0))
    # The emitter sits on the camera's front face, NEAR_CLIP_M ahead of the lens: the wrist camera's lens point lies
    # inside the hand mesh (93 % of shadow rays to it were blocked on kitchen1, 2026-12-18), and camera rays only
    # leave it because they start on the near-clip plane.
    light = mi.Point3f(lens + forward * NEAR_CLIP_M + side * float(light_offset_m))
    # Values that change every snapshot enter as opaque variables, not literals, so the recording is reused.
    dr.make_opaque(lens, light)
    seed_value = dr.opaque(mi.UInt32, int(seed))
    if "function" not in _FROZEN_PHASOR:
        _FROZEN_PHASOR["function"] = dr.freeze(_phasor_paths)
    arguments = (
        loaded,
        sensor,
        seed_value,
        lens,
        light,
        width,
        height,
        int(spp),
        tuple(frequencies_hz),
        int(max_depth),
    )
    with span("mi.render", spp=int(spp), what="itof_phasor"):
        try:
            power, real, imag, albedo, first = _FROZEN_PHASOR["function"](*arguments)
        except Exception as exc:  # a frozen function that cannot record falls back to tracing every call
            LOGGER.info(f"event=itof_phasor_unfrozen detail={type(exc).__name__}")
            power, real, imag, albedo, first = _phasor_paths(*arguments)
        dr.eval(power, real, imag, albedo, first)

    def per_pixel(values) -> np.ndarray:
        return np.asarray(values, dtype=np.float64).reshape(height, width, int(spp)).mean(axis=-1)

    hits = np.asarray(first, dtype=np.float64).reshape(height, width, int(spp))
    hit_count = (hits > 0.0).sum(axis=-1)
    return {
        "power": per_pixel(power),
        "real": np.stack([per_pixel(values) for values in real]),
        "imag": np.stack([per_pixel(values) for values in imag]),
        "albedo": per_pixel(albedo),
        "distance_m": np.where(hit_count > 0, hits.sum(axis=-1) / np.maximum(hit_count, 1), 0.0),
        "frequencies_hz": tuple(float(f) for f in frequencies_hz),
    }


def _install_instance(scene: dict, key: str, bsdf: dict) -> None:
    import mitsuba as mi

    group = f"grp_{key}"
    existing = scene.get(key)
    if isinstance(existing, dict) and existing.get("type") == "instance" and group in scene:
        scene[group]["mesh"]["bsdf"] = bsdf
        return
    scene[group] = {"type": "shapegroup", "mesh": {"type": "cube", "bsdf": bsdf}}
    scene[key] = {
        "type": "instance",
        "to_world": mi.ScalarTransform4f(),
        "shapegroup": {"type": "ref", "id": group},
    }


def _push_pose(scene: dict, snapshot: dict) -> None:
    """Write instance and sensor transforms on the loaded scene. No ``load_dict``."""
    import mitsuba as mi

    bound = _BOUND.get(id(scene))
    if bound is None:
        return
    params = bound[1]
    if "goal_transform" in snapshot:
        params["goal_outline.to_world"] = getattr(mi, scene_variant(scene)).Transform4f(snapshot["goal_transform"])
    wrist = snapshot["wrist_camera"]
    params["sensor.to_world"] = getattr(mi, scene_variant(scene)).Transform4f.look_at(
        origin=list(wrist["origin_m"]),
        target=list(wrist["target_m"]),
        up=list(wrist["up"]),
    )
    origin = np.asarray(wrist["origin_m"], dtype=np.float64)
    forward = np.asarray(wrist["target_m"], dtype=np.float64) - origin
    forward = forward / np.linalg.norm(forward)
    _write_arm(scene, snapshot, origin, forward, bound=True, params=params)
    pose = np.asarray(snapshot["t_matrix"], dtype=np.float64)
    if id(scene) in _TEE_MESH:
        stem = pose
        bar = _hidden_cube()
    else:
        stem, bar = _t_piece_matrices(pose)
    if "dyn_t_stem.to_world" in params:
        params["dyn_t_stem.to_world"] = getattr(mi, scene_variant(scene)).Transform4f(stem)
    if "dyn_t_bar.to_world" in params:
        params["dyn_t_bar.to_world"] = getattr(mi, scene_variant(scene)).Transform4f(bar)
    with span("params.update"):
        params.update()


def _hidden_cube() -> np.ndarray:
    """A cube parked under the floor so it cannot cover the wrist lens."""
    hidden = np.diag([1e-4, 1e-4, 1e-4, 1.0])
    hidden[2, 3] = -10.0
    return hidden


def _occludes_wrist(rows, origin: np.ndarray, forward: np.ndarray) -> bool:
    """True when the 4 cm proxy cube crosses the first 15 cm of the wrist ray."""
    center = np.asarray(rows, dtype=np.float64)[:3, 3]
    along = float(np.dot(center - origin, forward))
    if along < 0.0 or along > 0.15:
        return False
    closest = origin + along * forward
    return float(np.linalg.norm(center - closest)) < CUBE_HALF_M * np.sqrt(3.0)


def link_cube_matrix(rows) -> np.ndarray:
    """A 4 cm cube at the link origin.

    A Mitsuba cube is ``[-1, 1]``. Using the link matrix alone would make a
    2 m cube and bury the wrist camera.
    """
    pose = np.asarray(rows, dtype=np.float64)
    local = np.diag([CUBE_HALF_M, CUBE_HALF_M, CUBE_HALF_M, 1.0])
    return pose @ local


def _t_piece_matrices(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A stem along the T's local X and a crossbar at its far end.

    A Mitsuba cube is ``[-1, 1]`` on each axis, so the diagonal is the half-size.
    """
    stem = np.eye(4, dtype=np.float64)
    stem[:3, :3] = np.diag([0.02, 0.006, 0.004])
    stem[:3, 3] = (0.0, 0.0, 0.004)
    bar = np.eye(4, dtype=np.float64)
    bar[:3, :3] = np.diag([0.006, 0.018, 0.004])
    bar[:3, 3] = (0.018, 0.0, 0.004)
    tilt = plate_tilt()
    return pose @ tilt @ stem, pose @ tilt @ bar


def write_stokes(denoised, exr_path):
    import mitsuba as mi

    with span("exr_write"):
        Path(exr_path).parent.mkdir(parents=True, exist_ok=True)
        mi.Bitmap(np.ascontiguousarray(denoised, dtype=np.float32), channel_names=list(CHANNEL_NAMES)).write(
            str(exr_path)
        )
