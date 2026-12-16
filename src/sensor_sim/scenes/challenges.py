"""Perceptual challenges: one change to the scene that should defeat some sensors and not others.

A challenge changes what every sensor sees and nothing about the physics, so the
same seed gives the same start pose and the same demo. ``sensors.challenge`` applies
one to a whole run (demos and evals); ``eval.challenge`` shows it only at eval.

- ``camouflage``: the T is matte in the counter's own colour. RGB keeps only shading and
  shadow edges. Depth (iToF, stereo) and the T's edges in motion (events) remain.
- ``dim``: every light is scaled by ``DIM_FACTOR`` and the camera's exposure is limited, so physical
  RGB and stereo collect about 3 electrons per film pixel. Event cameras lose contrast above their
  noise. iToF brings its own light. Polarization has no sensor noise yet (docs/sensors.md), so its
  result here is too good.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sensor_sim.errors import ClosedLoopError
from sensor_sim.scenes.reduced import CELLS

MATERIAL_CHALLENGES = ("matte", "glossy", "clear")
PRELIMINARY_CHALLENGES = ("camouflage", "dim")
CHALLENGES = (*CELLS, *PRELIMINARY_CHALLENGES, "light-transition", *MATERIAL_CHALLENGES)
DIM_FACTOR = 0.005
DIM_MAX_E_PER_UNIT = 2000.0
"""Longest camera exposure in the dim room: about 3 electrons per film pixel from the counter (assumed)."""
PATCH_M = 0.1
EVAL_ONLY = ("camouflage", "light-transition", *MATERIAL_CHALLENGES)
"""Challenges that a policy trained in the nominal scene can be shown. ``dim`` is not one: images are
in radiance units, so its inputs would be 200 times smaller, which tests the scaling, not the sensor."""


def require_challenge(name: str) -> None:
    if name and name not in CHALLENGES:
        raise ClosedLoopError(f"reason=unknown_challenge name={name} known={','.join(CHALLENGES)}")


def dim_lighting(lighting: dict, factor: float = DIM_FACTOR) -> dict:
    """A ``lighting.json`` record with every radiance scaled by ``factor``."""
    return {
        **lighting,
        "environment_radiance": float(lighting.get("environment_radiance", 1.0)) * factor,
        "panels": [{**panel, "radiance": float(panel["radiance"]) * factor} for panel in lighting.get("panels") or []],
    }


def surface_bsdf(scene: dict, shape_id: str, position: np.ndarray) -> dict:
    """The matte color of a room shape at ``position`` (world, on its surface), for the camouflaged T.

    A textured surface gives the mean color of the ``PATCH_M`` square around the position.
    """
    node = scene[shape_id]
    mesh = scene[node["shapegroup"]["id"]]["mesh"] if node.get("type") == "instance" else node
    bsdf = mesh["bsdf"]
    if bsdf.get("type") == "twosided":
        bsdf = bsdf["bsdf"]
    reflectance = bsdf.get("reflectance") or {}
    if bsdf.get("type") == "diffuse" and reflectance.get("type") == "bitmap":
        color = _texture_color(
            Path(mesh["filename"]), Path(reflectance["filename"]), np.asarray(position), node.get("to_world")
        )
        return {"type": "diffuse", "reflectance": {"type": "rgb", "value": color}}
    if bsdf.get("type") != "diffuse" or reflectance.get("type") != "rgb":
        raise ClosedLoopError(f"reason=camouflage_needs_plain_diffuse shape={shape_id} bsdf={bsdf}")
    return {"type": "diffuse", "reflectance": dict(reflectance)}


def _texture_color(ply: Path, image: Path, position: np.ndarray, transform=None) -> list[float]:
    """Mean linear color of an sRGB texture over the horizontal patch of a mesh around ``position``."""
    from PIL import Image

    from sensor_sim.utils.mesh_io import read_ply_mesh

    mesh = read_ply_mesh(ply)
    faces = np.array([[corner[0] for corner in face] for face in mesh["corners"]])
    points = mesh["vertices"]
    if transform is not None:
        matrix = np.asarray(transform.matrix)
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
    a, b, c = (points[faces[:, i]] for i in range(3))
    uv = mesh["texcoords"][faces]
    encoded = np.asarray(Image.open(image).convert("RGB"), dtype=np.float64) / 255.0
    linear = np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)
    height, width = linear.shape[:2]
    ab, ac = b - a, c - a
    area = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]
    level = np.abs(area) > 1e-14
    colors = []
    for offset in np.stack(np.meshgrid(*[np.linspace(-PATCH_M / 2, PATCH_M / 2, 21)] * 2), axis=-1).reshape(-1, 2):
        ap = position[:2] + offset - a[:, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (ap[:, 0] * ac[:, 1] - ac[:, 0] * ap[:, 1]) / area
            v = (ab[:, 0] * ap[:, 1] - ap[:, 0] * ab[:, 1]) / area
        z = a[:, 2] + u * ab[:, 2] + v * ac[:, 2]
        under = np.flatnonzero(level & (u >= 0) & (v >= 0) & (u + v <= 1) & (np.abs(z - position[2]) < 0.005))
        if len(under):
            index = under[0]
            s, t = uv[index, 0] + u[index] * (uv[index, 1] - uv[index, 0]) + v[index] * (uv[index, 2] - uv[index, 0])
            colors.append(linear[min(int(t * height), height - 1), min(int(s * width), width - 1)])
    if not colors:
        raise ClosedLoopError(f"reason=camouflage_surface_missing mesh={ply.name} position={position.tolist()}")
    return [round(float(value), 4) for value in np.mean(colors, axis=0)]


def material_challenge(name: str) -> dict | None:
    albedo = {"type": "rgb", "value": [0.8, 0.35, 0.1]}
    return {
        "matte": {"type": "diffuse", "reflectance": albedo},
        "glossy": {"type": "pplastic", "diffuse_reflectance": albedo, "alpha": 0.04, "int_ior": 1.5},
        "clear": {"type": "dielectric", "int_ior": 1.5, "ext_ior": 1.0},
    }.get(name)


def light_transition(physics_step: int) -> float:
    """Scale scene radiance from 1 to 0.1 during control steps 20–24."""
    from sensor_sim.envs.timing import CONTROL_TICKS

    fraction = min(1.0, max(0.0, (physics_step / CONTROL_TICKS - 20) / 4))
    return 1.0 - 0.9 * fraction
