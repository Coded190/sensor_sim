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

from sensor_sim.errors import ClosedLoopError

CHALLENGES = ("camouflage", "dim")
DIM_FACTOR = 0.005
DIM_MAX_E_PER_UNIT = 2000.0
"""Longest camera exposure in the dim room: about 3 electrons per film pixel from the counter (assumed)."""
EVAL_ONLY = ("camouflage",)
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


def surface_bsdf(scene: dict, shape_id: str) -> dict:
    """The material of a room shape in a scene dict, for the camouflaged T."""
    node = scene[shape_id]
    mesh = scene[node["shapegroup"]["id"]]["mesh"] if node.get("type") == "instance" else node
    bsdf = mesh["bsdf"]
    reflectance = bsdf.get("reflectance") or {}
    if bsdf.get("type") != "diffuse" or reflectance.get("type") != "rgb":
        raise ClosedLoopError(f"reason=camouflage_needs_plain_diffuse shape={shape_id} bsdf={bsdf}")
    return {"type": "diffuse", "reflectance": dict(reflectance)}
