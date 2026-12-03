"""Per-pixel filter parameters from a VisionSim material-id map and the USD manifest.

Conductors use the bundle's normal-incidence reflectance when it is present.
The USD adapter otherwise labels conductors ``aluminum_fallback`` and does not
store eta or k, so those pixels use one Rec.709 luma of aluminum's
normal-incidence reflectance. Dielectrics use the bundle IOR, or 1.5 when the
adapter stored the fallback. Diffuse and plastic stay at metalness 0.
"""

from __future__ import annotations

import re

import numpy as np

from sensor_sim.scene_gen.usd_to_mitsuba import POLARIZATION_CONDUCTOR, POLARIZATION_DIELECTRIC

# ((eta-1)^2 + k^2) / ((eta+1)^2 + k^2) on a typical sRGB aluminum table
# (eta 1.35, 0.97, 0.61; k 7.47, 6.40, 5.30), then 0.2126 R + 0.7152 G + 0.0722 B.
ALUMINUM_R0 = 0.912150
REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def filter_parameters(record: dict) -> dict:
    """Metalness, IOR, and conductor r0 for one manifest material."""
    kind = str(record.get("polarization_class") or "")
    if kind == POLARIZATION_CONDUCTOR:
        authored = record.get("r0")
        source = "authored" if authored is not None else "aluminum_fallback"
        r0 = float(authored) if authored is not None else ALUMINUM_R0
        return {"metalness": 1.0, "ior": 1.5, "r0": r0, "r0_source": source, "class": kind}
    if kind == POLARIZATION_DIELECTRIC:
        ior = float(record.get("ior") or 1.5)
        return {"metalness": 0.0, "ior": ior, "r0": 0.0, "r0_source": "dielectric", "class": kind}
    return {"metalness": 0.0, "ior": 1.5, "r0": 0.0, "r0_source": "unpolarized_lobe", "class": kind or "diffuse"}


def _leaf(material_id: str) -> str:
    return material_id.rsplit("__materials_", 1)[-1]


def _stem(name: str) -> str:
    return re.sub(r"_\d+$", "", name.replace(".", "_"))


def records_by_blender_name(blender_names: list[str], manifest_materials: list[dict], extras: dict[str, dict] | None = None) -> dict[str, dict]:
    """Match a VisionSim material name to one bundle record.

    Blender writes ``shader_metal.016``. The USD id leaf is
    ``shader_metal_016``, and those numbers are not the same slot. An exact
    leaf wins. Otherwise the name's stem is used when every bundle record of
    that stem has one polarization class. Arm visuals (``dyn_``) stay diffuse.
    """
    by_leaf: dict[str, dict] = {}
    by_stem: dict[str, list[dict]] = {}
    for item in manifest_materials:
        leaf = _leaf(str(item.get("id", "")))
        by_leaf[leaf] = item
        by_stem.setdefault(_stem(leaf), []).append(item)
    found: dict[str, dict] = dict(extras or {})
    for name in blender_names:
        key = name.replace(".", "_")
        exact = by_leaf.get(key)
        if exact is not None:
            found[name] = exact
            continue
        group = by_stem.get(_stem(name), [])
        classes = {str(item.get("polarization_class") or "") for item in group}
        if len(classes) == 1 and group:
            found[name] = group[0]
            continue
        if name.startswith("dyn_"):
            found[name] = {"polarization_class": "depolarizing_approximation", "id": name}
    return found


def parameter_images(
    material_index: np.ndarray,
    names_by_index: dict[int, str],
    materials_by_name: dict[str, dict],
) -> dict[str, np.ndarray]:
    """Broadcast one material's parameters onto every pixel with that pass index.

    ``unmatched_fraction`` is the fraction of non-zero indices whose name is
    absent from ``materials_by_name``. Those pixels stay dielectric IOR 1.5
    with metalness 0.
    """
    index = np.rint(np.asarray(material_index)[..., 0] if np.asarray(material_index).ndim == 3 else material_index).astype(np.int64)
    metalness = np.zeros(index.shape, dtype=np.float32)
    ior = np.full(index.shape, 1.5, dtype=np.float32)
    r0 = np.zeros(index.shape, dtype=np.float32)
    nonzero = index > 0
    unmatched = 0
    for value in np.unique(index):
        if int(value) == 0:
            continue
        name = names_by_index.get(int(value))
        record = materials_by_name.get(name or "")
        if record is None:
            unmatched += int(np.count_nonzero(index == value))
            continue
        params = filter_parameters(record)
        mask = index == value
        metalness[mask] = params["metalness"]
        ior[mask] = params["ior"]
        r0[mask] = params["r0"]
    covered = int(np.count_nonzero(nonzero))
    return {
        "metalness": metalness,
        "ior": ior,
        "r0": r0,
        "unmatched_pixels": unmatched,
        "labeled_pixels": covered,
        "unmatched_fraction": (unmatched / covered) if covered else 0.0,
    }
