"""Screen linear film on diffuse backing from either side under a white dome."""

import json

import numpy as np

from sensor_sim.sensors.mitsuba.variant import require_variant


def coupon(axis, side, backing):
    import mitsuba as mi

    transform = mi.ScalarTransform4f
    scene = {
        "type": "scene",
        "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 8}},
        "sensor": {
            "type": "perspective",
            "fov": 8,
            "to_world": transform.look_at(origin=[0, 0, side], target=[0, 0, 0], up=[0, 1, 0]),
            "film": {"type": "hdrfilm", "width": 64, "height": 64, "rfilter": {"type": "box"}},
        },
        "environment": {"type": "constant", "radiance": 1.0},
    }
    if axis is not None:
        scene["film_sheet"] = {"type": "rectangle", "bsdf": {"type": "polarizer", "theta": float(axis)}}
    if backing:
        scene["base"] = {
            "type": "rectangle",
            "to_world": transform.translate([0, 0, -side * 0.0001]),
            "bsdf": {"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": 0.55}},
        }
    data = np.asarray(mi.render(mi.load_dict(scene), spp=32, seed=14))
    mean = data.mean((0, 1))
    return {
        "axis": axis,
        "side": side,
        "backing": backing,
        "s0": mean[3:6].tolist(),
        "s1_s0": float(mean[6:9].mean() / mean[3:6].mean()),
        "s2_s0": float(mean[9:12].mean() / mean[3:6].mean()),
    }


if __name__ == "__main__":
    require_variant()
    print(json.dumps([coupon(a, s, b) for s in (1, -1) for b in (False, True) for a in (None, 0, 90)]))
