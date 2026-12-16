"""Development coupon. Isolate edge cues from raising an axis-rotated film tile."""

import json

import numpy as np

from sensor_sim.sensors.mitsuba.variant import require_variant


def render(height_mm, degrees, axis, seed):
    import mitsuba as mi

    transform = mi.ScalarTransform4f
    angle = np.radians(degrees)
    height = height_mm / 1000
    scene = {
        "type": "scene",
        "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 12}},
        "sensor": {
            "type": "perspective",
            "fov": 23,
            "to_world": transform.look_at(
                origin=[0, -0.3 * np.sin(angle), 0.3 * np.cos(angle)], target=[0, 0, 0], up=[0, 1, 0]
            ),
            "film": {"type": "hdrfilm", "width": 256, "height": 256, "rfilter": {"type": "box"}},
        },
        "environment": {"type": "constant", "radiance": 0.6},
    }
    diffuse = {"type": "diffuse", "reflectance": 0.55}
    scene["base"] = {"type": "rectangle", "bsdf": diffuse}
    # Partition the film plane into disjoint rectangles around a 40 mm square.
    for i, (x, y, w, h) in enumerate(
        [(0, 0, 0.02, 0.02), (-0.51, 0, 0.49, 1), (0.51, 0, 0.49, 1), (0, 0.51, 0.02, 0.49), (0, -0.51, 0.02, 0.49)]
    ):
        scene[f"film{i}"] = {
            "type": "rectangle",
            "to_world": transform.translate([x, y, 0.0006 + (0 if i else height)]) @ transform.scale([w, h, 1]),
            "bsdf": {"type": "polarizer", "theta": float(0 if i else axis)},
        }
    if height:
        scene["tile"] = {
            "type": "cube",
            "bsdf": diffuse,
            "to_world": transform.translate([0, 0, height / 2]) @ transform.scale([0.02, 0.02, height / 2]),
        }
    data = np.asarray(mi.render(mi.load_dict(scene), spp=32, seed=seed))[:, :, 3:12].copy()
    return data.reshape(128, 2, 128, 2, 3, 3).mean((1, 3, 5))


def main():
    require_variant()
    for view in (0, 45):
        blank = render(0, view, 0, 14)
        repeat = render(0, view, 0, 15)
        y, x = np.indices((128, 128))
        roi = (abs(x - 64) < 35) & (abs(y - 64) < 35)
        for height in (0, 1, 3, 6, 12):
            frame = render(height, view, 90, 14)

            def center(a):
                v = a[59:69, 59:69].mean((0, 1))
                return v[1:] / v[0]

            def residual(a, mask, q, ref=blank):
                return float(np.quantile(abs(a[:, :, 0] - ref[:, :, 0])[mask], q) / ref[:, :, 0][mask].mean())

            print(
                json.dumps(
                    dict(
                        view=view,
                        height_mm=height,
                        vector_gap=float(np.linalg.norm(center(frame) - center(blank))),
                        s0_residual95=residual(frame, roi, 0.95),
                        noise99=residual(repeat, roi, 0.99),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
