"""Optical bench. Polarized backlight and a lossless half-wave T, no silhouette injection."""

import json

import numpy as np

from sensor_sim.sensors.mitsuba.variant import require_variant


def render(x, angle, side, present, seed):
    import mitsuba as mi

    t = mi.ScalarTransform4f
    scene = dict(
        type="scene",
        integrator=dict(type="stokes", integrator=dict(type="path", max_depth=8, rr_depth=8)),
        sensor=dict(
            type="perspective",
            fov=35,
            to_world=t.look_at(origin=[side, 0, 0.22], target=[0, 0, 0], up=[0, 1, 0]),
            film=dict(type="hdrfilm", width=128, height=128, rfilter=dict(type="box")),
        ),
        light=dict(type="rectangle", to_world=t.translate([0, 0, -0.002]), emitter=dict(type="area", radiance=1.0)),
        polarizing_sheet=dict(
            type="rectangle", to_world=t.translate([0, 0, -0.001]), bsdf=dict(type="polarizer", theta=0.0)
        ),
    )
    if present:
        pose = t.translate([x, 0, 0.012]) @ t.rotate([0, 0, 1], angle)
        for name, y, w, h in [("stem", -0.002, 0.0075, 0.018), ("bar", 0.022, 0.025, 0.006)]:
            scene[name] = dict(
                type="rectangle",
                to_world=pose @ t.translate([0, y, 0]) @ t.scale([w, h, 1]),
                bsdf=dict(type="retarder", theta=45.0, delta=180.0),
            )
    return np.array(mi.render(mi.load_dict(scene), seed=seed, spp=32))


def main():
    require_variant()
    for side in [0.0, 0.12]:
        for i, (x, angle) in enumerate([(-0.025, -15.0), (0.0, 0.0), (0.025, 15.0), (0.0, 45.0), (0.0, 90.0)]):
            a, b = [render(x, angle, side, present, 411 + i) for present in [False, True]]

            def linear(data):
                return np.stack([data[..., k : k + 3].mean(-1) / data[..., 3:6].mean(-1) for k in (6, 9)])

            gap = np.linalg.norm(linear(a) - linear(b), axis=0)
            assert np.isfinite(gap).all()
            print(
                json.dumps(
                    dict(
                        side=side,
                        angle=angle,
                        x=x,
                        rgb=float(abs(a[..., :3] - b[..., :3]).max()),
                        s0=float(abs(a[..., 3:6] - b[..., 3:6]).max()),
                        pixels=int((gap > 0.3).sum()),
                        peak=float(gap.max()),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
