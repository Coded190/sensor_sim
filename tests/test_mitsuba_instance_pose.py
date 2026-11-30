"""An instance pose updates without load_dict, and the aluminum T returns S1."""

import numpy as np
import mitsuba as mi

from sensor_sim.policy.mitsuba_step import _t_piece_matrices, ensure_dynamic, load_bound_scene
from sensor_sim.scene_gen.indoor_mitsuba import require_variant


def test_instance_move_changes_the_image_and_aluminum_has_s1():
    require_variant()
    scene = {
        "type": "scene",
        "integrator": {"type": "stokes", "integrator": {"type": "path", "max_depth": 3}},
        "sensor": {
            "type": "perspective",
            "fov": 40,
            "to_world": mi.ScalarTransform4f.look_at(origin=[0, -2, 0.6], target=[0, 0, 0.2], up=[0, 0, 1]),
            "sampler": {"type": "independent"},
            "film": {"type": "hdrfilm", "width": 24, "height": 24, "pixel_format": "rgb", "rfilter": {"type": "box"}},
        },
        "light": {"type": "constant", "radiance": {"type": "rgb", "value": 1.0}},
    }
    ensure_dynamic(scene, [])
    assert scene["grp_dyn_t_stem"]["mesh"]["bsdf"]["material"] == "Al"
    stem, _bar = _t_piece_matrices(np.eye(4))
    assert abs(stem[1, 2]) > 0.002
    pose = np.eye(4)
    pose[:3, :3] = np.diag([0.15, 0.04, 0.08])
    pose[:3, 3] = (0.0, 0.0, 0.2)
    scene["dyn_t_stem"]["to_world"] = mi.ScalarTransform4f(pose)
    scene["dyn_t_bar"]["to_world"] = mi.ScalarTransform4f.translate([0, 0, -20]) @ mi.ScalarTransform4f.scale(0.01)
    loaded = load_bound_scene(scene)
    params = mi.traverse(loaded)
    before = np.array(mi.render(loaded, spp=8, seed=1))
    assert before.shape[2] == 15
    assert float(np.max(np.abs(before[:, :, 6:9]))) > 0.0
    params["dyn_t_stem.to_world"] = mi.Transform4f(np.array([[0.15, 0, 0, 6], [0, 0.04, 0, 0], [0, 0, 0.08, 0.2], [0, 0, 0, 1]], dtype=np.float32))
    params.update()
    after = np.array(mi.render(loaded, spp=8, seed=1))
    assert float(np.mean(np.abs(before - after))) > 0.0
