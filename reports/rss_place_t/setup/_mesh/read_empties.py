
import json, sys
from pathlib import Path
import bpy
import numpy as np
names = ("place_t_base", "place_t_goal", "place_t_t", "place_t_goal_pose")
out = {}
for name in names:
    obj = bpy.data.objects.get(name)
    if obj is None:
        if name == "place_t_goal_pose":
            continue
        raise SystemExit(f"reason=empty_missing name={name}")
    loc, rot, scale = obj.matrix_world.decompose()
    out[name] = {
        "location": [loc.x, loc.y, loc.z],
        "yaw": rot.to_euler("XYZ").z,
        "scale": [scale.x, scale.y, scale.z],
    }
destination = Path(sys.argv[sys.argv.index("--") + 1])
arm = bpy.data.objects["place_t_base"]
counted = arm.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
vertices = np.array([arm.matrix_world @ vertex.co for vertex in counted.vertices], dtype=np.float64)
arm.to_mesh_clear()
np.savez_compressed(destination.with_suffix(".npz"), vertices=vertices)
destination.write_text(json.dumps(out), encoding="utf-8")
print("event=place_setup_read", flush=True)
