"""Bake one procedural material. Used by the unit test. Does not touch room blends."""

from __future__ import annotations

import sys
from pathlib import Path

import bpy

destination = Path(sys.argv[-1])
bpy.ops.mesh.primitive_plane_add()
obj = bpy.context.active_object
material = bpy.data.materials.new("probe")
material.use_nodes = True
nodes = material.node_tree.nodes
links = material.node_tree.links
nodes.clear()
output = nodes.new("ShaderNodeOutputMaterial")
bsdf = nodes.new("ShaderNodeBsdfPrincipled")
ramp = nodes.new("ShaderNodeValToRGB")
noise = nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 6.0
links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
obj.data.materials.append(material)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project()
bpy.ops.object.mode_set(mode="OBJECT")
image = bpy.data.images.new("probe_DIFFUSE", 64, 64)
tex = nodes.new("ShaderNodeTexImage")
tex.image = image
nodes.active = tex
bpy.context.scene.render.engine = "CYCLES"
bpy.context.scene.cycles.device = "CPU"
bpy.context.scene.cycles.samples = 1
bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"})
image.filepath_raw = str(destination)
image.file_format = "PNG"
image.save()
print(f"event=probe_bake path={destination}", flush=True)
