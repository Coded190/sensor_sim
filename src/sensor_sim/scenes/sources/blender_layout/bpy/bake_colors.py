"""Bake the color of one Blender object to a texture. ``export_bundle.py`` imports this inside Blender.

The room renders matte, so the color is the share of the light that the surface reflects in any way:
Cycles' diffuse, glossy and transmission color passes added up. That works for any node graph (groups,
mixes, procedural patterns) and keeps metals, whose diffuse color is black.

Glass is the exception: it stays see-through (``_glass``), with Blender's tint and index of refraction.
"""

from __future__ import annotations

import bpy
import numpy as np

TEXEL_M = 0.004
MIN_PX, MAX_PX = 32, 1024
MARGIN_PX = 4
SAMPLES = 4
UNIFORM_STD = 0.01
"""An image that varies less than this (linear, every channel) is stored as one color."""
MAX_ALBEDO = 0.9
"""Nothing matte reflects more. White Blender materials would brighten a closed room without end."""
DEFAULT_COLOR = (0.8, 0.8, 0.8, 1.0)
"""Blender's own color for a surface without a material."""
GLASS_MIN = 0.3
"""A material is glass when it transmits at least this share of the light, and twice what it scatters."""
BLACK_MAX = 0.05
GLASS_IOR = 1.5
FLAT_SCALE = 1e-3
BAKE_UV = "sensor_sim_bake"
THREADS = 8


def _flat_copy(obj, ratio: float):
    """A mesh object with the modifiers and the simplification applied, and the materials of ``obj``."""

    def evaluated(source):
        graph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(
            source.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph
        )

    copy = bpy.data.objects.new("bake", evaluated(obj))
    copy.matrix_world = obj.matrix_world
    bpy.context.scene.collection.objects.link(copy)
    if ratio < 1.0:
        copy.modifiers.new("decimate", "DECIMATE").ratio = ratio
        bpy.context.view_layer.update()
        simplified = evaluated(copy)
        copy.modifiers.clear()
        copy.data = simplified
    scale = [abs(value) for value in copy.matrix_world.to_scale()]
    if min(scale) < FLAT_SCALE * max(scale):
        # Cycles cannot invert the transform of an object scaled flat, and bakes it black.
        copy.data.transform(copy.matrix_world)
        copy.matrix_world.identity()
    # A material linked to the object is not part of the mesh data.
    for index, slot in enumerate(obj.material_slots):
        if index < len(copy.data.materials):
            copy.data.materials[index] = slot.material
        else:
            copy.data.materials.append(slot.material)
    return copy


def _default_material():
    material = bpy.data.materials.get("sensor_sim_default") or bpy.data.materials.new("sensor_sim_default")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    if "default" not in nodes:
        nodes.clear()
        shader = nodes.new("ShaderNodeBsdfDiffuse")
        shader.name = "default"
        shader.inputs["Color"].default_value = DEFAULT_COLOR
        output = nodes.new("ShaderNodeOutputMaterial")
        material.node_tree.links.new(shader.outputs[0], output.inputs["Surface"])
    return material


def _prepare_materials(copy, image) -> None:
    """Point every material at ``image``. Cycles bakes into the active image node."""
    if not copy.data.materials:
        copy.data.materials.append(None)
    for index, material in enumerate(copy.data.materials):
        if material is None or not material.use_nodes:
            material = copy.data.materials[index] = _default_material()
        nodes = material.node_tree.nodes
        node = nodes.get("sensor_sim_bake") or nodes.new("ShaderNodeTexImage")
        node.name = "sensor_sim_bake"
        node.image = image
        for other in nodes:
            other.select = False
        node.select = True
        nodes.active = node


def _unwrap(copy) -> None:
    layers = copy.data.uv_layers
    render_layer = next((layer.name for layer in layers if layer.active_render), None)
    while len(layers) > 7:  # Blender keeps eight at most
        layers.remove(next(layer for layer in reversed(layers) if layer.name != render_layer))
    layers.new(name=BAKE_UV, do_init=False)
    layers.active = layers[BAKE_UV]
    # Image nodes without a UV map read the layer that is active for rendering.
    layers[render_layer or BAKE_UV].active_render = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.004, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def _shaders(tree, seen: set | None = None):
    """Every node of a material, also inside its node groups."""
    seen = set() if seen is None else seen
    if tree is None or tree.name in seen:
        return
    seen.add(tree.name)
    for node in tree.nodes:
        yield node
        if node.type == "GROUP":
            yield from _shaders(node.node_tree, seen)


def _glass(material, diffuse: np.ndarray, glossy: np.ndarray, transmission: np.ndarray) -> dict | None:
    """Tint and index of refraction if ``material`` is see-through, from its mean baked passes, else None.

    Transparent shaders are in none of the passes. A material that bakes black and has one is glass too.
    """
    if material is None or not material.use_nodes:
        return None
    nodes = list(_shaders(material.node_tree))
    if transmission.mean() >= GLASS_MIN and transmission.mean() >= 2.0 * diffuse.mean():
        tint = transmission
    else:
        clear = [node.inputs["Color"].default_value[:3] for node in nodes if node.type == "BSDF_TRANSPARENT"]
        if not clear or max(diffuse.max(), glossy.max(), transmission.max()) > BLACK_MAX:
            return None
        tint = np.array(min(clear, key=sum))  # the others let shadow rays through
    ior = GLASS_IOR
    for node in nodes:
        principled = node.type == "BSDF_PRINCIPLED" and node.inputs["Transmission Weight"].default_value > 0.0
        if (principled or node.type in {"BSDF_GLASS", "BSDF_REFRACTION"}) and not node.inputs["IOR"].is_linked:
            ior = float(node.inputs["IOR"].default_value)
            break
    return {"tint": [round(float(value), 4) for value in np.clip(tint, 0.0, 1.0)], "ior": round(max(ior, 1.01), 4)}


def _corner_uv(copy, expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Texture coordinates per triangle corner, in the order of ``expected`` (world positions), and
    the material slot of each triangle."""
    mesh = copy.data
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    loops = np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    uv = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers[BAKE_UV].data.foreach_get("uv", uv)
    corners = np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", corners)
    points = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", points)
    matrix = np.array(copy.matrix_world, dtype=np.float64)
    world = (points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])[corners].reshape(-1, 3, 3)
    uv = uv.reshape(-1, 2)[loops].reshape(-1, 3, 2).astype(np.float64)
    if np.linalg.det(matrix[:3, :3]) < 0.0:
        world, uv = world[:, ::-1], uv[:, ::-1]
    if world.shape != expected.shape or np.abs(world - expected).max() > 1e-4:
        raise RuntimeError(f"reason=bake_mesh_mismatch object={copy.name} shape={world.shape}")
    slots = np.empty(count, dtype=np.int32)
    mesh.loop_triangles.foreach_get("material_index", slots)
    return uv, slots


def bake(obj, ratio: float, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, list]:
    """The linear color image of ``obj`` (top row first), its texture coordinates per triangle corner, and its glass.

    The glass is a list of (triangle mask, ``{"tint", "ior"}``), one entry per see-through material.

    ``corners`` are the exported triangles, (triangles, 3, 3) in world space. An object of one color gives
    a 1 x 1 image and no coordinates.
    """
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = float(np.linalg.norm(cross, axis=1).sum() / 2.0)
    size = int(np.clip(2 ** np.ceil(np.log2(max(np.sqrt(area) / TEXEL_M, 1.0))), MIN_PX, MAX_PX))
    copy = _flat_copy(obj, ratio)
    image = bpy.data.images.new("sensor_sim_bake", size, size, alpha=True, float_buffer=True, is_data=True)
    main_scene = bpy.context.window.scene
    # Cycles uploads the whole scene for every bake, so the object gets a scene of its own.
    scene = bpy.data.scenes.new("sensor_sim_bake")
    try:
        main_scene.collection.objects.unlink(copy)
        scene.collection.objects.link(copy)
        bpy.context.window.scene = scene
        bpy.context.view_layer.objects.active = copy
        copy.select_set(True)
        _unwrap(copy)
        uv, slots = _corner_uv(copy, corners)
        _prepare_materials(copy, image)
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = SAMPLES
        scene.render.threads_mode = "FIXED"
        scene.render.threads = THREADS
        filled, passes = np.zeros((size, size), dtype=bool), []
        for kind in ("DIFFUSE", "GLOSSY", "TRANSMISSION"):
            image.generated_color = (0.0, 0.0, 0.0, 0.0)
            bpy.ops.object.bake(type=kind, pass_filter={"COLOR"}, margin=MARGIN_PX, use_clear=True)
            pixels = np.empty(size * size * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            passes.append(pixels.reshape(size, size, 4)[..., :3].astype(np.float64))
            filled |= pixels.reshape(size, size, 4)[..., 3] > 0.0
        double_area = np.linalg.norm(cross, axis=1)
        glass = []
        for index, material in enumerate(copy.data.materials):
            mask = np.minimum(slots, len(copy.data.materials) - 1) == index
            if double_area[mask].sum() <= 0.0:
                continue
            means = [_surface_colors(image_[::-1], uv[mask], double_area[mask]).mean(axis=0) for image_ in passes]
            found = _glass(material, *means)
            if found:
                glass.append((mask, found))
                print(f"event=glass object={obj.name!r} material={material.name!r} {found}", flush=True)
    finally:
        bpy.context.window.scene = main_scene
        bpy.data.objects.remove(copy)
        bpy.data.scenes.remove(scene)
        bpy.data.images.remove(image)
    total = _fill_gaps(sum(passes), filled)
    picture = np.clip(np.nan_to_num(total[::-1]), 0.0, MAX_ALBEDO).astype(np.float32)
    colors = _surface_colors(picture, uv, np.linalg.norm(cross, axis=1))
    mean, spread = colors.mean(axis=0), colors.std(axis=0)
    print(
        f"event=object_color name={obj.name!r} px={size} area_m2={area:.2f} "
        f"mean={','.join(f'{value:.3f}' for value in mean)} std={spread.max():.3f}",
        flush=True,
    )
    if spread.max() < UNIFORM_STD:
        return mean.reshape(1, 1, 3).astype(np.float32), None, glass
    return picture, uv, glass


def _fill_gaps(image: np.ndarray, filled: np.ndarray) -> np.ndarray:
    """Give unbaked texels the mean of their baked neighbors, from the patches outward.

    Patches thinner than a texel are not baked at all, and would read black.
    """
    image, filled = image.copy(), filled.copy()
    while filled.any() and not filled.all():
        total, count = np.zeros_like(image), np.zeros(filled.shape)
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            near = np.roll(filled, shift, axis)
            total += np.roll(image, shift, axis) * near[..., None]
            count += near
        new = ~filled & (count > 0)
        image[new] = total[new] / count[new][:, None]
        filled |= new
    return image


def _surface_colors(picture: np.ndarray, uv: np.ndarray, areas: np.ndarray, count: int = 20000) -> np.ndarray:
    """Colors at ``count`` points spread evenly over the surface. Empty texels between the patches do not count."""
    rng = np.random.default_rng(0)
    chosen = uv[rng.choice(len(uv), size=count, p=areas / areas.sum())]
    a, b = rng.random((2, count))
    a, b = np.where(a + b > 1.0, 1.0 - a, a), np.where(a + b > 1.0, 1.0 - b, b)
    points = np.einsum("pi,pik->pk", np.column_stack([1.0 - a - b, a, b]), chosen)
    size = picture.shape[0]
    column = np.clip((points[:, 0] * size).astype(int), 0, size - 1)
    row = np.clip(((1.0 - points[:, 1]) * size).astype(int), 0, size - 1)
    return picture[row, column].astype(np.float64)


def pack(items: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, list[np.ndarray]]:
    """One image for several objects, and their moved texture coordinates (one per vertex).

    Images are placed in rows, tallest first. A single color becomes a small tile that is read at its middle.
    """
    tiles = [np.broadcast_to(image, (8, 8, 3)) if image.shape[0] == 1 else image for image, _ in items]
    order = sorted(range(len(tiles)), key=lambda index: -tiles[index].shape[0])
    width = max(tiles[order[0]].shape[1], 2 ** int(np.ceil(np.log2(np.sqrt(sum(tile[..., 0].size for tile in tiles))))))
    corner, x, y, row = {}, 0, 0, 0
    for index in order:
        side = tiles[index].shape[0]
        if x + side > width:
            x, y, row = 0, y + row, 0
        corner[index] = (x, y)
        x, row = x + side, max(row, side)
    height = y + row
    atlas = np.zeros((height, width, 3), dtype=np.float32)
    moved = []
    for index, (_, uv) in enumerate(items):
        (x, y), side = corner[index], tiles[index].shape[0]
        atlas[y : y + side, x : x + side] = tiles[index]
        # The image's first row is the top, and v points up.
        moved.append(np.column_stack([(x + uv[:, 0] * side) / width, 1.0 - (y + (1.0 - uv[:, 1]) * side) / height]))
    return atlas, moved
