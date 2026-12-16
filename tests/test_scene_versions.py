import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from sensor_sim.scenes import versions
from sensor_sim.scenes.bundle import bundle_meshes
from sensor_sim.scenes.sources import blender_layout as layout


def fixture(folder):
    folder.mkdir(exist_ok=True)
    records = []
    for i, role in enumerate(("room", "room", "panda_hand", "t")):
        transform = np.eye(4)
        transform[0, 3] = i
        key = f"item_{i}"
        records.append(dict(id=key, name=key, role=role, transform=transform.tolist()))
        np.save(folder / f"{key}_vertices.npy", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]) + [i, 0, 0])
        np.save(folder / f"{key}_faces.npy", [[0, 1, 2]])
        np.save(folder / f"{key}_normals.npy", np.tile([0, 0, 1], (3, 1)))
        np.save(folder / f"{key}_uv.npy", np.zeros((3, 2)))
        np.save(folder / f"{key}_image.npy", np.full((3, 3, 3), float(i)))
    (folder / "extracted.json").write_text(json.dumps({"meshes": records}))


def test_extraction_isolation(tmp_path, monkeypatch):
    source = tmp_path / "src"
    source.write_text("blend")
    cache = tmp_path / "cache"

    def extract(*args):
        fixture(Path(args[-1]))

    monkeypatch.setattr(layout, "_blender", extract)
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda _: layout._extract(source, cache), range(2))
    assert a == b

    def interrupt(*args):
        (Path(args[-1]) / "partial").touch()
        raise InterruptedError

    monkeypatch.setattr(layout, "_blender", interrupt)
    with pytest.raises(InterruptedError):
        layout._extract(source, cache)
    assert versions.fingerprint(a) == a.name


def test_snapshot_publish_pin_rollback_and_corruption(tmp_path, monkeypatch):
    assets = tmp_path / "assets"
    fixture(assets)
    room = tmp_path / "scenes" / "test"
    room.mkdir(parents=True)
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda _: layout._publish_room(room, assets), range(2))
    assert a == b
    first = versions.resolved(room)
    manifest = json.loads((a / "room_scene_manifest.json").read_text())
    assert len(manifest["geometry_prototypes"]) == 3
    left, right = bundle_meshes(tmp_path, "test")
    np.testing.assert_allclose(right["vertices"] - left["vertices"], np.tile([1, 0, 0], (3, 1)))
    assert (a / "textures/item_0.jpg").read_bytes() != (a / "textures/item_1.jpg").read_bytes()
    (room / "materials.json").write_text('{"shapes":{"mesh_25":{}}}')
    with pytest.raises(ValueError, match="migrate"):
        layout._publish_room(room, assets)
    (room / "materials.json").write_text("{}")
    with monkeypatch.context() as mp:

        def fail(*args):
            raise InterruptedError

        mp.setattr(Path, "replace", fail)
        with pytest.raises(InterruptedError):
            layout._publish_room(room, assets)
    assert (room / "current").read_text().strip() == first.name
    second = layout._publish_room(room, assets).parent
    assert second != first and versions.resolved(room) == first
    with ThreadPoolExecutor(3) as pool:

        def reader():
            for _ in range(10):
                assert versions.checked(room, (room / "current").read_text().strip()) in (first, second)

        future = pool.submit(reader)
        for key in [first.name, second.name, first.name]:
            versions.activate(room, key)
        future.result()
    shutil.copyfile(second / "materials.json", second / "bundle/colors.json")
    with pytest.raises(ValueError, match="damaged"):
        versions.activate(room, second.name)
    assert (room / "current").read_text().strip() == first.name


@pytest.mark.blender
def test_collection_occurrences(tmp_path):
    script = tmp_path / "make.py"
    script.write_text("""
import bpy,sys
bpy.ops.wm.read_factory_settings(use_empty=True)
blocks=bpy.data.collections.new("blocks")
bpy.ops.mesh.primitive_cube_add(size=1)
cube=bpy.context.object
blocks.objects.link(cube)
bpy.context.collection.objects.unlink(cube)
for x in [3,5]:
    bpy.ops.object.collection_instance_add(collection=blocks.name,location=(x,0,1))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
""")
    blend = tmp_path / "fixture.blend"
    layout._blender("--python", str(script), "--", str(blend))
    path = layout._publish_room(tmp_path / "scenes/fixture", layout._extract(blend, tmp_path / "cache"))
    manifest = json.loads((path / "room_scene_manifest.json").read_text())
    assert len(manifest["geometry_prototypes"]) == 3
    assert sorted(m["vertices"][:, 0].mean() for m in bundle_meshes(tmp_path, "fixture")) == [3, 5]
