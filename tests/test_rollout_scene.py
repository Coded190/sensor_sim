"""The T center moves by the predicted chunk, and the mesh is a T."""

import numpy as np

from sensor_sim.scenes.preview_geometry import approach_start, t_centers, t_triangles, write_obj


def test_start_is_four_centimetres_before_the_mark():
    goal = np.array([1.0, 0.0, 0.5])
    base = np.array([0.0, 0.0, 0.0])
    start = approach_start(goal, base)
    assert abs(start[0] - 0.96) < 1e-6
    assert start[2] == 0.51


def test_chunk_moves_the_t_and_the_mesh_is_not_a_point():
    goal = np.array([1.0, 0.0, 0.5])
    base = np.array([0.0, 0.0, 0.0])
    chunk = np.zeros((8, 5))
    chunk[:, 0] = 0.005
    centers = t_centers(goal, base, chunk)
    assert centers.shape == (8, 3)
    assert centers[-1, 0] > centers[0, 0]
    mesh = t_triangles(centers[0], yaw=0.0)
    assert len(mesh) == 24 * 3
    assert float(np.ptp(mesh[:, 0])) > 0.04
    assert float(np.ptp(mesh[:, 1])) > 0.04


def test_collada_node_matrix_moves_the_mesh_into_the_link_frame(tmp_path):
    path = tmp_path / "link.dae"
    path.write_text(
        """<COLLADA>
        <library_geometries><geometry id="g"><mesh>
          <source id="p"><float_array id="p-array" count="9">0 0 1 1 0 1 0 1 1</float_array></source>
          <vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
          <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
        </mesh></geometry></library_geometries>
        <library_visual_scenes><visual_scene><node>
          <matrix>1 0 0 0 0 1 0 0 0 0 1 -0.5 0 0 0 1</matrix>
          <instance_geometry url="#g"/>
        </node></visual_scene></library_visual_scenes>
        </COLLADA>""",
        encoding="utf-8",
    )
    from sensor_sim.scenes.preview_geometry import _read_collada

    points = _read_collada(path)
    assert points.shape == (3, 3)
    assert np.allclose(points[:, 2], 0.5)


def test_write_obj_welds_duplicate_corners(tmp_path):
    mesh = t_triangles(np.zeros(3), yaw=0.0)
    path = tmp_path / "tee.obj"
    write_obj(path, mesh)
    lines = path.read_text().splitlines()
    vertices = [line for line in lines if line.startswith("v ")]
    faces = [line for line in lines if line.startswith("f ")]
    assert len(faces) == 24
    assert len(vertices) == 16
    assert len(vertices) < len(mesh)
