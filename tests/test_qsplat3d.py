"""Extensión opcional: jerarquía de esferas al estilo QSplat (tarea 42; R31)."""

import numpy as np
import pytest

from src.scene3d import qsplat
from src.scene3d.camera import OrbitCamera
from src.scene3d.meshes import icosphere


def _big_mesh_vertices():
    # Malla "grande" para la jerarquía (icosfera subdiv 3: 642 vértices).
    return icosphere(3).vertices


def test_build_hierarchy_root_contains_all():
    v = _big_mesh_vertices()
    root = qsplat.build_hierarchy(v, leaf_size=8)
    # La esfera raíz contiene todos los vértices (R31.1).
    d = np.linalg.norm(v - root.center, axis=1)
    assert np.all(d <= root.radius + 1e-5)
    assert len(root.point_indices) == len(v)


def test_traversal_covers_all_points_no_culling():
    v = _big_mesh_vertices()
    root = qsplat.build_hierarchy(v, leaf_size=8)
    cam = OrbitCamera(distance=5.0)
    cut = qsplat.traverse(root, cam, fbo_height=720, pixel_threshold=4.0)
    # R31.3: sin culling, el corte cubre TODOS los puntos (suma de particiones disjuntas).
    assert qsplat.covered_point_count(cut) == len(v)


def test_closer_camera_takes_more_nodes():
    v = _big_mesh_vertices()
    root = qsplat.build_hierarchy(v, leaf_size=8)
    near = qsplat.traverse(root, OrbitCamera(distance=2.0), 720, 4.0)
    far = qsplat.traverse(root, OrbitCamera(distance=200.0), 720, 4.0)
    # Más cerca → se baja más en el árbol → más nodos (más detalle).
    assert len(near) >= len(far)


def test_traversal_is_deterministic():
    v = _big_mesh_vertices()
    root = qsplat.build_hierarchy(v, leaf_size=8)
    cam = OrbitCamera(distance=6.0)
    a = qsplat.traverse(root, cam, 720, 4.0)
    b = qsplat.traverse(root, cam, 720, 4.0)
    # R31.4: mismo recorrido con la misma cámara.
    assert [id(n) for n in a] == [id(n) for n in b]
    assert qsplat.covered_point_count(a) == qsplat.covered_point_count(b)


def test_build_rejects_bad_shape():
    with pytest.raises(ValueError):
        qsplat.build_hierarchy(np.zeros((10, 2)))
