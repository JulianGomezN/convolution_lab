"""Tests unitarios del Normalizador (carga-modelos-obj, M6.1, M6.2, M6.5, M6.6)."""

from __future__ import annotations

import numpy as np
import pytest

from src.scene3d.meshes import Mesh, icosphere, torus_knot
from src.scene3d.meshio import compute_vertex_normals
from src.scene3d.normalize import normalize_mesh
from src.scene3d.volumes import aabb, bounding_sphere


def _mesh(vertices, indices) -> Mesh:
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(indices, dtype=np.uint32)
    return Mesh(vertices=v, normals=compute_vertex_normals(v, f), indices=f)


def _tetra_desplazado() -> Mesh:
    verts = np.array([[0, 0, 0], [4, 0, 0], [0, 2, 0], [0, 0, 6]], dtype=np.float64)
    verts = verts * 3.5 + np.array([100.0, -20.0, 7.0])
    return _mesh(verts, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def _centro_aabb(mesh: Mesh) -> np.ndarray:
    box = aabb(mesh.vertices)
    return (box.min + box.max) / 2.0


def test_centra_aabb_y_radio_uno():
    out = normalize_mesh(_tetra_desplazado())
    assert np.linalg.norm(_centro_aabb(out)) <= 1e-5
    assert abs(bounding_sphere(out.vertices).radius - 1.0) <= 1e-5


def test_conserva_indices_y_tipos():
    src = _tetra_desplazado()
    out = normalize_mesh(src)
    np.testing.assert_array_equal(out.indices, src.indices)
    assert out.vertices.dtype == np.float32
    assert out.normals.dtype == np.float32
    assert out.indices.dtype == np.uint32
    assert out.vertices.shape == src.vertices.shape


def test_no_modifica_la_entrada():
    src = _tetra_desplazado()
    verts = src.vertices.copy()
    normals = src.normals.copy()
    indices = src.indices.copy()
    out = normalize_mesh(src)
    assert out is not src
    np.testing.assert_array_equal(src.vertices, verts)
    np.testing.assert_array_equal(src.normals, normals)
    np.testing.assert_array_equal(src.indices, indices)
    assert not np.shares_memory(out.indices, src.indices)


def test_normales_recalculadas_unitarias():
    out = normalize_mesh(torus_knot(32, 8, radius=50.0, tube=10.0))
    np.testing.assert_allclose(np.linalg.norm(out.normals, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(out.normals, compute_vertex_normals(out.vertices, out.indices), atol=1e-6)


def test_idempotente():
    once = normalize_mesh(_tetra_desplazado())
    twice = normalize_mesh(once)
    np.testing.assert_allclose(twice.vertices, once.vertices, atol=1e-5)


def test_escala_uniforme_conserva_forma():
    src = icosphere(1)
    # Escala y traslación representables en float32 sin pérdida apreciable.
    scaled = _mesh(src.vertices.astype(np.float64) * 250.0 + np.array([30.0, -12.0, 8.0]), src.indices)
    out = normalize_mesh(scaled)
    # La icosfera unidad centrada ya está normalizada: debe recuperarse.
    np.testing.assert_allclose(out.vertices, normalize_mesh(src).vertices, atol=1e-5)


def test_malla_degenerada_lanza_error():
    m = _mesh([[1, 1, 1], [1, 1, 1], [1, 1, 1]], [[0, 1, 2]])
    with pytest.raises(ValueError):
        normalize_mesh(m)
