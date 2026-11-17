"""Mallas procedurales deterministas (tarea 24, R23.1, R23.6, R28.5)."""

import numpy as np
import pytest

from src.scene3d import meshes


@pytest.mark.parametrize(
    "subdiv,expected",
    [(0, 20), (1, 80), (2, 320), (3, 1280), (4, 5120)],
)
def test_icosphere_triangle_counts(subdiv, expected):
    m = meshes.icosphere(subdiv)
    assert m.triangle_count == expected


def test_icosphere_vertices_on_unit_sphere():
    m = meshes.icosphere(2)
    radii = np.linalg.norm(m.vertices, axis=1)
    np.testing.assert_allclose(radii, 1.0, atol=1e-5)
    # Normal = posición en la esfera unidad.
    np.testing.assert_allclose(m.normals, m.vertices, atol=1e-5)


def test_icosphere_rejects_out_of_range():
    with pytest.raises(ValueError):
        meshes.icosphere(5)


def test_torus_knot_triangle_counts():
    m = meshes.torus_knot(64, 12)
    assert m.triangle_count == 2 * 64 * 12


def test_meshes_are_deterministic():
    a = meshes.icosphere(3)
    b = meshes.icosphere(3)
    np.testing.assert_array_equal(a.vertices, b.vertices)
    np.testing.assert_array_equal(a.indices, b.indices)
    k1 = meshes.torus_knot(32, 8)
    k2 = meshes.torus_knot(32, 8)
    np.testing.assert_array_equal(k1.vertices, k2.vertices)
    np.testing.assert_array_equal(k1.indices, k2.indices)


@pytest.mark.parametrize("shape", ["icosfera", "nudo_toroidal"])
def test_levels_strictly_decreasing(shape):
    levels = meshes.levels_for(shape)
    counts = [m.triangle_count for m in levels]
    assert len(counts) >= 4
    for finer, coarser in zip(counts, counts[1:]):
        assert finer > coarser, counts


def test_unknown_shape_raises():
    with pytest.raises(ValueError):
        meshes.levels_for("cubo")
