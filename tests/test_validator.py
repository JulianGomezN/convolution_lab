"""Unit tests del Validador_de_Modelos (spec carga-modelos-obj, tarea 3.1)."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import Scene3DSettings
from src.scene3d.meshes import Mesh
from src.scene3d.validator import (
    ModelLimits,
    ModelValidationError,
    check_file_size,
    clean_mesh,
    load_and_validate,
    model_limits_from_settings,
    validate_mesh,
)
from src.texture_loader import ImageLoadError


def _mesh(vertices, indices) -> Mesh:
    v = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    return Mesh(
        vertices=v,
        normals=np.zeros_like(v),
        indices=np.asarray(indices, dtype=np.uint32).reshape(-1, 3),
    )


TRI = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]


def test_error_es_image_load_error():
    exc = ModelValidationError("motivo", "x.obj")
    assert isinstance(exc, ImageLoadError)
    assert "motivo" in str(exc) and "x.obj" in str(exc)


def test_limites_por_defecto_y_desde_settings():
    assert ModelLimits() == ModelLimits(52_428_800, 500_000, 500_000)
    s = Scene3DSettings(model_max_bytes=10, model_max_vertices=20, model_max_triangles=30)
    assert model_limits_from_settings(s) == ModelLimits(10, 20, 30)
    with pytest.raises(Exception):
        ModelLimits().max_bytes = 1  # frozen


def test_check_file_size(tmp_path):
    p = tmp_path / "m.obj"
    p.write_bytes(b"x" * 100)
    check_file_size(p, ModelLimits(max_bytes=100))
    with pytest.raises(ModelValidationError) as ei:
        check_file_size(p, ModelLimits(max_bytes=99))
    assert "100 bytes" in str(ei.value) and "99" in str(ei.value)


def test_malla_valida_pasa_sin_cambios():
    m = _mesh(TRI, [[0, 1, 2]])
    out = validate_mesh(m, ModelLimits())
    np.testing.assert_array_equal(out.vertices, m.vertices)
    np.testing.assert_array_equal(out.indices, m.indices)


def test_nan_inf_indica_vertice():
    m = _mesh(TRI + [[0, np.nan, 0]], [[0, 1, 2]])
    with pytest.raises(ModelValidationError, match="vértice 4"):
        validate_mesh(m, ModelLimits())
    m = _mesh([[np.inf, 0, 0]] + TRI[1:], [[0, 1, 2]])
    with pytest.raises(ModelValidationError, match="vértice 1"):
        validate_mesh(m, ModelLimits())


def test_clean_quita_repetidos_area_cero_y_sueltos_conservando_orden():
    verts = [
        [9, 9, 9],  # 0 suelto
        [0, 0, 0],  # 1
        [1, 0, 0],  # 2
        [2, 0, 0],  # 3 colineal con 1 y 2
        [0, 1, 0],  # 4
        [0, 0, 1],  # 5
    ]
    idx = [[1, 2, 4], [1, 1, 2], [1, 2, 3], [1, 4, 5]]
    out = clean_mesh(_mesh(verts, idx))
    np.testing.assert_array_equal(out.vertices, np.float32([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    np.testing.assert_array_equal(out.indices, [[0, 1, 2], [0, 2, 3]])
    assert out.indices.dtype == np.uint32 and out.normals.shape == out.vertices.shape


def test_malla_degenerada():
    with pytest.raises(ModelValidationError, match="malla degenerada"):
        validate_mesh(_mesh([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]]), ModelLimits())
    with pytest.raises(ModelValidationError, match="malla degenerada"):
        validate_mesh(_mesh(TRI, [[0, 0, 1]]), ModelLimits())


def test_limites_de_vertices_y_triangulos():
    m = _mesh(TRI + [[0, 0, 1]], [[0, 1, 2], [0, 1, 3]])
    with pytest.raises(ModelValidationError, match=r"4 vértices.*límite es 3"):
        validate_mesh(m, ModelLimits(max_vertices=3))
    with pytest.raises(ModelValidationError, match=r"2 triángulos.*límite es 1"):
        validate_mesh(m, ModelLimits(max_triangles=1))
    validate_mesh(m, ModelLimits(max_vertices=4, max_triangles=2))


def test_load_and_validate(tmp_path):
    p = tmp_path / "t.ply"
    p.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
        "property float z\nelement face 1\nproperty list uchar int vertex_indices\n"
        "end_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
        encoding="ascii",
    )
    out = load_and_validate(p, ModelLimits())
    assert out.triangle_count == 1
    with pytest.raises(ModelValidationError) as ei:
        load_and_validate(p, ModelLimits(max_triangles=0 + 1, max_vertices=2))
    assert str(p) in str(ei.value)
