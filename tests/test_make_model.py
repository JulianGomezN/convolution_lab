"""El generador de OBJ de ejemplo es determinista (tarea OBJ de ejemplo, R29.7).

tools/make_model.py produce las mismas mallas (mismos vértices y caras, mismo texto
OBJ) en cada ejecución, sin aleatoriedad. Así los OBJ de assets/models/ son
reproducibles y claramente de creación propia (CC0).
"""

import numpy as np

from tools import make_model


def test_build_models_is_deterministic():
    a = make_model.build_models()
    b = make_model.build_models()
    assert [name for name, _, _ in a] == [name for name, _, _ in b]
    for (_, _, ma), (_, _, mb) in zip(a, b):
        np.testing.assert_array_equal(ma.vertices, mb.vertices)
        np.testing.assert_array_equal(ma.indices, mb.indices)


def test_write_obj_is_deterministic(tmp_path):
    name, desc, mesh = make_model.build_models()[0]
    p1 = tmp_path / "a.obj"
    p2 = tmp_path / "b.obj"
    make_model.write_obj(mesh, p1, name, desc)
    make_model.write_obj(mesh, p2, name, desc)
    assert p1.read_bytes() == p2.read_bytes()


def test_models_have_valid_geometry():
    for name, _, mesh in make_model.build_models():
        assert mesh.vertex_count >= 3, name
        assert mesh.triangle_count >= 1, name
        assert int(mesh.indices.max()) < mesh.vertex_count, name


def test_at_least_one_clearly_non_spherical():
    # Requisito del alcance: al menos una forma donde la esfera envolvente
    # desperdicia mucho espacio frente a la AABB (prisma alargado 3:1:1).
    from src.scene3d import volumes

    models = {name: mesh for name, _, mesh in make_model.build_models()}
    v = models["prisma_alargado_cc0"].vertices
    assert volumes.bounding_sphere(v).volume() > 3.0 * volumes.aabb(v).volume()
