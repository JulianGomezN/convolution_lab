"""Tests unitarios del Escritor_OBJ (`meshio.write_obj_str` / `write_obj`, M3.1)."""

import numpy as np

from src.scene3d import meshio
from src.scene3d.meshes import icosphere


def _tri_mesh():
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.1, -2.5]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    return meshio._mesh_from(verts, faces)


def test_write_obj_str_formato_exacto():
    text = meshio.write_obj_str(_tri_mesh(), "triangulo", "CC0")
    assert text == (
        "# triangulo\n"
        "# CC0\n"
        "v 0 0 0\n"
        "v 1 0 0\n"
        "v 0 0.100000001 -2.5\n"  # 0.1 en float32 necesita 9 cifras
        "f 1 2 3\n"
    )


def test_write_obj_str_cabecera_en_una_linea():
    text = meshio.write_obj_str(_tri_mesh(), "a\nv 9 9 9", "lic\r\nf 1 1 1")
    lines = text.split("\n")
    assert lines[0] == "# a v 9 9 9"
    assert lines[1] == "# lic f 1 1 1"
    assert sum(line.startswith("v ") for line in lines) == 3


def test_write_obj_bytes_lf_y_relectura_exacta(tmp_path):
    mesh = icosphere(2)
    path = tmp_path / "ico.obj"
    meshio.write_obj(mesh, path, "icosfera", "CC0")
    data = path.read_bytes()
    assert b"\r" not in data and data.endswith(b"\n")
    assert data == meshio.write_obj_str(mesh, "icosfera", "CC0").encode("utf-8")
    back = meshio.load_mesh(path)
    assert np.array_equal(
        back.vertices.astype(np.float32).view(np.uint32),
        mesh.vertices.astype(np.float32).view(np.uint32),
    )
    assert np.array_equal(back.indices, mesh.indices)
