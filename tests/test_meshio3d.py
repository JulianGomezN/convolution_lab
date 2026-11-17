"""Carga y decimación de mallas externas (tareas 39, 40; R29, R32)."""

from pathlib import Path

import numpy as np
import pytest

from src.scene3d import meshio
from src.scene3d.meshes import icosphere

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "assets" / "models"
BUNDLED_OBJ = MODELS_DIR / "icosfera_cc0.obj"

# OBJ de ejemplo CC0 que deja tools/make_model.py (R29.7). Deben cargarse sin
# dependencias y producir mallas válidas.
EXAMPLE_OBJS = (
    "icosfera_cc0.obj",
    "prisma_alargado_cc0.obj",
    "prisma_oblicuo_cc0.obj",
    "cruz_cc0.obj",
)


def test_bundled_obj_exists_and_loads():
    # R29.7: el OBJ CC0 incluido se carga sin dependencias.
    assert BUNDLED_OBJ.exists(), "falta assets/models/icosfera_cc0.obj (tools/make_model.py)"
    mesh = meshio.load_mesh(BUNDLED_OBJ)
    assert mesh.vertex_count > 0
    assert mesh.triangle_count == 320  # icosfera subdiv 2
    assert mesh.normals.shape == mesh.vertices.shape


@pytest.mark.parametrize("name", EXAMPLE_OBJS)
def test_example_objs_exist_and_load(name):
    # Cada OBJ de ejemplo CC0 se carga con load_mesh y produce una malla coherente.
    path = MODELS_DIR / name
    assert path.exists(), f"falta assets/models/{name} (ejecuta tools/make_model.py)"
    mesh = meshio.load_mesh(path)
    assert mesh.vertex_count >= 3
    assert mesh.triangle_count >= 1
    assert mesh.normals.shape == mesh.vertices.shape
    # Todos los índices de cara apuntan a vértices existentes (malla válida).
    assert int(mesh.indices.max()) < mesh.vertex_count


def test_example_objs_have_distinct_bounding_volumes():
    # El prisma oblicuo es el caso que separa esfera, AABB y OBB (sinergia con la
    # visibilidad de volúmenes): si coincidieran, el ejemplo no demostraría nada.
    from src.scene3d import volumes

    v = meshio.load_mesh(MODELS_DIR / "prisma_oblicuo_cc0.obj").vertices
    vol_esf = volumes.bounding_sphere(v).volume()
    vol_aabb = volumes.aabb(v).volume()
    vol_obb = volumes.obb(v).volume()
    # La OBB ajusta mejor que la AABB, y ambas por debajo de la esfera.
    assert vol_obb < vol_aabb < vol_esf


def test_load_obj_roundtrip(tmp_path):
    src = icosphere(1)
    obj = tmp_path / "m.obj"
    lines = [f"v {v[0]} {v[1]} {v[2]}" for v in src.vertices]
    lines += [f"f {t[0] + 1} {t[1] + 1} {t[2] + 1}" for t in src.indices]
    obj.write_text("\n".join(lines), encoding="utf-8")
    mesh = meshio.load_mesh(obj)
    assert mesh.triangle_count == src.triangle_count
    assert mesh.vertex_count == src.vertex_count


def test_load_ply_ascii(tmp_path):
    src = icosphere(0)
    ply = tmp_path / "m.ply"
    header = [
        "ply", "format ascii 1.0",
        f"element vertex {src.vertex_count}",
        "property float x", "property float y", "property float z",
        f"element face {src.triangle_count}",
        "property list uchar int vertex_indices", "end_header",
    ]
    body = [f"{v[0]} {v[1]} {v[2]}" for v in src.vertices]
    body += [f"3 {t[0]} {t[1]} {t[2]}" for t in src.indices]
    ply.write_text("\n".join(header + body), encoding="utf-8")
    mesh = meshio.load_mesh(ply)
    assert mesh.triangle_count == src.triangle_count


def test_load_mesh_bad_extension(tmp_path):
    bad = tmp_path / "m.stl"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(meshio.MeshLoadError):
        meshio.load_mesh(bad)


def test_load_obj_empty_raises(tmp_path):
    empty = tmp_path / "e.obj"
    empty.write_text("# sin geometria\n", encoding="utf-8")
    with pytest.raises(meshio.MeshLoadError):
        meshio.load_mesh(empty)


def test_decimate_without_backend_raises_code5(monkeypatch):
    # R29.4/R32.2: sin OpenMesh ni fast-simplification → Missing3DDependencyError (código 5).
    monkeypatch.setattr(meshio, "_has_module", lambda name: False)
    mesh = icosphere(2)
    with pytest.raises(meshio.Missing3DDependencyError):
        meshio.decimate(mesh, 0.5)
    with pytest.raises(meshio.Missing3DDependencyError):
        meshio.decimation_levels(mesh, n_levels=3)
    assert meshio.decimation_backend() is None


def test_decimation_levels_without_backend_from_bundled(monkeypatch):
    # Pedir niveles por decimación de la malla externa sin backend → código 5.
    monkeypatch.setattr(meshio, "_has_module", lambda name: False)
    mesh = meshio.load_mesh(BUNDLED_OBJ)
    with pytest.raises(meshio.Missing3DDependencyError):
        meshio.decimation_levels(mesh, n_levels=5)


def test_compute_vertex_normals_unit_length():
    mesh = icosphere(1)
    normals = meshio.compute_vertex_normals(mesh.vertices, mesh.indices)
    lengths = np.linalg.norm(normals, axis=1)
    np.testing.assert_allclose(lengths, 1.0, atol=1e-5)


@pytest.mark.skipif(
    meshio.decimation_backend() is None,
    reason="sin OpenMesh ni fast-simplification instalados (R29): se salta la decimación real",
)
def test_decimate_reduces_triangles_when_backend_available():
    # Tarea 39/40: con backend disponible, la decimación reduce triángulos.
    mesh = icosphere(3)  # 1280 triángulos
    reduced = meshio.decimate(mesh, target_ratio=0.5)
    assert reduced.triangle_count < mesh.triangle_count
    assert reduced.triangle_count > 0


@pytest.mark.skipif(
    meshio.decimation_backend() is None,
    reason="sin backend de decimación (R29): se salta la prueba de viabilidad",
)
def test_openmesh_feasibility_load_and_decimate(tmp_path):
    # Tarea 39: prueba de viabilidad — cargar un PLY y decimarlo.
    mesh = meshio.load_mesh(BUNDLED_OBJ)
    levels = meshio.decimation_levels(mesh, n_levels=3)
    counts = [m.triangle_count for m in levels]
    assert counts[0] == mesh.triangle_count
    assert all(counts[i] >= counts[i + 1] for i in range(len(counts) - 1))
