"""Modelos de ejemplo CC0 de `assets/models/` (spec carga-modelos-obj, M9).

Comprueba que `tools/make_model.py` es determinista byte a byte (M9.3), que los
archivos de `assets/models/` son exactamente la salida actual del generador
(M9.4 re-fijado tras regenerar una vez los 4 modelos antiguos con el Escritor_OBJ
de 9 cifras), que los modelos nuevos están en rango y pasan el Validador (M9.5,
M9.6), que los tres volúmenes envolventes contienen todos los vértices (M9.7),
el orden de volúmenes de la cápsula oblicua (M9.8) y que el cubo de formatos
escrito a mano se lee como un cubo (M9.2).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src.scene3d import volumes
from src.scene3d.meshio import load_mesh
from src.scene3d.source import MODELS_DIR
from src.scene3d.validator import ModelLimits, validate_mesh
from tools import make_model

# Huellas SHA-256 del contenido actual de assets/models/ (fijado en la tarea 7.1).
# Si se cambia el generador a propósito, hay que regenerar y actualizar esta tabla.
EXPECTED_SHA256 = {
    "capsula_oblicua_cc0.obj": "27f2e0aecc088b9ea1022771debe346b84d61f58c32fa195f95af1edd0d1044d",
    "cruz_cc0.obj": "859312d694321b538f2d126951816258e4876a9be0c3ead3fa0820478b1ab650",
    "cubo_formatos_cc0.obj": "c0bb27c11d818335efcc3298bb5ecd969c79e1ebffe21b08573f6a0ad6085169",
    "helice_cc0.obj": "2f1e7f815fefa8f0dd647d0d4845cc44a61ab5a7ad3752bb4cf9788fb33a0e8d",
    "icosfera_cc0.obj": "a60c97b7dbd2552aaa7858719ae078b49c3bce7d6ca576a4706f87450e773ee2",
    "prisma_alargado_cc0.obj": "2d9eb15cd3a3806807420a82553933a474cfa8c193ec16e732c2c05824ec1164",
    "prisma_oblicuo_cc0.obj": "8021f7ac8d46ef0fabf6cb06c0d9f38514d408057cbc684861e71f72cbcb8d1e",
    "terreno_cc0.obj": "c7abb62094d085528a4984178968d1fb778e018ee63e97815a78dea659464fa7",
    "toro_cc0.obj": "aeca7c50c2c9070cc0644865e17a9afe03a418c0ba64c9d6de7420803c9301d7",
}

NEW_MODELS = ["toro_cc0", "capsula_oblicua_cc0", "helice_cc0", "terreno_cc0"]
ALL_MODELS = sorted(name[: -len(".obj")] for name in EXPECTED_SHA256)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    """Ejecuta el generador una vez en una carpeta temporal y devuelve {nombre: bytes}."""
    out = tmp_path_factory.mktemp("gen")
    return {p.name: p.read_bytes() for p in make_model.generate(out)}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_generador_produce_los_9_modelos(generated):
    """El generador escribe exactamente los 9 Modelos_Incluidos esperados (M9.1)."""
    assert sorted(generated) == sorted(EXPECTED_SHA256)


def test_generador_determinista_byte_a_byte(generated, tmp_path):
    """Dos ejecuciones del generador producen archivos idénticos byte a byte (M9.3)."""
    second = {p.name: p.read_bytes() for p in make_model.generate(tmp_path)}
    assert second == generated


def test_salida_del_generador_fijada_por_sha256(generated):
    """La salida del generador coincide con las huellas fijadas, sin `\\r` (M9.4)."""
    for name, data in generated.items():
        assert b"\r" not in data, name
        assert _sha(data) == EXPECTED_SHA256[name], name


@pytest.mark.parametrize("name", sorted(EXPECTED_SHA256))
def test_assets_coinciden_con_el_generador(name, generated):
    """Cada archivo de assets/models/ es idéntico byte a byte a la salida actual (M9.4)."""
    data = (MODELS_DIR / name).read_bytes()
    assert data == generated[name]
    assert _sha(data) == EXPECTED_SHA256[name]


@pytest.mark.parametrize("name", NEW_MODELS)
def test_modelo_nuevo_en_rango_valido_y_con_cabecera_cc0(name):
    """Modelo nuevo: 100–20 000 triángulos, pasa validate_mesh y declara CC0 y generador (M9.5, M9.6)."""
    path = MODELS_DIR / f"{name}.obj"
    mesh = load_mesh(path)
    assert 100 <= mesh.triangle_count <= 20_000, mesh.triangle_count

    cleaned = validate_mesh(mesh, ModelLimits())
    # Los generadores no producen triángulos degenerados ni vértices sueltos.
    assert cleaned.vertex_count == mesh.vertex_count
    assert cleaned.triangle_count == mesh.triangle_count

    header = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.startswith("#")]
    text = "\n".join(header[:3])
    assert "CC0" in text
    assert "tools/make_model.py" in text


@pytest.mark.parametrize("name", ALL_MODELS)
def test_modelo_incluido_pasa_el_validador(name):
    """Todos los Modelos_Incluidos se leen y pasan el Validador con los límites por defecto."""
    mesh = validate_mesh(load_mesh(MODELS_DIR / f"{name}.obj"), ModelLimits())
    assert mesh.triangle_count >= 1


@pytest.mark.parametrize("name", ALL_MODELS)
def test_volumenes_contienen_todos_los_vertices(name):
    """La esfera, la AABB y la OBB contienen todos los vértices (M9.7)."""
    v = np.asarray(load_mesh(MODELS_DIR / f"{name}.obj").vertices, dtype=np.float64).reshape(-1, 3)
    scale = float(np.abs(v).max())
    eps = 1e-6 * max(scale, 1.0)

    s = volumes.bounding_sphere(v)
    assert np.all(np.linalg.norm(v - s.center, axis=1) <= s.radius + eps)

    b = volumes.aabb(v)
    assert np.all(v >= b.min - eps) and np.all(v <= b.max + eps)

    o = volumes.obb(v)
    local = (v - o.center) @ np.asarray(o.axes).T
    assert np.all(np.abs(local) <= np.asarray(o.half_extents) + eps)


def test_capsula_oblicua_obb_menor_que_aabb_menor_que_esfera():
    """Cápsula oblicua: volumen OBB < AABB < esfera (M9.8)."""
    v = load_mesh(MODELS_DIR / "capsula_oblicua_cc0.obj").vertices
    obb_vol = volumes.obb(v).volume()
    aabb_vol = volumes.aabb(v).volume()
    sphere_vol = volumes.bounding_sphere(v).volume()
    assert obb_vol < aabb_vol < sphere_vol


def test_cubo_formatos_se_lee_como_cubo():
    """El cubo escrito a mano se lee como 8 vértices y 12 triángulos que cubren el cubo (M9.2).

    Ejercita quads, `v/vt/vn`, `v//vn`, `v/vt`, índices negativos, `o`, `g`, `s`,
    `usemtl` y comentarios al final de línea. Un índice mal resuelto daría
    triángulos degenerados, repetidos o un área total distinta de 24.
    """
    path = MODELS_DIR / "cubo_formatos_cc0.obj"
    text = path.read_text(encoding="utf-8")
    for token in ("/", "//", " -", "\no ", "\ng ", "\nusemtl ", "#"):
        assert token in text, token

    mesh = load_mesh(path)
    assert mesh.vertex_count == 8
    assert mesh.triangle_count == 12

    v = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    corners = {tuple(int(c) for c in row) for row in v}
    assert corners == {(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)}

    tris = np.asarray(mesh.indices).reshape(-1, 3)
    assert len({tuple(sorted(t)) for t in tris.tolist()}) == 12
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    assert np.all(areas > 0)
    assert np.isclose(areas.sum(), 24.0)
    # Cada triángulo está en una cara del cubo: comparte una coordenada ±1.
    for t in tris:
        pts = v[t]
        assert any(np.all(pts[:, k] == pts[0, k]) for k in range(3))

    cleaned = validate_mesh(mesh, ModelLimits())
    assert cleaned.vertex_count == 8 and cleaned.triangle_count == 12
