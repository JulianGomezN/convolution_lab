"""Unit tests del Importador (spec carga-modelos-obj, M5)."""

import os

import pytest

from src.scene3d import importer
from src.scene3d.importer import (
    STATUS_EXISTING,
    STATUS_IMPORTED,
    STATUS_REJECTED,
    import_model,
    sanitize_catalog_name,
)
from src.scene3d.validator import ModelLimits, ModelValidationError

TETRA = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n"
TETRA_B = TETRA.replace(b"v 0 0 1", b"v 0 0 2")


def _write(path, data):
    path.write_bytes(data)
    return path


def _snapshot(folder):
    if not folder.exists():
        return None
    return {p.name: p.read_bytes() for p in folder.iterdir()}


@pytest.mark.parametrize(
    "stem, expected",
    [
        ("Árbol Ñandú", "arbol_nandu"),
        ("mi--modelo__v2", "mi--modelo_v2"),
        ("a   b", "a_b"),
        ("", "modelo"),
        ("CON", "con_obj"),
        ("lpt9", "lpt9_obj"),
        ("com10", "com10"),
        ("x" * 100, "x" * 64),
    ],
)
def test_sanitize_catalog_name(stem, expected):
    assert sanitize_catalog_name(stem) == expected


def test_importacion_valida_crea_carpeta_y_copia_bytes(tmp_path):
    src = _write(tmp_path / "Mi Tetra.OBJ", TETRA)
    dest = tmp_path / "importados"
    res = import_model(src, ModelLimits(), dest)
    assert res.status == STATUS_IMPORTED
    assert res.path == dest / "mi_tetra.obj"
    assert res.path.read_bytes() == TETRA
    assert (res.vertices, res.triangles) == (4, 4)
    assert "mi_tetra.obj" in res.message
    assert [p.name for p in dest.iterdir()] == ["mi_tetra.obj"]


def test_reimportar_identico_no_copia(tmp_path):
    src = _write(tmp_path / "t.obj", TETRA)
    dest = tmp_path / "importados"
    import_model(src, ModelLimits(), dest)
    before = _snapshot(dest)
    res = import_model(src, ModelLimits(), dest)
    assert res.status == STATUS_EXISTING
    assert "ya estaba importado" in res.message
    assert _snapshot(dest) == before


def test_colision_con_contenido_distinto_usa_sufijos(tmp_path):
    dest = tmp_path / "importados"
    srcs = []
    for sub, data in [("a", TETRA), ("b", TETRA_B), ("c", TETRA.replace(b"v 1 0 0", b"v 3 0 0"))]:
        (tmp_path / sub).mkdir()
        srcs.append(_write(tmp_path / sub / "t.obj", data))
    a, b, c = srcs
    assert import_model(a, ModelLimits(), dest).path.name == "t.obj"
    assert import_model(b, ModelLimits(), dest).path.name == "t_2.obj"
    assert import_model(c, ModelLimits(), dest).path.name == "t_3.obj"
    assert import_model(b, ModelLimits(), dest).status == STATUS_EXISTING


@pytest.mark.parametrize("caso", ["inexistente", "carpeta", "stl", "invalido", "grande"])
def test_rechazos_dejan_la_carpeta_intacta(tmp_path, caso):
    dest = tmp_path / "importados"
    dest.mkdir()
    _write(dest / "previo.obj", TETRA)
    before = _snapshot(dest)
    limits = ModelLimits()
    if caso == "inexistente":
        src = tmp_path / "no_hay.obj"
    elif caso == "carpeta":
        src = tmp_path / "dir.obj"
        src.mkdir()
    elif caso == "stl":
        src = _write(tmp_path / "m.stl", TETRA)
    elif caso == "invalido":
        src = _write(tmp_path / "m.obj", b"v 0 0 0\nf 1 2 3\n")
    else:
        src = _write(tmp_path / "m.obj", TETRA)
        limits = ModelLimits(max_bytes=10)
    res = import_model(src, limits, dest)
    assert res.status == STATUS_REJECTED
    assert isinstance(res.error, ModelValidationError)
    assert str(src) in res.message
    with pytest.raises(ModelValidationError):
        res.raise_if_rejected()
    assert _snapshot(dest) == before


def test_rechazo_no_crea_la_carpeta(tmp_path):
    dest = tmp_path / "importados"
    res = import_model(_write(tmp_path / "m.obj", b"v 0 0 0\n"), ModelLimits(), dest)
    assert res.status == STATUS_REJECTED
    assert not dest.exists()


def test_error_de_escritura_no_deja_parciales(tmp_path, monkeypatch):
    src = _write(tmp_path / "t.obj", TETRA)
    dest = tmp_path / "importados"
    dest.mkdir()

    def falla(*_a, **_k):
        raise OSError("disco lleno")

    monkeypatch.setattr(importer.os, "replace", falla)
    res = import_model(src, ModelLimits(), dest)
    assert res.status == STATUS_REJECTED
    assert "disco lleno" in res.message
    assert list(dest.iterdir()) == []


def test_aviso_de_materiales(tmp_path):
    src = _write(tmp_path / "t.obj", b"mtllib t.mtl\nusemtl rojo\n" + TETRA)
    res = import_model(src, ModelLimits(), tmp_path / "importados")
    assert res.status == STATUS_IMPORTED
    assert any("materiales" in w for w in res.warnings)
    assert [p.name for p in (tmp_path / "importados").iterdir()] == ["t.obj"]


def test_aviso_sin_backend_no_falla(tmp_path, monkeypatch):
    monkeypatch.setattr(importer, "decimation_backend", lambda: None)
    res = import_model(_write(tmp_path / "t.obj", TETRA), ModelLimits(), tmp_path / "imp")
    assert res.status == STATUS_IMPORTED
    assert any("requirements-3d.txt" in w for w in res.warnings)
