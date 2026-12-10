"""Unit tests del Catálogo_de_Modelos (spec carga-modelos-obj, tarea 6.1).

Usan carpetas en tmp_path: no dependen de la lista exacta de assets/models/.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.scene3d import catalog
from src.scene3d.catalog import (
    ORIGIN_BUNDLED,
    ORIGIN_CMDLINE,
    ORIGIN_IMPORTED,
    ORIGIN_PROCEDURAL,
    build_catalog,
    describe_entry,
    next_index,
    with_cmdline_entry,
)
from src.scene3d.source import Scene3DOpenError
from src.scene3d.validator import ModelLimits

TRI_OBJ = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


def _touch(folder: Path, name: str, text: str = TRI_OBJ) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_text(text, encoding="utf-8")
    return p


@pytest.fixture
def dirs(tmp_path):
    models = tmp_path / "models"
    imported = models / "importados"
    for name in ("zeta.obj", "Beta.OBJ", "alfa.ply", "alfa.mtl", "notas.txt"):
        _touch(models, name)
    (models / "carpeta.obj").mkdir()  # carpeta con extensión: no es archivo regular
    for name in ("yy.obj", "aa.Ply", "mat.mtl"):
        _touch(imported, name)
    return models, imported


def test_order_and_filtering(dirs):
    models, imported = dirs
    cat = build_catalog(models, imported, shapes=("icosfera", "nudo_toroidal"))
    assert [e.origin for e in cat] == [ORIGIN_PROCEDURAL] + [ORIGIN_BUNDLED] * 3 + [ORIGIN_IMPORTED] * 2
    assert [e.name for e in cat[1:]] == ["alfa.ply", "Beta.OBJ", "zeta.obj", "aa.Ply", "yy.obj"]
    assert cat[0].path is None and cat[0].shape == "icosfera"
    assert {e.license for e in cat[1:4]} == {"CC0"}
    assert {e.license for e in cat[4:]} == {"aportado por el usuario"}


def test_deterministic(dirs):
    models, imported = dirs
    assert build_catalog(models, imported) == build_catalog(models, imported)


def test_missing_imported_dir_is_empty(tmp_path):
    models = tmp_path / "models"
    _touch(models, "a.obj")
    cat = build_catalog(models, models / "importados")
    assert [e.origin for e in cat] == [ORIGIN_PROCEDURAL, ORIGIN_BUNDLED]
    # Ninguna carpeta: solo el procedural.
    assert len(build_catalog(tmp_path / "no", tmp_path / "no2")) == 1


def test_describe_entry_valid_invalid_and_procedural(tmp_path):
    models = tmp_path / "models"
    _touch(models, "bien.obj")
    _touch(models, "mal.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n")
    _touch(models, "plano.obj", "v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n")
    cat = build_catalog(models, models / "importados", shapes=("icosfera",))
    by_name = {e.name: e for e in cat}
    limits = ModelLimits()

    assert describe_entry(by_name["bien.obj"], limits) == ("CC0", 3, 1, None)
    lic, v, t, reason = describe_entry(by_name["mal.obj"], limits)
    assert (lic, v, t) == ("CC0", None, None) and "línea" in reason
    _, v, t, reason = describe_entry(by_name["plano.obj"], limits)
    assert v is None and "degenerada" in reason

    lic, v, t, reason = describe_entry(cat[0], limits)
    assert reason is None and t == 5120 and v > 0  # icosfera nivel 0


def test_describe_entry_limits(tmp_path):
    _touch(tmp_path, "m.obj")
    entry = build_catalog(tmp_path, tmp_path / "x")[1]
    _, v, _, reason = describe_entry(entry, ModelLimits(max_bytes=4))
    assert v is None and "bytes" in reason


@pytest.mark.parametrize(
    "current, n, step, expected",
    [(0, 5, 1, 1), (4, 5, 1, 0), (0, 5, -1, 4), (2, 5, -1, 1), (0, 1, 1, 0), (0, 1, -1, 0)],
)
def test_next_index(current, n, step, expected):
    assert next_index(current, n, step) == expected


def test_next_index_empty_raises():
    with pytest.raises(ValueError):
        next_index(0, 0, 1)


def test_with_cmdline_entry_inside_catalog(dirs):
    models, imported = dirs
    cat = build_catalog(models, imported)
    new_cat, idx = with_cmdline_entry(cat, imported / "yy.obj")
    assert new_cat == cat and cat[idx].name == "yy.obj"
    # Misma ruta escrita de otra forma (relativa con ..).
    _, idx2 = with_cmdline_entry(cat, models / "importados" / ".." / "zeta.obj")
    assert cat[idx2].name == "zeta.obj"


def test_with_cmdline_entry_outside_catalog(dirs, tmp_path):
    models, imported = dirs
    outside = _touch(tmp_path / "otro", "mio.obj")
    cat = build_catalog(models, imported)
    new_cat, idx = with_cmdline_entry(cat, outside)
    assert idx == 1 and len(new_cat) == len(cat) + 1
    assert new_cat[1].origin == ORIGIN_CMDLINE and new_cat[1].path == outside
    assert new_cat[0] == cat[0] and new_cat[2:] == cat[1:]


def test_scene3d_open_error_lists_by_origin(dirs):
    models, _ = dirs
    err = Scene3DOpenError("x.obj", "el archivo no existe", models_dir=models)
    msg = str(err)
    assert err.available == ["alfa.ply", "Beta.OBJ", "zeta.obj"]
    assert err.imported == ["aa.Ply", "yy.obj"]
    i_inc = msg.index("Modelos incluidos")
    i_imp = msg.index("Modelos importados")
    assert i_inc < msg.index("zeta.obj") < i_imp < msg.index("yy.obj")


def test_imported_dir_constant():
    assert catalog.IMPORTED_DIR == catalog.MODELS_DIR / "importados"


# --- step_catalog: teclas A/D con relectura del disco (tarea 11.3, M7.1–M7.3) ---


def test_step_catalog_picks_up_new_import_and_keeps_position(tmp_path):
    models, imported = tmp_path / "models", tmp_path / "models" / "importados"
    _touch(models, "b.obj")
    old = build_catalog(models, imported)  # [procedural, b.obj]
    _touch(imported, "nuevo.obj")  # importado mientras la app corre
    fresh = build_catalog(models, imported)
    cat, idx = catalog.step_catalog(old, 1, fresh, +1)  # desde b.obj, D
    assert [e.name for e in cat][idx] == "nuevo.obj"
    cat, idx = catalog.step_catalog(old, 0, fresh, -1)  # desde procedural, A: vuelve al final
    assert cat[idx].name == "nuevo.obj"


def test_step_catalog_keeps_cmdline_entry(tmp_path):
    models, imported = tmp_path / "models", tmp_path / "models" / "importados"
    _touch(models, "b.obj")
    ext = _touch(tmp_path / "fuera", "ext.obj")
    old, start = with_cmdline_entry(build_catalog(models, imported), ext)
    fresh = build_catalog(models, imported)
    cat, idx = catalog.step_catalog(old, start, fresh, +1)
    assert [e.origin for e in cat] == [ORIGIN_PROCEDURAL, ORIGIN_CMDLINE, ORIGIN_BUNDLED]
    assert cat[idx].name == "b.obj"
    cat, idx = catalog.step_catalog(cat, idx, fresh, -1)
    assert cat[idx].origin == ORIGIN_CMDLINE


def test_step_catalog_current_entry_deleted_falls_back_to_clamped_index(tmp_path):
    models, imported = tmp_path / "models", tmp_path / "models" / "importados"
    _touch(models, "a.obj")
    gone = _touch(models, "b.obj")
    old = build_catalog(models, imported)  # [procedural, a, b]
    gone.unlink()
    fresh = build_catalog(models, imported)  # [procedural, a]
    cat, idx = catalog.step_catalog(old, 2, fresh, +1)
    assert idx == next_index(1, len(cat), +1) == 0
