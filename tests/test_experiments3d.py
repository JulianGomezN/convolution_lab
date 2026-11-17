"""Experimentos E6-E10 de la etapa 3D (tarea 38; R30)."""

import csv

import pytest

from src.config import Scene3DSettings
from src.scene3d import experiments3d


@pytest.fixture
def small_settings():
    return Scene3DSettings(
        fbo_size=(48, 48),
        fov_deg=45.0,
        instances=150,
        seed=7,
        lod_pixel_thresholds=(40.0, 20.0, 10.0, 5.0),
        hysteresis_band=4.0,
        shapes=("icosfera",),
    )


def _read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_experiments3d_manifest_and_columns(ctx, tmp_path, small_settings):
    out = tmp_path / "exp3d"
    manifest = experiments3d.run_experiments3d(
        ctx, out, small_settings, quick=True, instance_counts=(100, 200), frames=8
    )
    assert manifest.exists()
    rows = _read_manifest(manifest)
    # Columnas nuevas presentes (R30.1, G12).
    assert set(experiments3d.MANIFEST_COLUMNS_3D) == set(rows[0].keys())
    experiments = {r["experimento"] for r in rows}
    assert {"E6", "E7", "E8", "E9", "E10"} <= experiments


def test_e6_has_lod_on_and_off_per_instance_count(ctx, tmp_path, small_settings):
    out = tmp_path / "exp3d"
    manifest = experiments3d.run_experiments3d(
        ctx, out, small_settings, quick=True, instance_counts=(100, 200), frames=6
    )
    rows = [r for r in _read_manifest(manifest) if r["experimento"] == "E6"]
    # Dos cantidades × (LOD off, LOD on) = 4 filas.
    assert len(rows) == 4
    for n in ("100", "200"):
        subset = [r for r in rows if r["instancias"] == n]
        assert {r["lod_on"] for r in subset} == {"0", "1"}
        # Con LOD off hay al menos tantos triángulos como con LOD on.
        tri_off = int(next(r["triangulos"] for r in subset if r["lod_on"] == "0"))
        tri_on = int(next(r["triangulos"] for r in subset if r["lod_on"] == "1"))
        assert tri_off >= tri_on


def test_e9_reports_popping_for_hysteresis(ctx, tmp_path, small_settings):
    out = tmp_path / "exp3d"
    manifest = experiments3d.run_experiments3d(
        ctx, out, small_settings, quick=True, instance_counts=(100,), frames=12
    )
    e9 = [r for r in _read_manifest(manifest) if r["experimento"] == "E9"]
    assert {r["histeresis_on"] for r in e9} == {"0", "1"}
    pop_off = int(next(r["cambios_nivel"] for r in e9 if r["histeresis_on"] == "0"))
    pop_on = int(next(r["cambios_nivel"] for r in e9 if r["histeresis_on"] == "1"))
    assert pop_on <= pop_off  # la histéresis reduce o iguala el popping (R27.4)


def test_experiments3d_is_deterministic(ctx, tmp_path, small_settings):
    out1 = tmp_path / "a"
    out2 = tmp_path / "b"
    m1 = experiments3d.run_experiments3d(ctx, out1, small_settings, quick=True, instance_counts=(100,), frames=8)
    m2 = experiments3d.run_experiments3d(ctx, out2, small_settings, quick=True, instance_counts=(100,), frames=8)
    r1 = [r for r in _read_manifest(m1) if r["experimento"] in ("E8", "E9")]
    r2 = [r for r in _read_manifest(m2) if r["experimento"] in ("E8", "E9")]
    # Las métricas deterministas (ajuste, popping, niveles) son idénticas (R30.4).
    assert r1 == r2
