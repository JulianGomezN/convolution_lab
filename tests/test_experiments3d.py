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


# --- E11: BVH frente a fuerza bruta (Fase 10, tarea 53; R36) ------------

_E11_TIME_COLUMNS = ("cpu_ms_seleccion", "bvh_build_ms", "gpu_ms_media", "fps")


def _e11(manifest):
    return [r for r in _read_manifest(manifest) if r["experimento"] == "E11"]


def test_e11_rows_and_columns(ctx, tmp_path, small_settings):
    manifest = experiments3d.run_experiments3d(
        ctx, tmp_path / "e11", small_settings, quick=True, instance_counts=(100, 200), frames=6
    )
    rows = _e11(manifest)
    cols = experiments3d.MANIFEST_COLUMNS_3D
    # Columnas nuevas al final, sin cambiar las de E6–E10 (R36.3).
    new = ("lod_modo", "cpu_ms_seleccion", "nodos_visitados", "bvh_build_ms",
           "bvh_profundidad", "bvh_nodos", "bvh_solapamiento")
    # Justo después de las de E6–E10 (frame_cam); E12 añade las suyas detrás (R41.3).
    start = cols.index("frame_cam") + 1
    assert cols[start:start + len(new)] == new
    assert cols[0] == "experimento"
    for n in ("100", "200"):
        sub = [r for r in rows if r["instancias"] == n]
        build = [r for r in sub if r["lod_modo"] == "construccion"]
        assert {r["volumen"] for r in build} == {"esfera", "aabb", "obb"}
        for r in build:
            assert float(r["bvh_build_ms"]) >= 0 and int(r["bvh_nodos"]) >= 1
            assert float(r["bvh_solapamiento"]) > 0
        modes = [r for r in sub if r["lod_modo"] != "construccion"]
        assert {r["lod_modo"] for r in modes} == {"instancia", "bvh_exacto", "bvh_grupos"}
        assert len([r for r in modes if r["lod_modo"] == "bvh_grupos"]) == 3
        for r in modes:
            assert float(r["cpu_ms_seleccion"]) >= 0 and int(r["triangulos"]) > 0


def test_e11_exact_matches_instance_mode(ctx, tmp_path, small_settings):
    manifest = experiments3d.run_experiments3d(
        ctx, tmp_path / "e11", small_settings, quick=True, instance_counts=(150,), frames=8
    )
    rows = _e11(manifest)
    inst = next(r for r in rows if r["lod_modo"] == "instancia")
    exact = next(r for r in rows if r["lod_modo"] == "bvh_exacto")
    # R36.4: mismo resultado visual y mismos niveles que la fuerza bruta.
    for col in ("triangulos", "psnr", "ssim", "cambios_nivel"):
        assert inst[col] == exact[col]
    assert float(exact["nodos_visitados"]) >= 1


def test_e11_is_deterministic_except_times(ctx, tmp_path, small_settings):
    def strip(rows):
        return [{k: v for k, v in r.items() if k not in _E11_TIME_COLUMNS} for r in rows]

    m1 = experiments3d.run_experiments3d(ctx, tmp_path / "a", small_settings, quick=True, instance_counts=(100,), frames=6)
    m2 = experiments3d.run_experiments3d(ctx, tmp_path / "b", small_settings, quick=True, instance_counts=(100,), frames=6)
    assert strip(_e11(m1)) == strip(_e11(m2))


# --- E12: occlusion culling (Fase 11, tarea 61; R41) --------------------

_E12_TIME_COLUMNS = ("gpu_ms_media", "fps", "cpu_ms_oclusion", "cpu_ms_seleccion", "bvh_build_ms")


def _e12(manifest):
    return [r for r in _read_manifest(manifest) if r["experimento"] == "E12"]


def test_e12_rows_columns_and_quality(ctx, tmp_path, small_settings):
    manifest = experiments3d.run_experiments3d(
        ctx, tmp_path / "e12", small_settings, quick=True, instance_counts=(100, 200), frames=4
    )
    cols = experiments3d.MANIFEST_COLUMNS_3D
    new = ("oclusion_modo", "escena", "instancias_dibujadas", "nodos_consultados", "nodos_ocultos",
           "ocluidores_frac", "cpu_ms_oclusion")
    assert cols[-len(new):] == new
    rows = _e12(manifest)
    assert {r["escena"] for r in rows} == {"normal", "densa"}
    for scene_name, n in (("normal", "100"), ("normal", "200"), ("densa", "200")):
        sub = [r for r in rows if r["escena"] == scene_name and r["instancias"] == n]
        off = [r for r in sub if r["oclusion_modo"] == "apagado"]
        cull = [r for r in sub if r["oclusion_modo"] == "culling"]
        assert len(off) == 1 and len(cull) >= 1
        assert int(off[0]["instancias_dibujadas"]) == int(n)
        for r in cull:
            assert float(r["psnr"]) >= 50.0  # R41.4 (inf si es idéntica)
            assert int(r["instancias_dibujadas"]) <= int(n)
            assert int(r["triangulos"]) <= int(off[0]["triangulos"])
            assert float(r["cpu_ms_oclusion"]) >= 0.0
    # Barrido de la fracción de ocluidores en la cantidad de la escena densa (200 aquí).
    fracs = {r["ocluidores_frac"] for r in rows if r["escena"] == "densa" and r["oclusion_modo"] == "culling"}
    assert fracs == {"0.1", "0.25", "0.5"}


def test_e12_is_deterministic_except_times(ctx, tmp_path, small_settings):
    def strip(rows):
        return [{k: v for k, v in r.items() if k not in _E12_TIME_COLUMNS} for r in rows]

    m1 = experiments3d.run_experiments3d(ctx, tmp_path / "a", small_settings, quick=True, instance_counts=(100,), frames=4)
    m2 = experiments3d.run_experiments3d(ctx, tmp_path / "b", small_settings, quick=True, instance_counts=(100,), frames=4)
    assert strip(_e12(m1)) == strip(_e12(m2))
