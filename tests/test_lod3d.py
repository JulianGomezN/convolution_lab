"""Selección de LOD, tamaño proyectado e histéresis (tareas 27, 33; R25, R27)."""

import math

import numpy as np
import pytest

from src.scene3d import lod


def test_projected_size_matches_numpy_reference():
    # px = H·r / (d·tan(fov/2)).
    H, fov = 720, 45.0
    r, d = 1.0, 10.0
    expected = H * r / (d * math.tan(math.radians(fov) / 2.0))
    got = lod.projected_size(r, d, fov, H)
    assert abs(float(got) - expected) < 1e-6


def test_projected_size_array():
    px = lod.projected_size([1.0, 2.0], [10.0, 10.0], 45.0, 720)
    assert px.shape == (2,)
    assert px[1] > px[0]  # radio mayor → más píxeles


def test_projected_size_handles_zero_distance():
    px = lod.projected_size(1.0, 0.0, 45.0, 720)
    assert np.isfinite(px)


def test_select_by_size_levels():
    thr = [64, 32, 16, 8]
    assert int(lod.select_by_size(100.0, thr)) == 0
    assert int(lod.select_by_size(40.0, thr)) == 1
    assert int(lod.select_by_size(20.0, thr)) == 2
    assert int(lod.select_by_size(10.0, thr)) == 3
    assert int(lod.select_by_size(4.0, thr)) == 4  # K umbrales → K+1 niveles


def test_selection_monotonic_with_distance():
    # A mayor distancia, el nivel por tamaño es igual o más grosero (R25.8).
    thr = [64, 32, 16, 8]
    distances = np.linspace(1.0, 200.0, 50)
    px = lod.projected_size(1.0, distances, 45.0, 720)
    levels = lod.select_by_size(px, thr)
    assert np.all(np.diff(levels) >= 0)


def test_select_by_distance_monotonic():
    thr = [5.0, 15.0, 40.0, 100.0]
    distances = np.linspace(1.0, 200.0, 50)
    levels = lod.select_by_distance(distances, thr)
    assert np.all(np.diff(levels) >= 0)


def test_hysteresis_no_oscillation_at_constant_size():
    thr = [64, 32, 16, 8]
    band = 8.0
    # px justo en un umbral: sin histéresis oscilaría; con histéresis se queda.
    px = 32.0
    level = 1
    for _ in range(100):
        level = int(lod.select_with_hysteresis(px, thr, level, band))
    # Repetir con px constante no cambia el nivel.
    again = int(lod.select_with_hysteresis(px, thr, level, band))
    assert again == level


def test_hysteresis_reduces_or_equals_popping():
    thr = [64.0, 32.0, 16.0, 8.0]
    band = 10.0
    # Secuencia de px que cruza el umbral 32 de ida y vuelta (ruido alrededor).
    seq = []
    base = np.array([33.0, 31.0, 33.0, 31.0, 33.0, 31.0, 33.0, 31.0])
    # Sin histéresis.
    no_h = [int(lod.select_by_size(px, thr)) for px in base]
    # Con histéresis (estado arrastrado).
    with_h = []
    level = int(lod.select_by_size(base[0], thr))
    for px in base:
        level = int(lod.select_with_hysteresis(px, thr, level, band))
        with_h.append(level)
    assert lod.popping_count(with_h) <= lod.popping_count(no_h)


def test_popping_count():
    assert lod.popping_count([0, 0, 1, 1, 2, 2, 1]) == 3
    assert lod.popping_count([2, 2, 2]) == 0
    assert lod.popping_count([5]) == 0


def test_level_colors_shape():
    c = lod.level_colors(5)
    assert c.shape == (5, 3)
    many = lod.level_colors(8)
    assert many.shape == (8, 3)


def test_empty_thresholds_raise():
    with pytest.raises(ValueError):
        lod.select_by_size(10.0, [])
    with pytest.raises(ValueError):
        lod.select_by_distance(10.0, [])


def test_volume_changes_lod_of_some_instance_without_culling():
    """Cambiar de volumen (esfera/AABB/OBB) con su radio efectivo REAL cambia el nivel
    de al menos una instancia, sin descartar ninguna (E, R19.4, R25.8, R26.5)."""
    from src.scene3d import meshes, scene, volumes
    from src.scene3d.camera import OrbitCamera

    verts = meshes.levels_for("nudo_toroidal")[0].vertices  # forma alargada/curvada
    r_sphere = volumes.bounding_sphere(verts).effective_radius()
    r_aabb = volumes.aabb(verts).effective_radius()
    r_obb = volumes.obb(verts).effective_radius()
    # Escalas relativas a la esfera (como las calcula el controlador, de la malla real).
    scale = {"esfera": 1.0, "aabb": r_aabb / r_sphere, "obb": r_obb / r_sphere}
    assert scale["aabb"] > 1.05 and scale["obb"] > 1.05  # los tres difieren de verdad

    n = 300
    inst = scene.make_instances(n, seed=7, base_radius=r_sphere)
    cam = OrbitCamera(distance=5.0)
    thr = (40.0, 20.0, 10.0, 5.0)
    n_levels = 5

    def levels(sc):
        return scene.select_levels(inst, cam, 480, thr, n_levels, by_size=True, effective_radius_scale=sc)

    l_sphere = levels(scale["esfera"])
    l_aabb = levels(scale["aabb"])
    # Al menos una instancia cambia de nivel al pasar de esfera a AABB.
    assert int(np.sum(l_sphere != l_aabb)) >= 1
    # Sin culling: cada volumen asigna un nivel a las N instancias (R19.4).
    for arr in (l_sphere, l_aabb, levels(scale["obb"])):
        assert arr.shape == (n,)
        assert np.all((arr >= 0) & (arr < n_levels))


def test_uniform_radius_scale_preserves_distance_monotonicity():
    """Escalar el radio efectivo por volumen no rompe la monotonía con la distancia
    (R25.8): es un factor uniforme para todas las instancias."""
    thr = [64, 32, 16, 8]
    distances = np.linspace(1.0, 200.0, 50)
    for sc in (1.0, 1.39, 0.8):
        px = lod.projected_size(1.0 * sc, distances, 45.0, 720)
        levels = lod.select_by_size(px, thr)
        assert np.all(np.diff(levels) >= 0)
