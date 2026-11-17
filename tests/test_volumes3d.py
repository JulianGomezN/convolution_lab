"""Volúmenes envolventes: esfera, AABB, OBB y ajuste (tarea 31, R26)."""

import numpy as np
import pytest

from src.scene3d import volumes


def _rng_cloud(seed=0, n=200):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, 3)) * np.array([3.0, 1.0, 0.5])


def test_three_volumes_contain_all_vertices():
    v = _rng_cloud()
    sph = volumes.bounding_sphere(v)
    box = volumes.aabb(v)
    ob = volumes.obb(v)
    # Esfera.
    assert np.all(np.linalg.norm(v - sph.center, axis=1) <= sph.radius + 1e-6)
    # AABB.
    assert np.all(v >= box.min - 1e-6) and np.all(v <= box.max + 1e-6)
    # OBB: proyectar sobre los ejes y comprobar el rango.
    centered = v - ob.center
    proj = centered @ ob.axes.T
    assert np.all(np.abs(proj) <= ob.half_extents + 1e-6)


def test_obb_not_worse_than_aabb_on_rotated_shape():
    # Caja alargada rotada 45° en XY: la AABB crece, la OBB se mantiene ajustada.
    rng = np.random.default_rng(1)
    box_pts = rng.uniform(-1.0, 1.0, (300, 3)) * np.array([4.0, 0.5, 0.5])
    theta = np.pi / 4
    rot = np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]]
    )
    rotated = box_pts @ rot.T
    aabb_fit = volumes.fit_ratio(volumes.aabb(rotated), rotated)
    obb_fit = volumes.fit_ratio(volumes.obb(rotated), rotated)
    # Menor razón = mejor ajuste; la OBB no debe ser peor que la AABB.
    assert obb_fit <= aabb_fit + 1e-6


def test_fit_ratio_positive():
    v = _rng_cloud()
    assert volumes.fit_ratio(volumes.aabb(v), v) > 0
    assert volumes.fit_ratio(volumes.obb(v), v) > 0
    assert volumes.fit_ratio(volumes.bounding_sphere(v), v) > 0


def test_effective_radius_is_positive():
    v = _rng_cloud()
    assert volumes.bounding_sphere(v).effective_radius() > 0
    assert volumes.aabb(v).effective_radius() > 0
    assert volumes.obb(v).effective_radius() > 0


def test_obb_corners_count():
    v = _rng_cloud()
    corners = volumes.obb(v).corners()
    assert corners.shape == (8, 3)


def test_empty_vertices_raise():
    with pytest.raises(ValueError):
        volumes.aabb(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        volumes.bounding_sphere(np.zeros((0, 3)))


def test_box_wire_has_12_edges():
    v = _rng_cloud()
    segs = volumes.box_wire(volumes.aabb(v))
    assert segs.shape == (24, 3)  # 12 aristas × 2 puntos
    segs_obb = volumes.box_wire(volumes.obb(v))
    assert segs_obb.shape == (24, 3)


def test_sphere_wire_segments_on_surface():
    sph = volumes.Sphere(center=np.array([1.0, 2.0, 3.0]), radius=2.0)
    segs = volumes.sphere_wire(sph, segments=24)
    # Cada punto está sobre la superficie de la esfera (distancia = radio).
    d = np.linalg.norm(segs - sph.center, axis=1)
    np.testing.assert_allclose(d, 2.0, atol=1e-5)
    assert len(segs) % 2 == 0


def test_wire_segments_dispatch():
    v = _rng_cloud()
    assert volumes.wire_segments(volumes.bounding_sphere(v)).shape[1] == 3
    assert volumes.wire_segments(volumes.aabb(v)).shape == (24, 3)
    assert volumes.wire_segments(volumes.obb(v)).shape == (24, 3)


def test_aabb_corners_inside_box():
    v = _rng_cloud()
    box = volumes.aabb(v)
    corners = volumes.aabb_corners(box)
    assert corners.shape == (8, 3)
    assert np.all(corners >= box.min - 1e-6) and np.all(corners <= box.max + 1e-6)
