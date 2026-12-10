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


# --- primitivas para la BVH (Fase 10, tarea 44; R33.3) ------------------

from hypothesis import given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

_coord = st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False)
_vec = st.tuples(_coord, _coord, _coord).map(np.array)
_rad = st.floats(0.0, 20.0, allow_nan=False, allow_infinity=False)


def _contains_sphere(outer, inner, tol=1e-7):
    d = np.linalg.norm(np.asarray(inner.center) - np.asarray(outer.center))
    return d + inner.radius <= outer.radius * (1 + tol) + tol


# Feature: escena-3d-lod (Fase 10), Property: la unión de esferas contiene a ambas.
@given(_vec, _rad, _vec, _rad)
def test_merge_spheres_contains_both(ca, ra, cb, rb):
    """**Validates: Requirements 33.3**"""
    a, b = volumes.Sphere(ca, ra), volumes.Sphere(cb, rb)
    m = volumes.merge_spheres(a, b)
    assert _contains_sphere(m, a) and _contains_sphere(m, b)
    # Mínima: no mayor que la esfera trivial que encierra ambas desde el centro de a.
    d = np.linalg.norm(cb - ca)
    assert m.radius <= max(ra, d + rb) + 1e-9


def test_merge_spheres_nested_returns_outer():
    big = volumes.Sphere(np.zeros(3), 10.0)
    small = volumes.Sphere(np.array([1.0, 0.0, 0.0]), 2.0)
    assert volumes.merge_spheres(big, small).radius == 10.0
    assert volumes.merge_spheres(small, big).radius == 10.0


def test_merge_spheres_disjoint_is_exact():
    a = volumes.Sphere(np.zeros(3), 1.0)
    b = volumes.Sphere(np.array([10.0, 0.0, 0.0]), 1.0)
    m = volumes.merge_spheres(a, b)
    assert m.radius == pytest.approx(6.0)
    np.testing.assert_allclose(m.center, [5.0, 0.0, 0.0])


# Feature: escena-3d-lod (Fase 10), Property: la unión de AABB contiene a sus operandos.
@given(st.lists(st.tuples(_vec, _vec), min_size=1, max_size=6))
def test_aabb_union_contains_operands(pairs):
    """**Validates: Requirements 33.3**"""
    boxes = [volumes.AABB(np.minimum(p, q), np.maximum(p, q)) for p, q in pairs]
    u = volumes.aabb_union(boxes)
    for b in boxes:
        assert np.all(u.min <= b.min) and np.all(u.max >= b.max)


def test_aabb_union_empty_raises():
    with pytest.raises(ValueError):
        volumes.aabb_union([])


def test_surface_area_known_cases():
    assert volumes.aabb_surface_area(volumes.AABB(np.zeros(3), np.ones(3))) == pytest.approx(6.0)
    assert volumes.aabb_surface_area(volumes.AABB(np.zeros(3), np.array([1.0, 2.0, 3.0]))) == pytest.approx(22.0)
    # Caja plana: solo dos caras.
    assert volumes.aabb_surface_area(volumes.AABB(np.zeros(3), np.array([2.0, 3.0, 0.0]))) == pytest.approx(12.0)
    # Vectorizado y cajas vacías → 0.
    a = volumes.surface_area(np.zeros((2, 3)), np.array([[1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]))
    np.testing.assert_allclose(a, [6.0, 0.0])


# Feature: escena-3d-lod (Fase 10), Property: el volumen de instancia contiene los
# vértices transformados (escala uniforme + traslación).
@given(st.integers(0, 10_000), st.integers(1, 8))
def test_instance_volumes_contain_transformed_vertices(seed, n):
    """**Validates: Requirements 33.3**"""
    rng = np.random.default_rng(seed)
    verts = rng.standard_normal((40, 3)) * np.array([3.0, 1.0, 0.5])
    centers = rng.uniform(-20, 20, (n, 3))
    scales = rng.uniform(0.3, 1.5, n)
    world = centers[:, None, :] + scales[:, None, None] * verts[None]  # (n, V, 3)
    tol = 1e-6

    sc, sr = volumes.instance_volumes(volumes.bounding_sphere(verts), centers, scales)
    assert np.all(np.linalg.norm(world - sc[:, None, :], axis=2) <= sr[:, None] + tol)

    lo, hi = volumes.instance_volumes(volumes.aabb(verts), centers, scales)
    assert np.all(world >= lo[:, None, :] - tol) and np.all(world <= hi[:, None, :] + tol)

    oc, oa, oh = volumes.instance_volumes(volumes.obb(verts), centers, scales)
    proj = (world - oc[:, None, :]) @ oa.T
    assert np.all(np.abs(proj) <= oh[:, None, :] + tol)


def test_instance_volumes_rejects_mismatch_and_type():
    with pytest.raises(ValueError):
        volumes.instance_volumes(volumes.Sphere(np.zeros(3), 1.0), np.zeros((2, 3)), np.ones(3))
    with pytest.raises(TypeError):
        volumes.instance_volumes("caja", np.zeros((1, 3)), np.ones(1))


def test_corner_batches_match_single():
    ob = volumes.obb(_rng_cloud(3))
    batch = volumes.obb_corners_batch(ob.center[None], ob.axes, ob.half_extents[None])
    np.testing.assert_allclose(batch[0], ob.corners())
    batch2 = volumes.obb_corners_batch(ob.center[None], ob.axes[None], ob.half_extents[None])
    np.testing.assert_allclose(batch2[0], ob.corners())
    box = volumes.aabb(_rng_cloud(4))
    np.testing.assert_allclose(volumes.aabb_corners_batch(box.min[None], box.max[None])[0], volumes.aabb_corners(box))
