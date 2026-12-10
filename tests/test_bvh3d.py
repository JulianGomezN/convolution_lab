"""BVH sobre las instancias: construcción SAH, volúmenes de nodo, LOD exacto y por
grupos, alambre por profundidad (Fase 10, tareas 45–52; R33–R35).

La BVH nunca descarta (G17, R19): todo corte cubre las N instancias.
"""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.scene3d import bvh, lod, meshes, scene, volumes
from src.scene3d.camera import OrbitCamera, trajectory

THR = (64.0, 32.0, 16.0, 8.0)
N_LEVELS = 5
H = 720

_MESH = meshes.torus_knot(32, 8)
_BASE = {
    bvh.KIND_SPHERE: volumes.bounding_sphere(_MESH.vertices),
    bvh.KIND_AABB: volumes.aabb(_MESH.vertices),
    bvh.KIND_OBB: volumes.obb(_MESH.vertices),
}


def _scene(n, seed=1234, leaf_size=8, bins=12, extent=20.0):
    inst = scene.make_instances(n, seed, base_radius=_BASE[bvh.KIND_SPHERE].radius, extent=extent)
    tree, vols = bvh.build_for_instances(inst, _BASE, leaf_size=leaf_size, bins=bins)
    return inst, tree, vols


def _world_vertices(inst, idx):
    """Vértices de la malla base transformados por las instancias `idx` (K·V, 3)."""
    v = _MESH.vertices.astype(np.float64)
    c = inst.centers[idx].astype(np.float64)
    s = inst.scales[idx].astype(np.float64)
    return (c[:, None, :] + s[:, None, None] * v[None]).reshape(-1, 3)


_sizes = st.integers(1, 300)
_seeds = st.integers(0, 2**31 - 1)


# --- construcción SAH (tarea 45; R33.1, R33.2, R33.4) -------------------


# Feature: escena-3d-lod (Fase 10), Property: cada instancia está en exactamente una
# hoja y la raíz cubre N.
@given(_sizes, _seeds, st.integers(1, 16))
def test_leaves_partition_instances(n, seed, leaf_size):
    """**Validates: Requirements 33.2**"""
    _, tree, _ = _scene(n, seed, leaf_size=leaf_size)
    assert tree.start[0] == 0 and tree.count[0] == n
    assert np.array_equal(np.sort(tree.order), np.arange(n))
    leaves = np.nonzero(tree.is_leaf)[0]
    slots = np.concatenate([np.arange(tree.start[i], tree.start[i] + tree.count[i]) for i in leaves])
    assert np.array_equal(np.sort(slots), np.arange(n))
    # Hijos: tramos contiguos que parten exactamente el del padre.
    for i in np.nonzero(~tree.is_leaf)[0]:
        a, b = tree.left[i], tree.right[i]
        assert a > i and b > i
        assert tree.start[a] == tree.start[i]
        assert tree.start[b] == tree.start[a] + tree.count[a]
        assert tree.count[a] + tree.count[b] == tree.count[i]
        assert tree.depth[a] == tree.depth[b] == tree.depth[i] + 1
    # Binario completo: hojas = internos + 1.
    assert tree.is_leaf.sum() == (~tree.is_leaf).sum() + 1


# Feature: escena-3d-lod (Fase 10), Property: la AABB de cada nodo contiene las AABB
# de sus instancias; el tamaño de hoja está acotado.
@given(_sizes, _seeds, st.integers(1, 16))
def test_node_aabb_contains_instances_and_leaf_size(n, seed, leaf_size):
    """**Validates: Requirements 33.1, 33.3**"""
    inst, tree, _ = _scene(n, seed, leaf_size=leaf_size)
    lo, hi = volumes.instance_volumes(_BASE[bvh.KIND_AABB], inst.centers, inst.scales)
    for i in range(tree.n_nodes):
        idx = tree.node_instances(i)
        assert np.all(tree.bmin[i] <= lo[idx]) and np.all(tree.bmax[i] >= hi[idx])
    for i in np.nonzero(tree.is_leaf)[0]:
        assert tree.count[i] <= 4 * leaf_size


def test_identical_centers_cannot_split():
    centers = np.zeros((50, 3))
    tree = bvh.build_sah(centers, (centers - 1.0, centers + 1.0), leaf_size=4)
    assert tree.n_nodes == 1 and tree.count[0] == 50


@given(st.integers(2, 200), _seeds)
def test_build_is_deterministic(n, seed):
    """**Validates: Requirements 33.4**"""
    _, t1, _ = _scene(n, seed)
    _, t2, _ = _scene(n, seed)
    for name in ("order", "left", "right", "start", "count", "depth", "bmin", "bmax"):
        assert np.array_equal(getattr(t1, name), getattr(t2, name))


def test_build_rejects_bad_shapes():
    with pytest.raises(ValueError):
        bvh.build_sah(np.zeros((0, 3)), (np.zeros((0, 3)), np.zeros((0, 3))))
    with pytest.raises(ValueError):
        bvh.build_sah(np.zeros((4, 2)), (np.zeros((4, 3)), np.zeros((4, 3))))
    with pytest.raises(ValueError):
        bvh.build_sah(np.zeros((4, 3)), (np.zeros((3, 3)), np.zeros((4, 3))))
    with pytest.raises(ValueError):
        bvh.build_sah(np.zeros((4, 3)), (np.zeros((4, 3)), np.ones((4, 3))), leaf_size=0)


def _median_sah_cost(centers, mins, maxs, leaf_size):
    """Coste SAH de un árbol partido por la mediana del eje más largo (referencia)."""
    def area(idx):
        return float(volumes.surface_area(mins[idx].min(axis=0), maxs[idx].max(axis=0)))

    root = area(np.arange(len(centers)))
    total = 0.0
    stack = [np.arange(len(centers))]
    while stack:
        idx = stack.pop()
        if len(idx) <= leaf_size:
            total += area(idx) * len(idx) / root
            continue
        total += area(idx) / root
        c = centers[idx]
        ax = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
        srt = idx[np.argsort(c[:, ax], kind="stable")]
        mid = len(idx) // 2
        stack += [srt[:mid], srt[mid:]]
    return total


def test_sah_not_worse_than_median_split_10k():
    inst, tree, _ = _scene(10_000)
    lo, hi = volumes.instance_volumes(_BASE[bvh.KIND_AABB], inst.centers, inst.scales)
    median = _median_sah_cost(inst.centers.astype(np.float64), lo, hi, tree.leaf_size)
    assert bvh.sah_cost(tree) <= median
    # Demo: árbol razonable para 10k instancias.
    assert 8 <= tree.max_depth <= 40
    assert tree.n_nodes < 2 * 10_000


# --- volúmenes de nodo y estadísticas (tarea 46; R33.3, R33.5) ----------


# Feature: escena-3d-lod (Fase 10), Property: esfera, AABB y OBB de cada nodo contienen
# los vértices transformados de sus instancias.
@given(st.integers(1, 120), _seeds)
def test_node_volumes_contain_instance_vertices(n, seed):
    """**Validates: Requirements 33.3**"""
    inst, tree, vols = _scene(n, seed, leaf_size=4)
    tol = 1e-6
    for i in range(tree.n_nodes):
        pts = _world_vertices(inst, tree.node_instances(i))
        s, a, o = vols[bvh.KIND_SPHERE], vols[bvh.KIND_AABB], vols[bvh.KIND_OBB]
        assert np.all(np.linalg.norm(pts - s.centers[i], axis=1) <= s.radii[i] * (1 + 1e-9) + tol)
        assert np.all(pts >= a.mins[i] - tol) and np.all(pts <= a.maxs[i] + tol)
        proj = (pts - o.centers[i]) @ o.axes[i].T
        assert np.all(np.abs(proj) <= o.halves[i] + tol)


@given(st.integers(2, 150), _seeds)
def test_parent_volume_contains_children(n, seed):
    """**Validates: Requirements 33.3**"""
    _, tree, vols = _scene(n, seed, leaf_size=4)
    tol = 1e-6
    s, a, o = vols[bvh.KIND_SPHERE], vols[bvh.KIND_AABB], vols[bvh.KIND_OBB]
    for i in np.nonzero(~tree.is_leaf)[0]:
        for c in (tree.left[i], tree.right[i]):
            d = np.linalg.norm(s.centers[c] - s.centers[i])
            assert d + s.radii[c] <= s.radii[i] * (1 + 1e-9) + tol
            assert np.all(a.mins[i] <= a.mins[c] + tol) and np.all(a.maxs[i] >= a.maxs[c] - tol)
            corners = volumes.obb_corners_batch(o.centers[[c]], o.axes[[c]], o.halves[[c]])[0]
            proj = (corners - o.centers[i]) @ o.axes[i].T
            assert np.all(np.abs(proj) <= o.halves[i] + tol)


def test_node_volumes_get_and_unknown_kind():
    _, tree, vols = _scene(30)
    assert isinstance(vols[bvh.KIND_SPHERE].get(0), volumes.Sphere)
    assert isinstance(vols[bvh.KIND_AABB].get(0), volumes.AABB)
    assert isinstance(vols[bvh.KIND_OBB].get(0), volumes.OBB)
    with pytest.raises(ValueError):
        bvh.node_volumes(tree, None, "cilindro")


def test_stats_are_coherent_and_boxes_fit_better():
    _, tree, vols = _scene(2000)
    stats = bvh.bvh_stats(tree, vols)
    assert stats["hojas"] == stats["internos"] + 1
    assert stats["nodos"] == tree.n_nodes
    assert stats["profundidad_max"] == tree.max_depth
    assert stats["hoja_media"] == pytest.approx(2000 / stats["hojas"])
    assert stats["coste_sah"] > 0
    assert 0.0 <= stats["interseccion_hermanos_aabb"] <= 1.0
    # Demo (R33.5): las cajas se ajustan mejor que las esferas en la raíz.
    v_root = {k: float(vols[k].volume[0]) for k in bvh.KINDS}
    assert v_root[bvh.KIND_AABB] < v_root[bvh.KIND_SPHERE]
    assert "nodos" in bvh.describe(tree)


# --- LOD exacto (tarea 48; R34.2, R34.4, R34.5) -------------------------

_cams = st.builds(
    OrbitCamera,
    yaw=st.floats(-math.pi, math.pi),
    pitch=st.floats(-1.4, 1.4),
    distance=st.floats(0.5, 200.0),
)


# Feature: escena-3d-lod (Fase 10), Property: el modo BVH exacto da los mismos niveles
# que la fuerza bruta (tamaño/distancia, con y sin histéresis).
@given(
    st.integers(1, 400),
    _seeds,
    _cams,
    st.booleans(),
    st.booleans(),
    st.floats(0.5, 2.0),
    st.integers(1, 12),
)
def test_exact_equals_brute_force(n, seed, cam, by_size, hyst, k, leaf_size):
    """**Validates: Requirements 34.2, 34.4**"""
    inst, tree, _ = _scene(n, seed, leaf_size=leaf_size)
    thr = THR if by_size else (5.0, 10.0, 20.0, 40.0)
    prev = np.random.default_rng(seed).integers(0, N_LEVELS, n) if hyst else None
    band = 4.0 if hyst else 0.0
    ref = scene.select_levels(
        inst, cam, H, thr, N_LEVELS, by_size=by_size, prev_levels=prev,
        hysteresis_band=band, effective_radius_scale=k,
    )
    got, visited = bvh.select_levels_exact(
        tree, inst, cam, H, thr, N_LEVELS, by_size=by_size, prev_levels=prev,
        hysteresis_band=band, effective_radius_scale=k,
    )
    assert np.array_equal(got, ref)
    assert 1 <= visited <= tree.n_nodes
    assert sum(len(g) for g in scene.group_by_level(got, N_LEVELS)) == n


def test_exact_visits_few_nodes_when_far():
    inst, tree, _ = _scene(10_000)
    far = OrbitCamera(distance=900.0)
    ref = scene.select_levels(inst, far, H, THR, N_LEVELS)
    got, visited = bvh.select_levels_exact(tree, inst, far, H, THR, N_LEVELS)
    assert np.array_equal(got, ref)
    assert visited < tree.n_nodes // 10


def test_exact_along_trajectory_matches_and_is_deterministic():
    inst, tree, _ = _scene(3000)
    for cam in trajectory(7, 12):
        a, va = bvh.select_levels_exact(tree, inst, cam, H, THR, N_LEVELS)
        b, vb = bvh.select_levels_exact(tree, inst, cam, H, THR, N_LEVELS)
        assert np.array_equal(a, b) and va == vb
        assert np.array_equal(a, scene.select_levels(inst, cam, H, THR, N_LEVELS))


# --- LOD por grupos (tarea 49; R34.3, R34.4, R34.5) ---------------------


# Feature: escena-3d-lod (Fase 10), Property: el corte por grupos cubre las N
# instancias sin duplicados y los niveles están en rango.
@given(
    st.integers(1, 400), _seeds, _cams, st.sampled_from(bvh.KINDS), st.floats(1.0, 200.0),
    st.booleans(), st.booleans(),
)
def test_groups_cut_covers_all(n, seed, cam, kind, group_px, by_size, hyst):
    """**Validates: Requirements 34.3, 34.4**"""
    inst, tree, vols = _scene(n, seed)
    thr = THR if by_size else (5.0, 10.0, 20.0, 40.0)
    prev = np.zeros(n, dtype=np.int64) if hyst else None
    levels, cut = bvh.select_levels_groups(
        tree, vols[kind], inst, cam, H, thr, N_LEVELS, group_px, by_size=by_size,
        prev_levels=prev, hysteresis_band=4.0 if hyst else 0.0,
    )
    slots = np.concatenate([np.arange(tree.start[c], tree.start[c] + tree.count[c]) for c in cut])
    assert np.array_equal(np.sort(slots), np.arange(n))  # sin huecos ni duplicados
    assert levels.shape == (n,) and levels.min() >= 0 and levels.max() < N_LEVELS
    # Nivel común por grupo (sin histéresis).
    if not hyst:
        for c in cut:
            assert len(np.unique(levels[tree.node_instances(c)])) == 1


def test_groups_deterministic_and_closer_refines():
    inst, tree, vols = _scene(5000)
    v = vols[bvh.KIND_SPHERE]
    near, far = OrbitCamera(distance=10.0), OrbitCamera(distance=150.0)
    a, ca = bvh.select_levels_groups(tree, v, inst, near, H, THR, N_LEVELS, 64.0)
    b, cb = bvh.select_levels_groups(tree, v, inst, near, H, THR, N_LEVELS, 64.0)
    assert np.array_equal(a, b) and np.array_equal(ca, cb)
    _, cf = bvh.select_levels_groups(tree, v, inst, far, H, THR, N_LEVELS, 64.0)
    assert len(ca) >= len(cf)
    assert len(cf) < tree.is_leaf.sum()  # lejos se agrupa por encima de las hojas


def test_groups_with_huge_threshold_is_single_group():
    inst, tree, vols = _scene(500)
    levels, cut = bvh.select_levels_groups(
        tree, vols[bvh.KIND_AABB], inst, OrbitCamera(), H, THR, N_LEVELS, 1e9
    )
    assert list(cut) == [0]
    assert len(np.unique(levels)) == 1


# --- alambre por profundidad (tarea 52; R35.2) --------------------------


@pytest.mark.parametrize("kind,per_node", [(bvh.KIND_SPHERE, 2 * 144), (bvh.KIND_AABB, 24), (bvh.KIND_OBB, 24)])
def test_wire_segments_per_depth(kind, per_node):
    _, tree, vols = _scene(1000)
    for depth in (0, 1, 3, tree.max_depth):
        segs, nodes = bvh.wire_segments_at_depth(tree, vols[kind], depth)
        assert segs.dtype == np.float32 and segs.shape == (len(nodes) * per_node, 3)
        # El corte a esa profundidad cubre las N instancias.
        assert tree.count[bvh.nodes_at_depth(tree, depth)].sum() == 1000
    assert len(bvh.nodes_at_depth(tree, 0)) == 1


def test_wire_segments_capped():
    _, tree, vols = _scene(5000, leaf_size=1)
    depth = min(10, tree.max_depth)
    assert len(bvh.nodes_at_depth(tree, depth)) > 100
    segs, nodes = bvh.wire_segments_at_depth(tree, vols[bvh.KIND_AABB], depth, max_nodes=100)
    assert len(nodes) <= 100 and segs.shape[0] == len(nodes) * 24


def test_aabb_wire_matches_box_wire():
    _, tree, vols = _scene(50)
    segs = bvh.wire_segments_for_nodes(vols[bvh.KIND_AABB], [0])
    np.testing.assert_allclose(segs, volumes.box_wire(vols[bvh.KIND_AABB].get(0)), atol=1e-5)
    segs = bvh.wire_segments_for_nodes(vols[bvh.KIND_OBB], [0])
    np.testing.assert_allclose(segs, volumes.box_wire(vols[bvh.KIND_OBB].get(0)), atol=1e-5)
    assert bvh.wire_segments_for_nodes(vols[bvh.KIND_AABB], []).shape == (0, 3)


def test_bvh_never_discards_projected_size_helper_unchanged():
    # Sanidad: el modo exacto usa la misma fórmula que lod.projected_size.
    assert lod.projected_size(1.0, 10.0, 45.0, H) == pytest.approx(H / (10.0 * math.tan(math.radians(22.5))))
