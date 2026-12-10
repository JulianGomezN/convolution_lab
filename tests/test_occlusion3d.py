"""Planificación del occlusion culling por nodos de la BVH (Fase 11, tarea 56; R38)."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.scene3d import bvh, meshes, occlusion, scene, volumes

_MESH = meshes.icosphere(1)
_BASE = {
    bvh.KIND_SPHERE: volumes.bounding_sphere(_MESH.vertices),
    bvh.KIND_AABB: volumes.aabb(_MESH.vertices),
    bvh.KIND_OBB: volumes.obb(_MESH.vertices),
}


def _tree(n, seed=1234):
    inst = scene.make_instances(n, seed, base_radius=_BASE[bvh.KIND_SPHERE].radius)
    tree, _ = bvh.build_for_instances(inst, _BASE)
    return tree


_eyes = st.tuples(*(st.floats(-60, 60, allow_nan=False) for _ in range(3))).map(np.array)


# Feature: escena-3d-lod (Fase 11), Property: ocluidores y candidatos son una partición
# del corte, cubren N y los ocluidores son los más cercanos.
@given(st.integers(1, 300), st.integers(0, 2**31 - 1), _eyes, st.integers(0, 12), st.floats(0.0, 1.0))
def test_plan_partitions_cut_and_orders_by_distance(n, seed, eye, depth, frac):
    """**Validates: Requirements 38.1, 38.2, 38.3**"""
    tree = _tree(n, seed)
    plan = occlusion.plan_occlusion(tree, eye, depth, frac)
    cut = bvh.nodes_at_depth(tree, min(depth, tree.max_depth))
    both = np.concatenate([plan.occluders, plan.candidates])
    assert np.array_equal(np.sort(both), np.sort(cut))
    assert len(plan.occluders) == math.ceil(frac * len(cut))
    assert plan.forced_visible.shape == plan.candidates.shape
    assert occlusion.visible_instance_mask(tree, both).all()
    if len(plan.occluders) and len(plan.candidates):
        d_occ = occlusion.box_distance(eye, tree.bmin[plan.occluders], tree.bmax[plan.occluders])
        d_can = occlusion.box_distance(eye, tree.bmin[plan.candidates], tree.bmax[plan.candidates])
        assert d_occ.max() <= d_can.min()
    again = occlusion.plan_occlusion(tree, eye, depth, frac)
    assert np.array_equal(again.occluders, plan.occluders)
    assert np.array_equal(again.candidates, plan.candidates)


def test_frac_extremes_and_depth_clamp():
    tree = _tree(2000)
    eye = np.array([0.0, 0.0, 60.0])
    all_occ = occlusion.plan_occlusion(tree, eye, 6, 1.0)
    assert len(all_occ.candidates) == 0
    no_occ = occlusion.plan_occlusion(tree, eye, 6, 0.0)
    assert len(no_occ.occluders) == 0
    deep = occlusion.plan_occlusion(tree, eye, 99, 0.25)
    assert deep.depth == tree.max_depth
    with pytest.raises(ValueError):
        occlusion.plan_occlusion(tree, eye, 6, 1.5)


def test_eye_inside_box_forces_visible():
    tree = _tree(500)
    # Ojo en el centro de la raíz: con frac 0 el corte a profundidad 0 es la raíz.
    eye = 0.5 * (tree.bmin[0] + tree.bmax[0])
    plan = occlusion.plan_occlusion(tree, eye, 0, 0.0)
    assert list(plan.candidates) == [0] and plan.forced_visible.all()
    assert len(plan.queried) == 0
    far = occlusion.plan_occlusion(tree, np.array([0.0, 0.0, 500.0]), 0, 0.0)
    assert not far.forced_visible.any() and list(far.queried) == [0]


def test_visible_instance_mask_matches_nodes():
    tree = _tree(800)
    nodes = bvh.nodes_at_depth(tree, 3)[::2]
    mask = occlusion.visible_instance_mask(tree, nodes)
    expected = np.zeros(800, dtype=bool)
    for nd in nodes:
        expected[tree.node_instances(nd)] = True
    assert np.array_equal(mask, expected)
    assert not occlusion.visible_instance_mask(tree, []).any()


def test_box_triangles_cover_box_surface():
    tris = occlusion.box_triangles(np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 2.0, 3.0]]))
    assert tris.shape == (36, 3) and tris.dtype == np.float32
    t = tris.reshape(12, 3, 3).astype(np.float64)
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    assert area == pytest.approx(2 * (1 * 2 + 2 * 3 + 3 * 1))
