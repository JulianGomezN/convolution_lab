"""Planificación del occlusion culling por nodos de la BVH (Fase 11, tarea 56; R38).

Lógica pura (CPU, numpy, sin GPU). En un fotograma con Modo_Oclusión "medir" o
"culling", el corte de la BVH a una profundidad se reparte en:

- **Ocluidores**: la fracción `occluder_frac` de nodos más cercanos al ojo. Se dibujan
  primero, sin query; su z-buffer es el que tapa al resto.
- **Candidatos**: los demás. Se consulta su AABB con una occlusion query contra ese
  z-buffer (`SceneRenderer.query_boxes`); solo se dibujan los visibles (en "culling").

Un candidato con el ojo dentro de su caja, o muy cerca (< 2·near), se marca visible
sin query: el plano cercano recortaría su caja y la query diría "oculto" en falso.

Es conservador porque, sin rotación por instancia (G18), la AABB de un nodo contiene
las AABB de todas sus instancias. Relajación acotada de G7/R19: solo se usa con el
modo "culling" (G19, R37).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.scene3d import bvh as _bvh

OCCLUSION_OFF, OCCLUSION_MEASURE, OCCLUSION_CULL = "apagado", "medir", "culling"


@dataclass(frozen=True)
class OcclusionPlan:
    """Reparto del corte de la BVH para un fotograma (R38)."""

    depth: int  # profundidad efectiva del corte (acotada a la máxima)
    occluders: np.ndarray  # (A,) nodos dibujados primero, sin query
    candidates: np.ndarray  # (B,) nodos que se consultan
    forced_visible: np.ndarray  # (B,) bool: candidato visible sin query (R38.4)

    @property
    def queried(self) -> np.ndarray:
        """Candidatos que sí lanzan query (no forzados)."""
        return self.candidates[~self.forced_visible]


def box_distance(eye: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """Distancia mínima del ojo a cajas (M, 3); 0 si el ojo está dentro."""
    eye = np.asarray(eye, dtype=np.float64)
    nearest = np.clip(eye[None, :], mins, maxs)
    return np.linalg.norm(nearest - eye[None, :], axis=1)


def plan_occlusion(tree, eye, depth: int, occluder_frac: float, near: float = 0.05) -> OcclusionPlan:
    """Ocluidores y candidatos del corte de la BVH a `depth` (R38.1–R38.4).

    Orden por distancia mínima del ojo a la AABB del nodo, empates por índice de nodo
    (orden estable, determinista). Los primeros `ceil(frac·C)` son ocluidores.
    """
    if not 0.0 <= float(occluder_frac) <= 1.0:
        raise ValueError("occluder_frac debe estar en [0, 1]")
    d = min(max(int(depth), 0), tree.max_depth)
    cut = _bvh.nodes_at_depth(tree, d)  # índices crecientes; cubre las N instancias
    dist = box_distance(eye, tree.bmin[cut], tree.bmax[cut])
    order = cut[np.argsort(dist, kind="stable")]
    dist_sorted = np.sort(dist, kind="stable")
    n_occ = int(math.ceil(float(occluder_frac) * len(order)))
    occluders = order[:n_occ]
    candidates = order[n_occ:]
    forced = dist_sorted[n_occ:] < 2.0 * float(near)
    return OcclusionPlan(depth=d, occluders=occluders, candidates=candidates, forced_visible=forced)


def visible_instance_mask(tree, nodes) -> np.ndarray:
    """Máscara booleana (N,) de las instancias cubiertas por `nodes`."""
    nodes = np.asarray(nodes, dtype=np.int64)
    mask = np.zeros(tree.n_instances, dtype=bool)
    if len(nodes):
        slots = _bvh._ranges(tree.start[nodes], tree.count[nodes])
        mask[tree.order[slots]] = True
    return mask


def box_triangles(mins, maxs) -> np.ndarray:
    """Vértices (36·M, 3) float32: los 12 triángulos de cada caja, en mundo (R39.1)."""
    lo = np.asarray(mins, dtype=np.float64).reshape(-1, 3)
    hi = np.asarray(maxs, dtype=np.float64).reshape(-1, 3)
    # Esquinas con el orden de signos de volumes.aabb_corners: índice = 4·x + 2·y + z.
    corners = np.stack(
        [np.where([sx, sy, sz], hi, lo) for sx in (0, 1) for sy in (0, 1) for sz in (0, 1)],
        axis=1,
    )  # (M, 8, 3)
    faces = np.array(
        [
            [0, 1, 3], [0, 3, 2],  # -X
            [4, 6, 7], [4, 7, 5],  # +X
            [0, 4, 5], [0, 5, 1],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 2, 6], [0, 6, 4],  # -Z
            [1, 5, 7], [1, 7, 3],  # +Z
        ],
        dtype=np.int64,
    ).reshape(-1)
    return corners[:, faces, :].reshape(-1, 3).astype(np.float32)
