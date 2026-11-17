"""Extensión opcional: jerarquía de esferas al estilo QSplat (tarea 42; R31).

Referencia metodológica: Rusinkiewicz y Levoy (2000), *QSplat: A Multiresolution
Point Rendering System for Large Meshes*, SIGGRAPH 2000. Se construye una jerarquía
de esferas envolventes sobre una malla procedural grande y se recorre dependiente de
la vista: se baja por el árbol hasta que el tamaño proyectado de una esfera es
suficientemente pequeño (R31.2).

SIN culling (R19, R31.3): el árbol solo decide el nivel de detalle; nunca descarta
objetos. El recorrido es determinista con la misma cámara (R31.4). Lógica pura (sin
GPU) para poder testearla, como el resto de la selección de LOD (G10).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.scene3d import lod


@dataclass
class SphereNode:
    """Nodo de la jerarquía: esfera envolvente de un subconjunto de vértices."""

    center: np.ndarray  # (3,)
    radius: float
    point_indices: np.ndarray  # índices de vértices que cubre
    children: list["SphereNode"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children


def _bounding_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    center = points.mean(axis=0)
    radius = float(np.max(np.linalg.norm(points - center, axis=1))) if len(points) else 0.0
    return center, radius


def build_hierarchy(vertices: np.ndarray, leaf_size: int = 8, max_depth: int = 20) -> SphereNode:
    """Construye la jerarquía de esferas partiendo la nube por su eje más largo (R31.1).

    Partición binaria recursiva por la mediana del eje de mayor extensión (como un
    k-d tree), con una esfera envolvente en cada nodo. Determinista.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("vertices debe tener forma (N, 3)")
    all_idx = np.arange(len(v))

    def build(idx: np.ndarray, depth: int) -> SphereNode:
        pts = v[idx]
        center, radius = _bounding_sphere(pts)
        node = SphereNode(center=center, radius=radius, point_indices=idx)
        if len(idx) <= leaf_size or depth >= max_depth:
            return node
        extent = pts.max(axis=0) - pts.min(axis=0)
        axis = int(np.argmax(extent))
        order = np.argsort(pts[:, axis], kind="stable")
        mid = len(idx) // 2
        left = idx[order[:mid]]
        right = idx[order[mid:]]
        if len(left) == 0 or len(right) == 0:
            return node  # no se puede partir más
        node.children = [build(left, depth + 1), build(right, depth + 1)]
        return node

    return build(all_idx, 0)


def traverse(root: SphereNode, camera, fbo_height: int, pixel_threshold: float) -> list[SphereNode]:
    """Recorre el árbol y devuelve los nodos de corte dependientes de la vista (R31.2).

    Baja por el árbol mientras el tamaño proyectado de la esfera supere el umbral;
    se detiene (toma el nodo) cuando el tamaño proyectado es suficientemente pequeño
    o es una hoja. NUNCA descarta nodos: todo nodo del árbol acaba representado por sí
    mismo o por sus hijos (R31.3). Determinista con la misma cámara (R31.4).
    """
    eye = camera.eye()
    cut: list[SphereNode] = []

    def visit(node: SphereNode) -> None:
        d = float(np.linalg.norm(eye - node.center))
        px = float(lod.projected_size(node.radius, d, camera.fov_y_deg, fbo_height))
        if node.is_leaf or px <= pixel_threshold:
            cut.append(node)  # suficientemente pequeño: se representa este nodo
        else:
            for child in node.children:
                visit(child)

    visit(root)
    return cut


def covered_point_count(cut: list[SphereNode]) -> int:
    """Nº total de puntos cubiertos por el corte (sin culling, deben ser todos)."""
    if not cut:
        return 0
    return int(sum(len(node.point_indices) for node in cut))
