"""Volúmenes envolventes: esfera, AABB y OBB (PCA con numpy) — tarea 31.

Los tres contienen todos los vértices de una malla (R26.2). La OBB se orienta por
análisis de componentes principales (autovectores de la covarianza), así se ajusta
mejor o igual que la AABB en formas rotadas (R26.4). El `fit_ratio` mide el ajuste
(volumen del envolvente / volumen de referencia de la malla).

Sin culling (R19): los volúmenes solo sirven para estimar el tamaño en pantalla
(radio efectivo para la fórmula de tamaño proyectado, R25.2), nunca para descartar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sphere:
    center: np.ndarray  # (3,)
    radius: float

    def effective_radius(self) -> float:
        """Radio que entra en la fórmula de tamaño proyectado (R25.2, R26.5)."""
        return float(self.radius)

    def volume(self) -> float:
        return 4.0 / 3.0 * np.pi * self.radius**3


@dataclass(frozen=True)
class AABB:
    min: np.ndarray  # (3,)
    max: np.ndarray  # (3,)

    @property
    def extent(self) -> np.ndarray:
        return self.max - self.min

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.min + self.max)

    def effective_radius(self) -> float:
        """Media diagonal de la caja (R26.5)."""
        return float(0.5 * np.linalg.norm(self.extent))

    def volume(self) -> float:
        return float(np.prod(self.extent))


@dataclass(frozen=True)
class OBB:
    center: np.ndarray  # (3,)
    axes: np.ndarray  # (3, 3): filas = ejes ortonormales
    half_extents: np.ndarray  # (3,)

    def effective_radius(self) -> float:
        return float(np.linalg.norm(self.half_extents))

    def volume(self) -> float:
        return float(np.prod(2.0 * self.half_extents))

    def corners(self) -> np.ndarray:
        """Las 8 esquinas de la caja en coordenadas de mundo (para el wireframe)."""
        signs = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            dtype=np.float64,
        )
        local = signs * self.half_extents  # (8, 3)
        return self.center + local @ self.axes  # axes filas → mundo


def _verts(vertices) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("vertices debe tener forma (N, 3)")
    if len(v) == 0:
        raise ValueError("se necesita al menos un vértice")
    return v


def bounding_sphere(vertices) -> Sphere:
    """Esfera que contiene todos los vértices (centro = centroide) (R26.2).

    No es la esfera mínima (problema de Welzl), pero contiene todos los vértices y
    basta para estimar el tamaño en pantalla. El centro en el centroide da un radio
    razonable sin dependencias.
    """
    v = _verts(vertices)
    center = v.mean(axis=0)
    radius = float(np.max(np.linalg.norm(v - center, axis=1)))
    return Sphere(center=center, radius=radius)


def aabb(vertices) -> AABB:
    """Caja alineada a ejes que contiene todos los vértices (R26.2)."""
    v = _verts(vertices)
    return AABB(min=v.min(axis=0), max=v.max(axis=0))


def obb(vertices) -> OBB:
    """Caja orientada por PCA que contiene todos los vértices (R26.1, R26.2).

    Ejes = autovectores de la covarianza (componentes principales). La caja se
    dimensiona al rango de las proyecciones de los vértices sobre esos ejes, y el
    centro es el punto medio de ese rango, de modo que contiene todos los vértices.
    """
    v = _verts(vertices)
    mean = v.mean(axis=0)
    centered = v - mean
    cov = np.cov(centered, rowvar=False)
    cov = np.atleast_2d(cov)
    # Autovectores de una matriz simétrica: eigh (ortonormales, reales).
    _, eigvecs = np.linalg.eigh(cov)
    axes = eigvecs.T  # filas = ejes
    proj = centered @ axes.T  # (N, 3) coordenadas en el sistema de los ejes
    lo = proj.min(axis=0)
    hi = proj.max(axis=0)
    half = 0.5 * (hi - lo)
    center_local = 0.5 * (hi + lo)
    center = mean + center_local @ axes
    return OBB(center=center, axes=axes, half_extents=half)


def mesh_reference_volume(vertices) -> float:
    """Volumen de referencia de la malla para el ajuste (R26.3).

    Se usa el volumen de la AABB de la nube como aproximación barata y estable del
    "tamaño" de la malla (un casco convexo exacto requeriría más maquinaria). El
    ajuste es relativo y sirve para comparar esfera/AABB/OBB entre sí.
    """
    box = aabb(vertices)
    vol = box.volume()
    return vol if vol > 0.0 else 1e-12


def fit_ratio(volume_obj, vertices) -> float:
    """Razón volumen del envolvente / volumen de referencia de la malla (R26.3).

    Cuanto más cercano a 1 (por arriba), mejor se ajusta el envolvente.
    """
    ref = mesh_reference_volume(vertices)
    return float(volume_obj.volume() / ref)


# --- geometría de alambre (R26.6) ---------------------------------------
# Cada función devuelve un array (2*E, 3) float32: pares consecutivos de puntos
# forman E segmentos, listos para dibujar con moderngl.LINES. Coordenadas de mundo.

# Las 12 aristas de una caja como pares de índices de sus 8 esquinas.
_BOX_EDGES = (
    (0, 1), (1, 3), (3, 2), (2, 0),  # cara -X (según el orden de corners/AABB)
    (4, 5), (5, 7), (7, 6), (6, 4),  # cara +X
    (0, 4), (1, 5), (2, 6), (3, 7),  # aristas longitudinales
)


def aabb_corners(box: "AABB") -> np.ndarray:
    """Las 8 esquinas de una AABB, en el mismo orden de signos que OBB.corners()."""
    signs = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=np.float64,
    )
    half = 0.5 * box.extent
    return box.center + signs * half


def _edges_from_corners(corners: np.ndarray) -> np.ndarray:
    segs = []
    for a, b in _BOX_EDGES:
        segs.append(corners[a])
        segs.append(corners[b])
    return np.asarray(segs, dtype=np.float32)


def box_wire(volume) -> np.ndarray:
    """Segmentos de línea de las 12 aristas de una AABB u OBB (R26.6)."""
    if isinstance(volume, AABB):
        return _edges_from_corners(aabb_corners(volume))
    if isinstance(volume, OBB):
        return _edges_from_corners(volume.corners())
    raise TypeError("box_wire espera una AABB o una OBB")


def sphere_wire(sphere: "Sphere", segments: int = 48) -> np.ndarray:
    """Tres círculos ortogonales (ecuador y dos meridianos) de una esfera (R26.6)."""
    c = np.asarray(sphere.center, dtype=np.float64)
    r = float(sphere.radius)
    t = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    cos, sin = np.cos(t), np.sin(t)
    zero = np.zeros_like(t)
    circles = [
        np.stack([cos, sin, zero], axis=1),  # plano XY
        np.stack([cos, zero, sin], axis=1),  # plano XZ
        np.stack([zero, cos, sin], axis=1),  # plano YZ
    ]
    segs = []
    for circle in circles:
        pts = c + r * circle
        for i in range(segments):
            segs.append(pts[i])
            segs.append(pts[(i + 1) % segments])
    return np.asarray(segs, dtype=np.float32)


def wire_segments(volume) -> np.ndarray:
    """Segmentos de línea del volumen (esfera → 3 círculos; AABB/OBB → 12 aristas)."""
    if isinstance(volume, Sphere):
        return sphere_wire(volume)
    return box_wire(volume)
