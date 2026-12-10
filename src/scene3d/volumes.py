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


# --- primitivas para la BVH sobre instancias (Fase 10, tarea 44; R33.3) ----
# Puras y en float64. Sin culling (G17): solo sirven para construir y medir la
# jerarquía, nunca para descartar objetos.


def merge_spheres(a: Sphere, b: Sphere) -> Sphere:
    """Esfera mínima que contiene a las esferas `a` y `b`.

    Si una contiene a la otra, se devuelve la mayor. Si no, el diámetro va del punto
    de `a` más alejado de `b` al punto de `b` más alejado de `a`.
    """
    ca = np.asarray(a.center, dtype=np.float64)
    cb = np.asarray(b.center, dtype=np.float64)
    ra, rb = float(a.radius), float(b.radius)
    diff = cb - ca
    d = float(np.linalg.norm(diff))
    if d + rb <= ra:
        return Sphere(center=ca.copy(), radius=ra)
    if d + ra <= rb:
        return Sphere(center=cb.copy(), radius=rb)
    radius = 0.5 * (d + ra + rb)
    center = ca + diff * ((radius - ra) / d)
    return Sphere(center=center, radius=radius)


def aabb_union(boxes) -> AABB:
    """AABB mínima que contiene todas las cajas de `boxes` (iterable no vacío)."""
    boxes = list(boxes)
    if not boxes:
        raise ValueError("aabb_union necesita al menos una caja")
    mins = np.array([np.asarray(b.min, dtype=np.float64) for b in boxes])
    maxs = np.array([np.asarray(b.max, dtype=np.float64) for b in boxes])
    return AABB(min=mins.min(axis=0), max=maxs.max(axis=0))


def surface_area(mins, maxs) -> np.ndarray:
    """Área de superficie de cajas dadas por sus esquinas (vectorizado, (..., 3)).

    Las cajas vacías (min > max en algún eje) tienen área 0.
    """
    e = np.asarray(maxs, dtype=np.float64) - np.asarray(mins, dtype=np.float64)
    area = 2.0 * (e[..., 0] * e[..., 1] + e[..., 1] * e[..., 2] + e[..., 2] * e[..., 0])
    return np.where(np.any(e < 0.0, axis=-1), 0.0, area)


def aabb_surface_area(box: AABB) -> float:
    """Área de superficie de una AABB: 2·(xy + yz + zx). Es el coste de la SAH."""
    return float(surface_area(box.min, box.max))


def instance_volumes(base_volume, centers, scales):
    """Volúmenes en mundo de N instancias de una malla base (vectorizado, G18).

    Cada instancia aplica `p' = c_i + s_i·p` (escala uniforme + traslación, sin
    rotación), así que el volumen transformado contiene exactamente los vértices
    transformados. Devuelve:

    - Sphere → (centros (N,3), radios (N,))
    - AABB   → (mins (N,3), maxs (N,3))
    - OBB    → (centros (N,3), ejes (3,3) comunes, semiejes (N,3))
    """
    c = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    s = np.asarray(scales, dtype=np.float64).reshape(-1)
    if len(c) != len(s):
        raise ValueError("centers y scales deben tener el mismo número de instancias")
    if isinstance(base_volume, Sphere):
        bc = np.asarray(base_volume.center, dtype=np.float64)
        return c + s[:, None] * bc, s * float(base_volume.radius)
    if isinstance(base_volume, AABB):
        lo = np.asarray(base_volume.min, dtype=np.float64)
        hi = np.asarray(base_volume.max, dtype=np.float64)
        # s > 0 (escalas positivas): el orden min/max se conserva.
        return c + s[:, None] * lo, c + s[:, None] * hi
    if isinstance(base_volume, OBB):
        bc = np.asarray(base_volume.center, dtype=np.float64)
        h = np.asarray(base_volume.half_extents, dtype=np.float64)
        axes = np.asarray(base_volume.axes, dtype=np.float64)
        return c + s[:, None] * bc, axes.copy(), s[:, None] * h
    raise TypeError("instance_volumes espera una Sphere, AABB u OBB")


_CORNER_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64
)


def obb_corners_batch(centers, axes, half_extents) -> np.ndarray:
    """Esquinas (N, 8, 3) de N OBB, en el mismo orden que OBB.corners().

    `axes` puede ser (3,3) común a todas o (N,3,3) por caja (filas = ejes).
    """
    c = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    h = np.asarray(half_extents, dtype=np.float64).reshape(-1, 3)
    a = np.asarray(axes, dtype=np.float64)
    local = _CORNER_SIGNS[None, :, :] * h[:, None, :]  # (N, 8, 3)
    if a.ndim == 2:
        world = local @ a
    else:
        world = np.einsum("nkj,nji->nki", local, a)
    return c[:, None, :] + world


def aabb_corners_batch(mins, maxs) -> np.ndarray:
    """Esquinas (N, 8, 3) de N AABB, en el mismo orden que aabb_corners()."""
    lo = np.asarray(mins, dtype=np.float64).reshape(-1, 3)
    hi = np.asarray(maxs, dtype=np.float64).reshape(-1, 3)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    return center[:, None, :] + _CORNER_SIGNS[None, :, :] * half[:, None, :]


BOX_EDGES = _BOX_EDGES
