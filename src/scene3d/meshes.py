"""Mallas procedurales deterministas (tarea 24).

Icosfera con subdivisión 0–4 y nudo toroidal con resolución variable. Sin
dependencias externas: la misma entrada produce exactamente la misma malla (R23.1).
El número de triángulos es estrictamente decreciente del nivel más detallado al
menos detallado (R23.6, R28.5).

Cada malla es un `Mesh(vertices, normals, indices)` con `vertices`/`normals` de forma
(V, 3) float32 e `indices` de forma (T, 3) uint32. `triangle_count` = T.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray  # (V, 3) float32
    normals: np.ndarray  # (V, 3) float32
    indices: np.ndarray  # (T, 3) uint32

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0])

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])


# --- icosfera ------------------------------------------------------------

def _icosahedron() -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Vértices e índices del icosaedro base (20 caras)."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
            (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
            (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
        ],
        dtype=np.float64,
    )
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    return verts, faces


def icosphere(subdivisions: int) -> Mesh:
    """Icosfera por subdivisión del icosaedro (subdivisions 0..4) (R23.1).

    Cada subdivisión cuadruplica las caras: 20, 80, 320, 1280, 5120 triángulos.
    Determinista: no usa aleatoriedad. Los vértices están sobre la esfera unidad, así
    que la normal de cada vértice es su propia posición normalizada.
    """
    if not (0 <= subdivisions <= 4):
        raise ValueError("subdivisions debe estar entre 0 y 4")
    verts, faces = _icosahedron()
    verts = [v / np.linalg.norm(v) for v in verts]
    cache: dict[tuple[int, int], int] = {}

    def midpoint(i: int, j: int) -> int:
        key = (min(i, j), max(i, j))
        if key in cache:
            return cache[key]
        m = (verts[i] + verts[j]) / 2.0
        m = m / np.linalg.norm(m)
        verts.append(m)
        idx = len(verts) - 1
        cache[key] = idx
        return idx

    for _ in range(subdivisions):
        new_faces = []
        for a, b, c in faces:
            ab = midpoint(a, b)
            bc = midpoint(b, c)
            ca = midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces

    v = np.array(verts, dtype=np.float32)
    n = v.copy()  # sobre la esfera unidad, normal = posición
    idx = np.array(faces, dtype=np.uint32)
    return Mesh(vertices=v, normals=n, indices=idx)


# --- nudo toroidal -------------------------------------------------------

def torus_knot(segments: int, sides: int, p: int = 2, q: int = 3, radius: float = 1.0,
               tube: float = 0.3) -> Mesh:
    """Nudo toroidal (p, q) como tubo cerrado (R23.1).

    `segments` = muestras a lo largo de la curva; `sides` = muestras alrededor del
    tubo. Triángulos = 2·segments·sides. Determinista. Normales hacia fuera del tubo.
    """
    if segments < 3 or sides < 3:
        raise ValueError("segments y sides deben ser >= 3")

    def curve(u: float) -> np.ndarray:
        # u en [0, 2π). Curva del nudo toroidal (p, q).
        cu = math.cos(u)
        r = radius * (2.0 + math.cos(q * u / p if p else u))
        x = r * math.cos(p * u / p if p else u) if False else r * math.cos(u)
        # Parametrización estándar del nudo (p, q):
        pu = p * u
        qu = q * u
        rr = 2.0 + math.cos(qu)
        return np.array(
            [math.cos(pu) * rr, math.sin(pu) * rr, -math.sin(qu)],
            dtype=np.float64,
        ) * (radius * 0.5)

    verts = np.empty((segments * sides, 3), dtype=np.float64)
    norms = np.empty_like(verts)
    two_pi = 2.0 * math.pi
    eps = 1e-4
    for i in range(segments):
        u = two_pi * i / segments
        c = curve(u)
        # Marco de Frenet aproximado por diferencias finitas (determinista).
        t = curve(u + eps) - curve(u - eps)
        t = t / (np.linalg.norm(t) + 1e-12)
        # normal del marco
        n_ref = curve(u + eps) + curve(u - eps) - 2.0 * c
        if np.linalg.norm(n_ref) < 1e-9:
            n_ref = np.array([0.0, 0.0, 1.0])
        n_ref = n_ref - np.dot(n_ref, t) * t
        n_ref = n_ref / (np.linalg.norm(n_ref) + 1e-12)
        b = np.cross(t, n_ref)
        for j in range(sides):
            v = two_pi * j / sides
            offset = math.cos(v) * n_ref + math.sin(v) * b
            pos = c + tube * offset
            verts[i * sides + j] = pos
            norms[i * sides + j] = offset

    faces = []
    for i in range(segments):
        i_next = (i + 1) % segments
        for j in range(sides):
            j_next = (j + 1) % sides
            a = i * sides + j
            b2 = i_next * sides + j
            c2 = i_next * sides + j_next
            d = i * sides + j_next
            faces.append((a, b2, c2))
            faces.append((a, c2, d))

    return Mesh(
        vertices=verts.astype(np.float32),
        normals=norms.astype(np.float32),
        indices=np.array(faces, dtype=np.uint32),
    )


# --- niveles de LOD ------------------------------------------------------

# Parámetros de cada nivel, de más a menos detalle (R23.6).
ICOSPHERE_SUBDIVS = (4, 3, 2, 1, 0)  # 5120, 1280, 320, 80, 20 triángulos
TORUS_KNOT_RES = (
    (256, 32),
    (128, 20),
    (64, 12),
    (32, 8),
    (16, 6),
)


def icosphere_levels() -> list[Mesh]:
    """Mallas de la icosfera de más a menos detalle (triángulos decrecientes)."""
    return [icosphere(s) for s in ICOSPHERE_SUBDIVS]


def torus_knot_levels() -> list[Mesh]:
    """Mallas del nudo toroidal de más a menos detalle (triángulos decrecientes)."""
    return [torus_knot(seg, sides) for seg, sides in TORUS_KNOT_RES]


SHAPES = {
    "icosfera": icosphere_levels,
    "nudo_toroidal": torus_knot_levels,
}


def levels_for(shape: str) -> list[Mesh]:
    """Niveles de LOD de una forma procedural, de más a menos detalle (R23.1)."""
    if shape not in SHAPES:
        raise ValueError(f"forma desconocida: {shape!r}; use una de {sorted(SHAPES)}")
    return SHAPES[shape]()
