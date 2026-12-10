"""Validador_de_Modelos y Límites_de_Modelo (spec carga-modelos-obj, M2.10–M2.13, M4).

Módulo puro (numpy). Comprueba una malla ya leída por el Lector_OBJ/PLY:

- `check_file_size`: rechaza el archivo por tamaño **antes** de leer su contenido (M4.1).
- `validate_mesh`: rechaza coordenadas NaN/inf (M2.10), limpia la malla con
  `clean_mesh` (M2.11), rechaza la malla degenerada (M2.12) y aplica los límites de
  vértices y triángulos (M4.2, M4.3).
- `load_and_validate`: punto de entrada común para OBJ y PLY (M2.13).

Los rechazos son `ModelValidationError`, subclase de `ImageLoadError`, así main.py
los mapea al código de salida 2 y los muestra sin traceback (M4.6, R32).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import SCENE3D_DEFAULTS, Scene3DSettings
from src.scene3d.meshes import Mesh
from src.scene3d.volumes import bounding_sphere
from src.texture_loader import ImageLoadError


class ModelValidationError(ImageLoadError):
    """El modelo no supera la validación de geometría o de límites (código 2).

    Como Scene3DOpenError, no llama a ImageLoadError.__init__ (listaría imágenes).
    `path` es opcional: `validate_mesh` trabaja sobre la malla en memoria y
    `load_and_validate` añade la ruta al relanzar.
    """

    def __init__(self, reason: str, path=None):
        self.path = None if path is None else Path(path)
        self.reason = reason
        self.available = []
        ruta = f"Ruta: {self.path}\n" if self.path is not None else ""
        Exception.__init__(self, f"Modelo rechazado.\n{ruta}Motivo: {reason}")


@dataclass(frozen=True)
class ModelLimits:
    """Límites_de_Modelo (S9, M4.4)."""

    max_bytes: int = SCENE3D_DEFAULTS["model_max_bytes"]
    max_vertices: int = SCENE3D_DEFAULTS["model_max_vertices"]
    max_triangles: int = SCENE3D_DEFAULTS["model_max_triangles"]


def model_limits_from_settings(s: Scene3DSettings) -> ModelLimits:
    """Toma los límites del bloque `scene3d` de settings (M4.4)."""
    return ModelLimits(
        max_bytes=int(s.model_max_bytes),
        max_vertices=int(s.model_max_vertices),
        max_triangles=int(s.model_max_triangles),
    )


def check_file_size(path, limits: ModelLimits) -> None:
    """Rechaza el archivo si su tamaño supera `max_bytes`, sin leerlo (M4.1)."""
    size = os.path.getsize(path)
    if size > limits.max_bytes:
        raise ModelValidationError(
            f"el archivo ocupa {size} bytes y el límite es {limits.max_bytes} bytes "
            f"(model_max_bytes)",
            path,
        )


def clean_mesh(mesh: Mesh) -> Mesh:
    """Quita triángulos con índices repetidos o de área exactamente 0 y vértices sueltos (M2.11).

    Conserva el orden relativo de los vértices y triángulos restantes: máscara sobre
    los triángulos y remapeo estable de índices (cumsum sobre los vértices usados).
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(mesh.normals, dtype=np.float32).reshape(-1, 3)
    indices = np.asarray(mesh.indices).reshape(-1, 3).astype(np.int64)
    n_vertices = len(vertices)

    if indices.size and (indices.min() < 0 or indices.max() >= n_vertices):
        raise ModelValidationError(
            f"hay índices de triángulo fuera de rango (la malla tiene {n_vertices} vértices)"
        )

    a, b, c = indices[:, 0], indices[:, 1], indices[:, 2]
    distinct = (a != b) & (b != c) & (a != c)
    v64 = vertices.astype(np.float64)
    cross = np.cross(v64[b] - v64[a], v64[c] - v64[a])
    nonzero_area = np.any(cross != 0.0, axis=1)
    kept = indices[distinct & nonzero_area]

    used = np.zeros(n_vertices, dtype=bool)
    used[kept.ravel()] = True
    remap = np.cumsum(used, dtype=np.int64) - 1
    new_indices = remap[kept].astype(np.uint32).reshape(-1, 3)
    new_normals = normals[used] if len(normals) == n_vertices else normals
    return Mesh(
        vertices=np.ascontiguousarray(vertices[used]),
        normals=np.ascontiguousarray(new_normals),
        indices=np.ascontiguousarray(new_indices),
    )


def validate_mesh(mesh: Mesh, limits: ModelLimits) -> Mesh:
    """Valida y limpia la malla; devuelve la malla limpia o lanza ModelValidationError."""
    vertices = np.asarray(mesh.vertices).reshape(-1, 3)
    bad = ~np.isfinite(vertices).all(axis=1)
    if bad.any():
        i = int(np.argmax(bad))
        raise ModelValidationError(
            f"el vértice {i + 1} tiene una coordenada NaN o infinita "
            f"({', '.join(repr(float(x)) for x in vertices[i])})"
        )

    cleaned = clean_mesh(mesh)
    if cleaned.triangle_count == 0 or bounding_sphere(cleaned.vertices).radius == 0.0:
        raise ModelValidationError(
            "malla degenerada: no quedan triángulos con área distinta de cero"
        )

    n_vertices = len(cleaned.vertices)
    if n_vertices > limits.max_vertices:
        raise ModelValidationError(
            f"el modelo tiene {n_vertices} vértices y el límite es "
            f"{limits.max_vertices} (model_max_vertices)"
        )
    n_triangles = cleaned.triangle_count
    if n_triangles > limits.max_triangles:
        raise ModelValidationError(
            f"el modelo tiene {n_triangles} triángulos y el límite es "
            f"{limits.max_triangles} (model_max_triangles)"
        )
    return cleaned


def load_and_validate(path, limits: ModelLimits) -> Mesh:
    """Tamaño → `load_mesh` → `validate_mesh`; punto de entrada común para OBJ y PLY (M2.13)."""
    from src.scene3d.meshio import load_mesh

    check_file_size(path, limits)
    mesh = load_mesh(path)
    try:
        return validate_mesh(mesh, limits)
    except ModelValidationError as exc:
        if exc.path is not None:
            raise
        raise ModelValidationError(exc.reason, path) from None
