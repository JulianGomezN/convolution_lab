"""Normalizador de mallas cargadas (M6).

Paso separado de la lectura (S3): `meshio.load_mesh` devuelve las coordenadas del
archivo y este módulo las centra y escala solo en memoria (M6.2). Así la colocación
de instancias usa el mismo radio base para cualquier modelo.

Módulo puro: solo numpy y `src`. No modifica la malla de entrada ni el disco.
"""

from __future__ import annotations

import numpy as np

from src.scene3d.meshes import Mesh
from src.scene3d.meshio import compute_vertex_normals
from src.scene3d.volumes import aabb, bounding_sphere


def normalize_mesh(mesh: Mesh) -> Mesh:
    """Centra el AABB en el origen y escala uniforme para radio de esfera = 1.

    - Traslada los vértices para que el centro del AABB, `(min + max) / 2`, quede
      en el origen (M6.1).
    - Calcula el radio de `volumes.bounding_sphere` tras centrar y divide todos los
      vértices por él (escala uniforme), de modo que el radio pase a ser 1. La
      escala uniforme conserva la razón entre los volúmenes de esfera, AABB y OBB
      (M6.6).
    - Recalcula las normales con `compute_vertex_normals` y conserva los índices
      de los triángulos tal cual (M6.6).
    - Devuelve una `Mesh` nueva; la de entrada y el archivo en disco no cambian
      (M6.2). Es idempotente: normalizar una malla ya normalizada la deja igual
      dentro de la precisión de float32 (M6.5).

    Lanza `ValueError` si la malla no tiene vértices o si todos coinciden (radio 0);
    el Validador_de_Modelos ya rechaza esas mallas antes de llegar aquí.
    """
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise ValueError("la malla debe tener al menos un vértice de forma (N, 3)")
    box = aabb(v)
    centered = v - (box.min + box.max) / 2.0
    radius = bounding_sphere(centered).radius
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("no se puede normalizar una malla de radio 0 o no finito")
    vertices = (centered / radius).astype(np.float32)
    indices = np.array(mesh.indices, dtype=np.uint32, copy=True)
    normals = compute_vertex_normals(vertices, indices)
    return Mesh(vertices=vertices, normals=normals, indices=indices)
