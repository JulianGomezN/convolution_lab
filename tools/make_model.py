"""Genera los OBJ CC0 propios de assets/models/ para la ruta de malla externa (R29.7).

Todas las mallas se generan proceduralmente y de forma determinista (los mismos
números de vértices y caras en cada ejecución), así que son claramente nuestras y de
dominio público (CC0): no usan datos de terceros ni del proyecto Digital Michelangelo.
Sirven para demostrar la carga y la decimación (tarea 40) sin que el usuario tenga que
aportar un archivo.

Los ejemplos se eligen para que la jerarquía de volúmenes envolventes (esfera / AABB /
OBB) se note al pulsar **T** en la escena 3D:

- ``icosfera_cc0``       icosfera (subdiv 2): forma esférica, los tres volúmenes casi coinciden.
- ``prisma_alargado_cc0`` caja alargada 3:1:1 alineada a los ejes: la esfera envolvente es
                          mucho mayor que la AABB/OBB; AABB y OBB coinciden.
- ``prisma_oblicuo_cc0``  la misma caja alargada pero rotada 45° en los ejes X e Y *dentro de
                          la malla* (no por instancia): ahora la AABB crece y se separa de la
                          OBB, que sigue ajustada a la caja. Los tres volúmenes difieren.
- ``cruz_cc0``            cruz 3D (tres cajas ortogonales): forma hueca y no convexa donde la
                          esfera envolvente desperdicia mucho espacio frente a la AABB/OBB.

Nota: la rotación de ``prisma_oblicuo_cc0`` va horneada en las posiciones de los vértices,
no es una rotación por instancia, de modo que el alambre de volúmenes (que asume que no hay
rotación por instancia) sigue alineado.

Uso: .venv\\Scripts\\python.exe tools\\make_model.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scene3d import meshes

MODELS_DIR = PROJECT_ROOT / "assets" / "models"


# --- mallas de cajas (deterministas, sin dependencias) ------------------

# Las seis caras del cubo unidad como (origen, eje u, eje v): cada cara va de -1 a 1
# en sus dos ejes, con la normal saliente. Teselarlas en una rejilla da suficientes
# triángulos para que la decimación produzca 5 niveles de LOD sin llegar a 0.
_CUBE_FACES_UV = [
    ((-1, -1, -1), (2, 0, 0), (0, 2, 0)),   # z-
    ((-1, -1, 1), (0, 2, 0), (2, 0, 0)),    # z+
    ((-1, -1, -1), (0, 0, 2), (2, 0, 0)),   # y-
    ((-1, 1, -1), (2, 0, 0), (0, 0, 2)),    # y+
    ((-1, -1, -1), (0, 2, 0), (0, 0, 2)),   # x-
    ((1, -1, -1), (0, 0, 2), (0, 2, 0)),    # x+
]


def _box_grid(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    """Cubo unidad [-1,1]³ teselado: cada cara en una rejilla n×n (determinista)."""
    n = max(1, subdivisions)
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    ts = np.linspace(0.0, 1.0, n + 1)
    for origin, du, dv in _CUBE_FACES_UV:
        o = np.array(origin, dtype=np.float64)
        u = np.array(du, dtype=np.float64)
        v = np.array(dv, dtype=np.float64)
        base = len(verts)
        for iv in range(n + 1):
            for iu in range(n + 1):
                p = o + ts[iu] * u + ts[iv] * v
                verts.append((p[0], p[1], p[2]))
        row = n + 1
        for iv in range(n):
            for iu in range(n):
                a = base + iv * row + iu
                b = a + 1
                c = a + row
                d = c + 1
                faces.append((a, c, b))
                faces.append((b, c, d))
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.uint32)


def box(half_extents: tuple[float, float, float], subdivisions: int = 6) -> meshes.Mesh:
    """Caja centrada en el origen con semiejes dados, teselada (determinista)."""
    unit, faces = _box_grid(subdivisions)
    verts = unit * np.asarray(half_extents, dtype=np.float64)
    return _mesh_from_box(verts, faces)


def _mesh_from_box(verts: np.ndarray, faces: np.ndarray) -> meshes.Mesh:
    # Normales: media de las caras adyacentes (write_obj solo usa posiciones y caras,
    # pero Mesh exige el campo normals).
    v = verts.astype(np.float64)
    f = faces.astype(np.int64)
    normals = np.zeros_like(v)
    tri = v[f]
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for i in range(3):
        np.add.at(normals, f[:, i], face_n)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths < 1e-12] = 1.0
    normals = normals / lengths
    return meshes.Mesh(
        vertices=v.astype(np.float32),
        normals=normals.astype(np.float32),
        indices=faces.astype(np.uint32),
    )


def _rotation_xy(deg_x: float, deg_y: float) -> np.ndarray:
    """Matriz de rotación determinista: primero X, luego Y (en radianes de deg)."""
    ax, ay = math.radians(deg_x), math.radians(deg_y)
    rx = np.array(
        [[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]],
        dtype=np.float64,
    )
    ry = np.array(
        [[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]],
        dtype=np.float64,
    )
    return ry @ rx


def rotated_box(half_extents: tuple[float, float, float], deg_x: float, deg_y: float,
                subdivisions: int = 6) -> meshes.Mesh:
    """Caja alargada con la rotación horneada en los vértices (no por instancia)."""
    rot = _rotation_xy(deg_x, deg_y)
    unit, faces = _box_grid(subdivisions)
    verts = (unit * np.asarray(half_extents, dtype=np.float64)) @ rot.T
    return _mesh_from_box(verts, faces)


def cross3d(arm: float, thickness: float, subdivisions: int = 4) -> meshes.Mesh:
    """Cruz 3D: unión de tres cajas ortogonales (determinista, no convexa)."""
    bars = [
        box((arm, thickness, thickness), subdivisions),
        box((thickness, arm, thickness), subdivisions),
        box((thickness, thickness, arm), subdivisions),
    ]
    verts = np.concatenate([b.vertices.astype(np.float64) for b in bars], axis=0)
    faces = []
    offset = 0
    for b in bars:
        faces.append(b.indices.astype(np.int64) + offset)
        offset += b.vertex_count
    faces = np.concatenate(faces, axis=0)
    return _mesh_from_box(verts, faces.astype(np.uint32))


# --- escritura de OBJ ---------------------------------------------------

def write_obj(mesh: meshes.Mesh, path: Path, name: str, descripcion: str) -> None:
    lines = [
        f"# {name} - {descripcion} (CC0, generada por tools/make_model.py)",
        "# Malla propia de dominio publico; no usa datos de terceros.",
    ]
    for v in mesh.vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for tri in mesh.indices:  # OBJ es 1-based
        lines.append(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Cada ejemplo: (nombre de archivo, descripción del comentario, malla).
def build_models() -> list[tuple[str, str, meshes.Mesh]]:
    return [
        (
            "icosfera_cc0",
            "icosfera procedural subdiv 2",
            meshes.icosphere(2),  # 320 triángulos: suficiente para decimar de forma visible
        ),
        (
            "prisma_alargado_cc0",
            "prisma alargado 3:1:1 alineado a los ejes",
            box((1.5, 0.5, 0.5)),
        ),
        (
            "prisma_oblicuo_cc0",
            "prisma alargado 3:1:1 rotado 45 en X e Y (rotacion horneada)",
            rotated_box((1.5, 0.5, 0.5), 45.0, 45.0),
        ),
        (
            "cruz_cc0",
            "cruz 3D de tres cajas ortogonales (forma no convexa)",
            cross3d(1.5, 0.35),
        ),
    ]


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, descripcion, mesh in build_models():
        out = MODELS_DIR / f"{name}.obj"
        write_obj(mesh, out, name, descripcion)
        print(f"Generado {out} ({mesh.vertex_count} vertices, {mesh.triangle_count} triangulos)")


if __name__ == "__main__":
    main()
