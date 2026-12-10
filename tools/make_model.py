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

Modelos añadidos por la spec carga-modelos-obj (M9):

- ``toro_cc0``            toro con agujero central: la esfera y la AABB cubren el hueco.
- ``capsula_oblicua_cc0`` cápsula alargada rotada (rotación horneada): OBB < AABB < esfera.
- ``helice_cc0``          tubo helicoidal con tapas, alargado y no convexo.
- ``terreno_cc0``         campo de alturas ancho y bajo con ruido de semilla fija.
- ``cubo_formatos_cc0``   cubo escrito a mano (sin el Escritor_OBJ) que ejercita quads,
                          ``v/vt/vn``, ``v//vn``, índices negativos, ``o``/``g``/``usemtl``
                          y comentarios en el Lector_OBJ (M9.2).

Todos los demás se escriben con ``meshio.write_obj`` (9 cifras significativas, M3.4).

Nota: la rotación de ``prisma_oblicuo_cc0`` y ``capsula_oblicua_cc0`` va horneada en las posiciones de los vértices,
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

from src.scene3d import meshes, meshio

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


# --- mallas paramétricas nuevas (spec carga-modelos-obj, M9) ------------

def _concat(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Une varias (vértices, caras) desplazando los índices."""
    verts, faces, offset = [], [], 0
    for v, f in parts:
        verts.append(np.asarray(v, dtype=np.float64))
        faces.append(np.asarray(f, dtype=np.int64) + offset)
        offset += len(v)
    return np.concatenate(verts, axis=0), np.concatenate(faces, axis=0)


def _wrapped_grid_faces(n_u: int, n_v: int, base: int = 0) -> np.ndarray:
    """Caras de una rejilla n_u×n_v cerrada en u y en v (toro): índice = base + i·n_v + j."""
    faces = []
    for i in range(n_u):
        i2 = (i + 1) % n_u
        for j in range(n_v):
            j2 = (j + 1) % n_v
            a, b = base + i * n_v + j, base + i2 * n_v + j
            c, d = base + i2 * n_v + j2, base + i * n_v + j2
            faces.append((a, b, c))
            faces.append((a, c, d))
    return np.array(faces, dtype=np.int64)


def torus(major: float = 1.0, minor: float = 0.35, n_major: int = 48,
          n_minor: int = 24) -> meshes.Mesh:
    """Toro cerrado (agujero central) en el plano XZ; n_major·n_minor·2 triángulos."""
    verts = []
    for i in range(n_major):
        u = 2.0 * math.pi * i / n_major
        for j in range(n_minor):
            v = 2.0 * math.pi * j / n_minor
            r = major + minor * math.cos(v)
            verts.append((r * math.cos(u), minor * math.sin(v), r * math.sin(u)))
    faces = _wrapped_grid_faces(n_major, n_minor)
    return _mesh_from_box(np.array(verts, dtype=np.float64), faces.astype(np.uint32))


def _capsule_arrays(radius: float, half_length: float, n_around: int,
                    n_cap_rings: int, n_body_rings: int) -> tuple[np.ndarray, np.ndarray]:
    """Cápsula cerrada a lo largo del eje X: un polo por extremo (sin triángulos degenerados)."""
    # Anillos de x negativo a positivo: casquete -X, cuerpo, casquete +X.
    rings: list[tuple[float, float]] = []  # (x, radio del anillo)
    for k in range(1, n_cap_rings + 1):  # casquete -X (sin el polo)
        phi = math.pi / 2 * (1 - k / n_cap_rings)  # de casi el polo al ecuador
        rings.append((-half_length - radius * math.sin(phi), radius * math.cos(phi)))
    for k in range(1, n_body_rings):  # anillos interiores del cilindro
        rings.append((-half_length + 2 * half_length * k / n_body_rings, radius))
    for k in range(0, n_cap_rings):  # casquete +X (sin el polo)
        phi = math.pi / 2 * k / n_cap_rings
        rings.append((half_length + radius * math.sin(phi), radius * math.cos(phi)))
    verts = [(-half_length - radius, 0.0, 0.0)]  # polo -X
    for x, r in rings:
        for j in range(n_around):
            a = 2.0 * math.pi * j / n_around
            verts.append((x, r * math.cos(a), r * math.sin(a)))
    verts.append((half_length + radius, 0.0, 0.0))  # polo +X
    n_rings = len(rings)
    last = len(verts) - 1
    faces = []
    for j in range(n_around):  # abanico del polo -X
        j2 = (j + 1) % n_around
        faces.append((0, 1 + j2, 1 + j))
    for k in range(n_rings - 1):
        r0, r1 = 1 + k * n_around, 1 + (k + 1) * n_around
        for j in range(n_around):
            j2 = (j + 1) % n_around
            faces.append((r0 + j, r0 + j2, r1 + j2))
            faces.append((r0 + j, r1 + j2, r1 + j))
    r0 = 1 + (n_rings - 1) * n_around
    for j in range(n_around):  # abanico del polo +X
        j2 = (j + 1) % n_around
        faces.append((r0 + j, r0 + j2, last))
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int64)


def oblique_capsule(radius: float = 0.4, half_length: float = 1.2, deg_x: float = 35.0,
                    deg_y: float = 40.0, deg_z: float = 30.0) -> meshes.Mesh:
    """Cápsula alargada con la rotación horneada en los vértices (M9.9, S10).

    La rotación en Z inclina el eje de la cápsula fuera del plano XZ para que la AABB
    crezca en los tres ejes: OBB < AABB < esfera (M9.8).
    """
    verts, faces = _capsule_arrays(radius, half_length, n_around=24, n_cap_rings=8,
                                   n_body_rings=12)
    az = math.radians(deg_z)
    rz = np.array(
        [[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]],
        dtype=np.float64,
    )
    rot = _rotation_xy(deg_x, deg_y) @ rz
    return _mesh_from_box(verts @ rot.T, faces.astype(np.uint32))


def helix_tube(coil_radius: float = 0.8, tube_radius: float = 0.12, turns: float = 3.0,
               height: float = 2.4, n_along: int = 180, n_around: int = 12) -> meshes.Mesh:
    """Tubo helicoidal cerrado con tapas (no convexo y alargado en Y)."""
    def center(t: float) -> np.ndarray:
        a = 2.0 * math.pi * turns * t
        return np.array([coil_radius * math.cos(a), height * (t - 0.5),
                         coil_radius * math.sin(a)])

    def tangent(t: float) -> np.ndarray:
        a = 2.0 * math.pi * turns * t
        w = 2.0 * math.pi * turns
        d = np.array([-coil_radius * w * math.sin(a), height, coil_radius * w * math.cos(a)])
        return d / np.linalg.norm(d)

    verts = []
    for i in range(n_along + 1):
        t = i / n_along
        c, tg = center(t), tangent(t)
        a = 2.0 * math.pi * turns * t
        radial = np.array([math.cos(a), 0.0, math.sin(a)])  # hacia fuera del eje Y
        nrm = radial - np.dot(radial, tg) * tg
        nrm /= np.linalg.norm(nrm)
        bin_ = np.cross(tg, nrm)
        for j in range(n_around):
            b = 2.0 * math.pi * j / n_around
            p = c + tube_radius * (math.cos(b) * nrm + math.sin(b) * bin_)
            verts.append(tuple(p))
    faces = []
    for i in range(n_along):
        r0, r1 = i * n_around, (i + 1) * n_around
        for j in range(n_around):
            j2 = (j + 1) % n_around
            faces.append((r0 + j, r1 + j, r1 + j2))
            faces.append((r0 + j, r1 + j2, r0 + j2))
    # Tapas: un vértice central por extremo y un abanico.
    start = len(verts)
    verts.append(tuple(center(0.0)))
    end = len(verts)
    verts.append(tuple(center(1.0)))
    last_ring = n_along * n_around
    for j in range(n_around):
        j2 = (j + 1) % n_around
        faces.append((start, j2, j))
        faces.append((end, last_ring + j, last_ring + j2))
    return _mesh_from_box(np.array(verts, dtype=np.float64),
                          np.array(faces, dtype=np.uint32))


TERRAIN_SEED = 20240531


def terrain(size: float = 4.0, n: int = 40, amplitude: float = 0.35,
            seed: int = TERRAIN_SEED) -> meshes.Mesh:
    """Campo de alturas ancho y bajo en XZ con ruido de semilla fija (n·n·2 triángulos)."""
    rng = np.random.default_rng(seed)
    noise = rng.random((n + 1, n + 1)) - 0.5
    xs = np.linspace(-size / 2, size / 2, n + 1)
    verts = []
    for iz in range(n + 1):
        for ix in range(n + 1):
            x, z = xs[ix], xs[iz]
            h = amplitude * (0.6 * math.sin(1.3 * x) * math.cos(1.1 * z)
                             + 0.25 * math.sin(2.7 * x + 0.5 * z)
                             + 0.3 * noise[iz, ix])
            verts.append((x, h, z))
    row = n + 1
    faces = []
    for iz in range(n):
        for ix in range(n):
            a = iz * row + ix
            b, c, d = a + 1, a + row, a + row + 1
            faces.append((a, c, b))  # normal hacia +Y
            faces.append((b, c, d))
    return _mesh_from_box(np.array(verts, dtype=np.float64),
                          np.array(faces, dtype=np.uint32))


# --- escritura de OBJ ---------------------------------------------------

LICENSE_LINE = (
    "CC0 (dominio publico), generada por tools/make_model.py; "
    "malla propia, no usa datos de terceros."
)


def write_obj(mesh: meshes.Mesh, path: Path, name: str, descripcion: str) -> None:
    """Envoltura de `meshio.write_obj` (Escritor_OBJ de 9 cifras, M3.4) con la cabecera CC0."""
    meshio.write_obj(mesh, path, f"{name} - {descripcion}", LICENSE_LINE)


# `cubo_formatos_cc0.obj` se escribe a mano, sin el Escritor_OBJ (M9.2): ejercita
# quads, `v/vt/vn`, `v//vn`, `v/vt`, índices negativos, `o`, `g`, `s`, `usemtl` y
# comentarios (al inicio y al final de línea). Se lee como un cubo de 8 vértices y
# 12 triángulos. Con 8 vértices, el índice negativo -k equivale a 9 - k.
CUBO_FORMATOS_NAME = "cubo_formatos_cc0"
CUBO_FORMATOS_OBJ = """\
# cubo_formatos_cc0 - cubo de prueba de formatos OBJ escrito a mano
# CC0 (dominio publico), generada por tools/make_model.py; no usa datos de terceros.
# Ejercita caras quad, v/vt/vn, v//vn, v/vt, indices negativos, o, g, s, usemtl y comentarios.
o cubo_formatos
v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1   # comentario al final de una linea v
v 1 -1 1
v 1 1 1
v -1 1 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 -1
vn 0 0 1
vn 0 -1 0
vn 0 1 0
vn -1 0 0
vn 1 0 0
g caras_z
usemtl gris
s off
# z-: forma v/vt/vn
f 1/1/1 4/4/1 3/3/1 2/2/1
# z+: forma v//vn
f 5//2 6//2 7//2 8//2
g caras_y
usemtl blanco
# y-: forma v con indices negativos (-8 = 1, -7 = 2, -3 = 6, -4 = 5)
f -8 -7 -3 -4
# y+: forma v/vt con indices negativos en v y vt
f -5/-4 -1/-1 -2/-2 -6/-3
g caras_x
usemtl negro
# x-: forma v/vt/vn con indices negativos
f -8/-4/-2 -4/-3/-2 -1/-2/-2 -5/-1/-2
# x+: forma v simple
f 2 3 7 6 # comentario al final de una linea f
"""


def write_cubo_formatos(path: Path) -> None:
    """Escribe `cubo_formatos_cc0.obj` en binario (saltos `\\n` en todas las plataformas)."""
    Path(path).write_bytes(CUBO_FORMATOS_OBJ.encode("utf-8"))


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
        (
            "toro_cc0",
            "toro con agujero central (R=1, r=0.35)",
            torus(),
        ),
        (
            "capsula_oblicua_cc0",
            "capsula alargada rotada 35 en X, 40 en Y y 30 en Z (rotacion horneada)",
            oblique_capsule(),
        ),
        (
            "helice_cc0",
            "tubo helicoidal de 3 vueltas con tapas (forma no convexa)",
            helix_tube(),
        ),
        (
            "terreno_cc0",
            f"campo de alturas 40x40 con ruido de semilla fija {TERRAIN_SEED}",
            terrain(),
        ),
    ]


def generate(out_dir: Path) -> list[Path]:
    """Escribe todos los Modelos_Incluidos en `out_dir` y devuelve las rutas (determinista)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, descripcion, mesh in build_models():
        out = out_dir / f"{name}.obj"
        write_obj(mesh, out, name, descripcion)
        paths.append(out)
    cubo = out_dir / f"{CUBO_FORMATOS_NAME}.obj"
    write_cubo_formatos(cubo)
    paths.append(cubo)
    return paths


def main() -> None:
    for out in generate(MODELS_DIR):
        mesh = meshio.load_mesh(out)
        print(f"Generado {out} ({mesh.vertex_count} vertices, {mesh.triangle_count} triangulos)")


if __name__ == "__main__":
    main()
