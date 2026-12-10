"""Carga y decimación de mallas externas (PLY/OBJ) — tarea 40.

El modo 3D funciona íntegramente con mallas procedurales SIN estas dependencias
(R29.2). `load_mesh` lee OBJ y PLY (ASCII) sin dependencias. `decimate` usa OpenMesh
si está disponible, si no `fast-simplification`; sin ninguna de las dos lanza
`Missing3DDependencyError`, que main.py mapea al código de salida 5 (R29.4, R32.2).

OpenMesh y fast-simplification son opcionales (requirements-3d.txt). La importación es
perezosa: no se importan al iniciar (R29.2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.scene3d.meshes import Mesh

INSTALL_HINT = r".venv\Scripts\python.exe -m pip install -r requirements-3d.txt"


class MeshLoadError(Exception):
    """No se pudo leer o interpretar la malla externa (código 2 vía Scene3DOpenError)."""


class Missing3DDependencyError(Exception):
    """Falta una dependencia opcional 3D (OpenMesh / fast-simplification) (código 5).

    Se lanza cuando se pide decimar una malla externa y no está instalada ninguna
    de las dos librerías. El mensaje indica el paquete que falta y la orden de
    instalación; main.py lo imprime sin traceback y termina con código 5 (R29.4).
    """


# --- normales -----------------------------------------------------------

def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Normales por vértice como media de las normales de las caras adyacentes.

    Necesario tras cargar o decimar una malla (la decimación cambia la geometría).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    normals = np.zeros_like(v)
    tri = v[f]  # (T, 3, 3)
    face_n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # (T, 3)
    for i in range(3):
        np.add.at(normals, f[:, i], face_n)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths[lengths < 1e-12] = 1.0
    return (normals / lengths).astype(np.float32)


def _mesh_from(vertices: np.ndarray, faces: np.ndarray) -> Mesh:
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32)
    return Mesh(vertices=v, normals=compute_vertex_normals(v, f), indices=f)


# --- lectura de OBJ / PLY ASCII (sin dependencias) ----------------------

def _triangulate(face_indices: list[int]) -> list[tuple[int, int, int]]:
    """Abanico de triángulos de un polígono (quads y n-gonos → triángulos)."""
    return [(face_indices[0], face_indices[i], face_indices[i + 1]) for i in range(1, len(face_indices) - 1)]


def _decode_text(data: bytes) -> str:
    """UTF-8 (con o sin BOM) y, si no es UTF-8 válido, Latin-1 (M2.7)."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _logical_lines(text: str):
    """Genera (nº de línea física inicial, línea lógica) uniendo las terminadas en `\\` (M2.6).

    Se parte solo por `\\n` (y se quita `\\r`) para que caracteres como U+0085 de un
    archivo Latin-1 no se interpreten como saltos de línea.
    """
    pending: list[str] = []
    start = 0
    for number, raw in enumerate(text.split("\n"), start=1):
        line = raw.rstrip("\r")
        if not pending:
            start = number
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            pending.append(stripped[:-1])
            continue
        pending.append(line)
        yield start, " ".join(pending)
        pending = []
    if pending:  # continuación en la última línea del archivo
        yield start, " ".join(pending)


_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _obj_error(path: Path, line_no: int, reason: str) -> MeshLoadError:
    return MeshLoadError(f"{path}, línea {line_no}: {reason}")


def load_obj(path: Path) -> Mesh:
    """Lee un OBJ: posiciones `v` y caras `f` (M2.1–M2.9).

    Admite caras `v`, `v/vt`, `v/vt/vn` y `v//vn` (solo se usa el índice de posición),
    índices negativos relativos, `w`/color en `v` (se usan los tres primeros valores),
    comentarios `#`, continuación de línea con `\\` y UTF-8 (con BOM) o Latin-1.
    Ignora `o g s usemtl mtllib vt vn vp l p` y cualquier sentencia desconocida; las
    normales se recalculan. Devuelve las coordenadas del archivo sin normalizar (S3).
    """
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise MeshLoadError(f"no se pudo leer {path}: {exc.strerror or exc}") from None
    text = _decode_text(data)

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for line_no, line in _logical_lines(text):
        hash_pos = line.find("#")
        if hash_pos >= 0:
            line = line[:hash_pos]
        parts = line.split()
        if not parts:
            continue
        keyword = parts[0]
        if keyword == "v":
            values = parts[1:4]
            if len(values) < 3:
                raise _obj_error(
                    path, line_no,
                    f"el vértice tiene {len(values)} valores y necesita al menos 3 (x y z)",
                )
            try:
                xyz = tuple(float(x) for x in values)
            except ValueError:
                raise _obj_error(
                    path, line_no, f"el vértice tiene un valor no numérico: {' '.join(values)}"
                ) from None
            if not all(abs(c) <= _FLOAT32_MAX for c in xyz):  # NaN, inf o desborde de float32
                raise _obj_error(
                    path, line_no,
                    f"el vértice {len(verts) + 1} tiene una coordenada NaN, infinita o fuera del rango de float32: {' '.join(values)}",
                )
            verts.append(xyz)
        elif keyword == "f":
            n = len(verts)
            idx: list[int] = []
            for tok in parts[1:]:
                head = tok.split("/", 1)[0]
                try:
                    k = int(head)
                except ValueError:
                    raise _obj_error(
                        path, line_no, f"índice de cara no válido: '{tok}'"
                    ) from None
                if k == 0:
                    raise _obj_error(
                        path, line_no, "índice de cara 0 no válido (los índices OBJ empiezan en 1)"
                    )
                i = k - 1 if k > 0 else n + k  # OBJ es 1-based; -1 = último vértice definido
                if not (0 <= i < n):
                    raise _obj_error(
                        path, line_no,
                        f"índice de cara {k} fuera de rango (hay {n} vértices definidos hasta esta línea)",
                    )
                idx.append(i)
            if len(idx) >= 3:
                faces.extend(_triangulate(idx))
        # resto de sentencias (o g s usemtl mtllib vt vn vp l p y desconocidas): se ignoran
    if not verts or not faces:
        raise MeshLoadError(f"{path} no contiene vértices y caras válidos")
    return _mesh_from(np.array(verts, dtype=np.float32), np.array(faces, dtype=np.uint32))


def load_ply(path: Path) -> Mesh:
    """Lee un PLY ASCII sencillo (vértices x y z y caras con lista de índices)."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise MeshLoadError(f"no se pudo leer {path}: {exc.strerror or exc}") from None
    if not lines or lines[0].strip() != "ply":
        raise MeshLoadError(f"{path} no es un PLY válido (falta la cabecera 'ply')")
    n_vert = n_face = 0
    fmt = None
    i = 0
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("format"):
            fmt = s.split()[1]
        elif s.startswith("element vertex"):
            n_vert = int(s.split()[2])
        elif s.startswith("element face"):
            n_face = int(s.split()[2])
        elif s == "end_header":
            break
    if fmt != "ascii":
        raise MeshLoadError(f"{path}: solo se admite PLY ASCII (formato declarado: {fmt})")
    body = lines[i + 1:]
    if len(body) < n_vert + n_face:
        raise MeshLoadError(f"{path}: cuerpo incompleto ({len(body)} filas, se esperaban {n_vert + n_face})")
    verts = [tuple(float(x) for x in body[k].split()[:3]) for k in range(n_vert)]
    faces: list[tuple[int, int, int]] = []
    for k in range(n_vert, n_vert + n_face):
        toks = body[k].split()
        count = int(toks[0])
        idx = [int(t) for t in toks[1:1 + count]]
        if len(idx) >= 3:
            faces.extend(_triangulate(idx))
    if not verts or not faces:
        raise MeshLoadError(f"{path} no contiene vértices y caras válidos")
    return _mesh_from(np.array(verts, dtype=np.float32), np.array(faces, dtype=np.uint32))


# --- escritura de OBJ (Escritor_OBJ, M3) --------------------------------

def _comment_text(text: str) -> str:
    """Texto en una sola línea para la cabecera: los saltos de línea pasan a espacios."""
    return " ".join(str(text).splitlines()).strip()


def write_obj_str(mesh: Mesh, name: str, license_line: str) -> str:
    """Serializa una malla a texto OBJ en forma normal (M3.1).

    Cabecera de comentarios con el nombre del modelo y la licencia, una línea
    `v x y z` por vértice y una línea `f a b c` por triángulo (índices 1-based).
    Cada coordenada se escribe con `"%.9g"` sobre el valor `float32`: 9 cifras
    significativas bastan para que `load_obj` recupere el mismo `float32` bit a bit
    (M3.2) y para que escribir lo leído reproduzca el mismo texto (M3.3).
    Saltos de línea `\\n` y salto final, independientes de la plataforma.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
    faces = np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3)
    lines = [f"# {_comment_text(name)}", f"# {_comment_text(license_line)}"]
    for x, y, z in verts.tolist():  # tolist() da el float64 exacto de cada float32
        lines.append("v %.9g %.9g %.9g" % (x, y, z))
    for a, b, c in (faces + 1).tolist():  # OBJ es 1-based
        lines.append(f"f {a} {b} {c}")
    return "\n".join(lines) + "\n"


def write_obj(mesh: Mesh, path, name: str, license_line: str) -> None:
    """Escribe la malla en `path` con `write_obj_str` (M3.1).

    Se escribe en modo binario (UTF-8) para que el archivo sea idéntico byte a byte
    en todas las plataformas: en Windows el modo texto convertiría `\\n` en `\\r\\n`.
    """
    Path(path).write_bytes(write_obj_str(mesh, name, license_line).encode("utf-8"))


def load_mesh(path) -> Mesh:
    """Carga una malla externa OBJ o PLY (R29). Lanza MeshLoadError si no es válida."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".obj":
        return load_obj(path)
    if suffix == ".ply":
        return load_ply(path)
    raise MeshLoadError(f"extensión no admitida para malla: {path.suffix} (usa .obj o .ply)")


# --- decimación (OpenMesh o fast-simplification) ------------------------

def _decimate_openmesh(mesh: Mesh, target_ratio: float):
    """Decima con OpenMesh si el binding expone el framework de decimación (R29.3)."""
    import openmesh  # import perezoso (R29.2)

    om = openmesh.TriMesh()
    handles = [om.add_vertex(v.astype(np.float64)) for v in mesh.vertices]
    for tri in mesh.indices:
        om.add_face(handles[int(tri[0])], handles[int(tri[1])], handles[int(tri[2])])
    dec = openmesh.TriMeshDecimater(om)
    mod = openmesh.TriMeshModQuadricHandle()
    dec.add(mod)
    dec.initialize()
    target_faces = max(4, int(mesh.triangle_count * target_ratio))
    dec.decimate_to_faces(n_faces=target_faces)
    om.garbage_collection()
    verts = om.points().astype(np.float32)
    faces = om.face_vertex_indices().astype(np.uint32)
    return _mesh_from(verts, faces)


def _decimate_fast_simplification(mesh: Mesh, target_ratio: float):
    """Decima con fast-simplification (métrica cuádrica) como respaldo (R29.3)."""
    import fast_simplification  # import perezoso (R29.2)

    v, f = fast_simplification.simplify(
        mesh.vertices.astype(np.float32),
        mesh.indices.astype(np.int32),
        target_reduction=max(0.0, min(0.99, 1.0 - target_ratio)),
    )
    return _mesh_from(np.asarray(v, dtype=np.float32), np.asarray(f, dtype=np.uint32))


def _has_module(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def decimate(mesh: Mesh, target_ratio: float = 0.5) -> Mesh:
    """Reduce el nº de triángulos de la malla a ~target_ratio (R29.3).

    Usa OpenMesh si está instalado, si no fast-simplification. Si no hay ninguno,
    lanza Missing3DDependencyError (código 5, R29.4). El modo 3D procedural no
    depende de esto (R29.2).
    """
    if not (0.0 < target_ratio < 1.0):
        raise ValueError("target_ratio debe estar en (0, 1)")
    if _has_module("openmesh"):
        return _decimate_openmesh(mesh, target_ratio)
    if _has_module("fast_simplification"):
        return _decimate_fast_simplification(mesh, target_ratio)
    raise Missing3DDependencyError(
        "la decimación de mallas externas necesita OpenMesh o fast-simplification; "
        f"instala con: {INSTALL_HINT}"
    )


def decimation_levels(mesh: Mesh, n_levels: int = 5) -> list[Mesh]:
    """Niveles de LOD de una malla externa por decimación progresiva (R29.3).

    Nivel 0 = malla completa; cada nivel siguiente decima a la mitad de triángulos.
    Se generan como máximo `n_levels` niveles (M10.1). Un nivel solo se conserva si
    no está vacío y tiene estrictamente menos triángulos que el anterior; en cuanto la decimación
    deja de reducir se detiene (M10.2). Así una malla muy pequeña (tetraedro, cubo)
    puede quedarse con 1 a 5 niveles y el nº de triángulos es estrictamente
    decreciente. Lanza Missing3DDependencyError (código 5) si no hay backend de
    decimación (R29.4, M10.4): la primera decimación se intenta siempre que
    `n_levels > 1`, aunque la malla sea diminuta.
    """
    if n_levels < 1:
        raise ValueError("n_levels debe ser >= 1")
    levels = [mesh]
    current = mesh
    for _ in range(1, n_levels):
        nxt = decimate(current, target_ratio=0.5)  # lanza código 5 si falta backend
        if nxt.triangle_count == 0 or nxt.triangle_count >= current.triangle_count:
            # La decimación ya no reduce, o ha vaciado la malla (p. ej. un cubo de 12
            # triángulos): un nivel sin triángulos no es un nivel de LOD válido.
            break
        levels.append(nxt)
        current = nxt
    return levels


def decimation_backend() -> str | None:
    """Nombre del backend de decimación disponible, o None si no hay ninguno."""
    if _has_module("openmesh"):
        return "openmesh"
    if _has_module("fast_simplification"):
        return "fast-simplification"
    return None
