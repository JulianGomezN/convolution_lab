"""Importador y Nombre_de_Catálogo de la escena 3D (spec carga-modelos-obj, M5).

- `sanitize_catalog_name`: función pura que forma el Nombre_de_Catálogo (M5.3).
- `resolve_target`: elige el destino dentro de `importados/` (M5.4–M5.6).
- `import_model`: valida el Modelo con el Validador_de_Modelos y copia sus **bytes
  originales** (S2) a `importados/` con escritura atómica (temporal + `os.replace`).

Ningún fallo deja cambios en `importados/` (M5.7, M5.8). Los rechazos se describen con
`ModelValidationError` (subclase de `ImageLoadError`, código de salida 2); `import_model`
los devuelve en un `ImportResult` con `status == "rechazado"` y el error en `error`, de
modo que la CLI puede relanzarlo (`result.raise_if_rejected()`) y el Receptor_de_Arrastre
puede mostrar el mensaje sin terminar la app.
"""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from src.scene3d.catalog import IMPORTED_DIR
from src.scene3d.meshio import INSTALL_HINT, MeshLoadError, decimation_backend
from src.scene3d.source import MESH_SUFFIXES
from src.scene3d.validator import ModelLimits, ModelValidationError, load_and_validate

MAX_NAME_LEN = 64
DEFAULT_NAME = "modelo"
RESERVED_SUFFIX = "_obj"
WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)

STATUS_IMPORTED = "importado"
STATUS_EXISTING = "ya_existía"
STATUS_REJECTED = "rechazado"

_FORBIDDEN = re.compile(r"[^a-z0-9_-]")
_UNDERSCORES = re.compile(r"_+")
_MATERIAL_LINE = re.compile(rb"^[ \t]*(mtllib|usemtl)\b", re.MULTILINE)


@dataclass(frozen=True)
class ImportResult:
    """Resultado de una importación; la CLI lo traduce a código 0 (importado/ya_existía) o 2."""

    status: str
    catalog_name: str | None
    path: Path | None
    vertices: int | None
    triangles: int | None
    message: str
    warnings: tuple[str, ...] = ()
    error: ModelValidationError | None = None

    @property
    def ok(self) -> bool:
        return self.status != STATUS_REJECTED

    def raise_if_rejected(self) -> None:
        """Relanza el `ModelValidationError` del rechazo (código 2)."""
        if self.error is not None:
            raise self.error


def sanitize_catalog_name(stem: str) -> str:
    """Forma el Nombre_de_Catálogo a partir del nombre sin extensión (M5.3)."""
    text = unicodedata.normalize("NFKD", str(stem).lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()  # NFKD puede producir mayúsculas (p. ej. "Ⅷ" → "VIII")
    text = _FORBIDDEN.sub("_", text)
    text = _UNDERSCORES.sub("_", text)
    text = text[:MAX_NAME_LEN]
    if not text:
        text = DEFAULT_NAME
    if text in WINDOWS_RESERVED:
        text += RESERVED_SUFFIX
    return text


def _same_bytes(path: Path, data: bytes) -> bool:
    try:
        return path.stat().st_size == len(data) and path.read_bytes() == data
    except OSError:
        return False


def resolve_target(name: str, ext: str, imported_dir, src_bytes: bytes) -> tuple[Path, str]:
    """Devuelve `(ruta destino, status)` para un Nombre_de_Catálogo (M5.4–M5.6).

    Recorre `name`, `name_2`, `name_3`, …: si un candidato ya contiene exactamente
    `src_bytes` → `ya_existía` (no se copia); el primer candidato libre → `importado`.
    Un candidato ocupado con contenido distinto se salta (M5.5).
    """
    folder = Path(imported_dir)
    ext = ext.lower()
    k = 1
    while True:
        stem = name if k == 1 else f"{name}_{k}"
        candidate = folder / f"{stem}{ext}"
        if not candidate.exists():
            return candidate, STATUS_IMPORTED
        if candidate.is_file() and _same_bytes(candidate, src_bytes):
            return candidate, STATUS_EXISTING
        k += 1


def _check_source(path: Path) -> None:
    """Existencia, archivo regular y extensión admitida (M5.7)."""
    if not path.exists():
        raise ModelValidationError("la ruta no existe", path)
    if not path.is_file():
        raise ModelValidationError("la ruta no es un archivo", path)
    if path.suffix.lower() not in MESH_SUFFIXES:
        admitidas = ", ".join(sorted(MESH_SUFFIXES))
        raise ModelValidationError(
            f"extensión '{path.suffix or '(ninguna)'}' no admitida; usa {admitidas}", path
        )


def _validate(path: Path, limits: ModelLimits):
    """`load_and_validate` con todos los fallos de lectura traducidos a ModelValidationError."""
    try:
        return load_and_validate(path, limits)
    except ModelValidationError:
        raise
    except MeshLoadError as exc:
        raise ModelValidationError(str(exc), path) from None
    except (OSError, ValueError, IndexError) as exc:
        raise ModelValidationError(f"no se pudo leer el modelo: {exc}", path) from None


def _atomic_write(target: Path, data: bytes) -> None:
    """Escribe `data` en un temporal de la misma carpeta y lo mueve con `os.replace` (M5.8)."""
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".importando_", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _rejected(exc: ModelValidationError) -> ImportResult:
    return ImportResult(STATUS_REJECTED, None, None, None, None, str(exc), error=exc)


def import_model(src_path, limits: ModelLimits | None = None,
                 imported_dir=IMPORTED_DIR) -> ImportResult:
    """Valida `src_path` y copia sus bytes originales a `imported_dir` (M5.1–M5.10)."""
    limits = limits if limits is not None else ModelLimits()
    path = Path(src_path)
    folder = Path(imported_dir)
    try:
        _check_source(path)
        mesh = _validate(path, limits)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ModelValidationError(f"no se pudo leer el archivo: {exc}", path) from None

        name = sanitize_catalog_name(path.stem)
        created_dir = not folder.exists()
        try:
            folder.mkdir(parents=True, exist_ok=True)  # M5.2
        except OSError as exc:
            raise ModelValidationError(
                f"no se pudo crear la carpeta {folder}: {exc}", path
            ) from None

        target, status = resolve_target(name, path.suffix, folder, data)
        if status == STATUS_IMPORTED:
            try:
                _atomic_write(target, data)
            except OSError as exc:
                if created_dir:
                    try:
                        folder.rmdir()  # solo si quedó vacía
                    except OSError:
                        pass
                raise ModelValidationError(
                    f"error de escritura al copiar a {target}: {exc}", path
                ) from None
    except ModelValidationError as exc:
        return _rejected(exc)

    warnings: list[str] = []
    if path.suffix.lower() == ".obj" and _MATERIAL_LINE.search(data):
        warnings.append(
            "el archivo usa mtllib/usemtl: los materiales y texturas se ignoran "
            "y no se copian los archivos .mtl ni las texturas"
        )
    if decimation_backend() is None:
        warnings.append(
            "no hay backend de decimación (OpenMesh o fast-simplification); para verlo "
            f"con LOD instala: {INSTALL_HINT}"
        )

    n_v, n_t = len(mesh.vertices), int(mesh.triangle_count)
    if status == STATUS_EXISTING:
        message = (
            f"El modelo ya estaba importado como '{target.name}' "
            f"({n_v} vértices, {n_t} triángulos); no se ha copiado nada."
        )
    else:
        message = (
            f"Modelo importado como '{target.name}' en {folder} "
            f"({n_v} vértices, {n_t} triángulos)."
        )
    return ImportResult(status, target.stem, target, n_v, n_t, message, tuple(warnings))
