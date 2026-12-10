"""Catálogo_de_Modelos de la escena 3D (spec carga-modelos-obj, M1, M7.11, M7.12).

Módulo mayormente puro: solo lista directorios. El orden del catálogo es fijo
(M1.1):

1. el Modelo_Procedural (la forma de `scene3d.shapes` que carga la escena),
2. los Modelos_Incluidos de `assets/models/`, en orden alfabético,
3. los Modelos_Importados de `assets/models/importados/`, en orden alfabético.

Solo entran archivos regulares `.obj`/`.ply` sin distinguir mayúsculas (M1.2); una
carpeta `importados/` ausente cuenta como vacía (M1.8). `next_index` es la base pura
del ciclo con las teclas A/D (M7.12) y `with_cmdline_entry` sitúa la ruta de
`--scene3d RUTA` en el catálogo (M7.11).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config import SCENE3D_DEFAULTS
from src.scene3d.source import MESH_SUFFIXES, MODELS_DIR

IMPORTED_DIR = MODELS_DIR / "importados"

ORIGIN_PROCEDURAL = "procedural"
ORIGIN_BUNDLED = "incluido"
ORIGIN_IMPORTED = "importado"
ORIGIN_CMDLINE = "(línea de comandos)"

LICENSE_CC0 = "CC0"
LICENSE_USER = "aportado por el usuario"
LICENSE_NONE = "-"


@dataclass(frozen=True)
class CatalogEntry:
    """Entrada cargable del Catálogo_de_Modelos.

    `path` es None para el Modelo_Procedural; `shape` solo se usa en él.
    """

    name: str
    origin: str
    path: Path | None
    license: str
    shape: str | None = None


def _sort_key(path: Path) -> tuple[str, str]:
    """Orden alfabético estable: primero sin mayúsculas, después el nombre exacto."""
    return (path.name.lower(), path.name)


def list_model_files(folder) -> list[Path]:
    """Archivos regulares `.obj`/`.ply` de `folder` (sin recursión), en orden alfabético.

    Una carpeta inexistente o ilegible devuelve una lista vacía (M1.8).
    """
    try:
        files = [
            p for p in Path(folder).iterdir()
            if p.suffix.lower() in MESH_SUFFIXES and p.is_file()
        ]
    except OSError:
        return []
    return sorted(files, key=_sort_key)


def build_catalog(models_dir=MODELS_DIR, imported_dir=IMPORTED_DIR,
                  shapes=None) -> list[CatalogEntry]:
    """Construye el catálogo: procedural → incluidos → importados (M1.1, M1.2, M1.6)."""
    shapes = tuple(shapes) if shapes else tuple(SCENE3D_DEFAULTS["shapes"])
    shape = shapes[0]  # la escena procedural carga la primera forma
    catalog = [
        CatalogEntry(f"procedural ({shape})", ORIGIN_PROCEDURAL, None, LICENSE_NONE, shape)
    ]
    catalog += [
        CatalogEntry(p.name, ORIGIN_BUNDLED, p, LICENSE_CC0)
        for p in list_model_files(models_dir)
    ]
    catalog += [
        CatalogEntry(p.name, ORIGIN_IMPORTED, p, LICENSE_USER)
        for p in list_model_files(imported_dir)
    ]
    return catalog


def describe_entry(entry: CatalogEntry, limits) -> tuple[str, int | None, int | None, str | None]:
    """Devuelve `(licencia, vértices, triángulos, motivo)` de una entrada (M1.3, M1.4).

    Si la malla no supera el Validador_de_Modelos (o no se puede leer), vértices y
    triángulos son None y `motivo` contiene la razón en español; si no, `motivo` es None.
    """
    if entry.path is None:
        from src.scene3d import meshes

        try:
            base = meshes.levels_for(entry.shape or SCENE3D_DEFAULTS["shapes"][0])[0]
        except Exception as exc:  # forma desconocida: se informa, no se aborta
            return entry.license, None, None, str(exc)
        return entry.license, len(base.vertices), base.triangle_count, None

    from src.scene3d.meshio import MeshLoadError
    from src.scene3d.validator import ModelValidationError, load_and_validate

    try:
        mesh = load_and_validate(entry.path, limits)
    except ModelValidationError as exc:
        return entry.license, None, None, exc.reason
    except MeshLoadError as exc:
        return entry.license, None, None, str(exc)
    except (OSError, ValueError, IndexError) as exc:  # p. ej. PLY ASCII mal formado
        return entry.license, None, None, f"no se pudo leer el modelo: {exc}"
    return entry.license, len(mesh.vertices), mesh.triangle_count, None


def next_index(current: int, n: int, step: int) -> int:
    """Posición tras pulsar D (`step=+1`) o A (`step=-1`), con vuelta circular (M7.12)."""
    if n <= 0:
        raise ValueError("el catálogo está vacío")
    return (current + step) % n


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a.absolute() == b.absolute()


def with_cmdline_entry(catalog: list[CatalogEntry], path) -> tuple[list[CatalogEntry], int]:
    """Sitúa la ruta de `--scene3d RUTA` en el catálogo (M7.11).

    Si la ruta corresponde a una entrada existente, devuelve el catálogo sin cambios y
    su índice. Si no, devuelve un catálogo nuevo con una entrada "(línea de comandos)"
    justo después del Modelo_Procedural y el índice de esa entrada.
    """
    path = Path(path)
    for i, entry in enumerate(catalog):
        if entry.path is not None and _same_path(entry.path, path):
            return list(catalog), i
    entry = CatalogEntry(path.name, ORIGIN_CMDLINE, path, LICENSE_USER)
    insert_at = 1 if catalog and catalog[0].origin == ORIGIN_PROCEDURAL else 0
    new_catalog = list(catalog[:insert_at]) + [entry] + list(catalog[insert_at:])
    return new_catalog, insert_at


def _same_entry(a: CatalogEntry, b: CatalogEntry) -> bool:
    if a.path is None or b.path is None:
        return a.path is None and b.path is None and a.origin == b.origin
    return _same_path(a.path, b.path)


def step_catalog(old_catalog: list[CatalogEntry], old_index: int,
                 fresh: list[CatalogEntry], step: int) -> tuple[list[CatalogEntry], int]:
    """Catálogo y posición destino tras pulsar A (`step=-1`) o D (`step=+1`) (M7.1–M7.3).

    `fresh` es el catálogo recién leído del disco (S12). Se conserva la entrada
    "(línea de comandos)" del catálogo anterior, se localiza en `fresh` la entrada
    actual (por ruta, o el procedural) y se avanza con `next_index`. Si la entrada
    actual ya no existe en disco, se parte de la misma posición acotada al catálogo
    nuevo.
    """
    catalog = list(fresh)
    for entry in old_catalog:
        if entry.origin == ORIGIN_CMDLINE and entry.path is not None:
            if not any(e.path is not None and _same_path(e.path, entry.path) for e in catalog):
                insert_at = 1 if catalog and catalog[0].origin == ORIGIN_PROCEDURAL else 0
                catalog.insert(insert_at, entry)
    current = None
    if 0 <= old_index < len(old_catalog):
        cur = old_catalog[old_index]
        current = next((i for i, e in enumerate(catalog) if _same_entry(e, cur)), None)
    if current is None:
        current = min(max(int(old_index), 0), len(catalog) - 1)
    return catalog, next_index(current, len(catalog), step)
