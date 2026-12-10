"""Fuente de entrada de la escena 3D (tarea 26).

Scene3DSource posee el renderer y el FBO_Escena (G1). Su textura de color es la
Textura_de_Entrada de la etapa de imagen: el Processor la usa como `source`, igual
que una imagen o un frame de vídeo, sin cambiar los shaders 2D (R22.3).

A diferencia de la fuente de vídeo (un lector pasivo), la escena 3D renderiza en vivo
en cada cambio de cámara o de LOD (G2). open_scene3d valida la ruta opcional de malla
externa y crea la fuente; los errores de apertura son Scene3DOpenError (código 2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import Scene3DSettings
from src.texture_loader import ImageLoadError, VIDEO_ONLY_SUFFIXES

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "assets" / "models"
MESH_SUFFIXES = (".ply", ".obj")


def available_models(models_dir: Path = MODELS_DIR) -> list[str]:
    """Nombres de las mallas externas de assets/models/ (orden alfabético)."""
    try:
        return sorted(
            p.name for p in Path(models_dir).iterdir()
            if p.is_file() and p.suffix.lower() in MESH_SUFFIXES
        )
    except OSError:
        return []


class Scene3DOpenError(ImageLoadError):
    """No se pudo abrir la fuente de escena 3D o una malla externa (código 2).

    Subclase de ImageLoadError (como VideoOpenError) para que main.py la mapee al
    código de salida 2 (R32.3). No llama a ImageLoadError.__init__ (listaría
    imágenes); lista por separado los Modelos_Incluidos de assets/models/ y los
    Modelos_Importados de assets/models/importados/ usando el catálogo (M1.7).
    """

    def __init__(self, path, reason: str, models_dir: Path = MODELS_DIR,
                 imported_dir: Path | None = None):
        from src.scene3d import catalog  # import diferido: catalog importa este módulo

        if imported_dir is None:
            imported_dir = Path(models_dir) / "importados"
        entries = catalog.build_catalog(models_dir, imported_dir)
        self.path = None if path is None else Path(path)
        self.reason = reason
        self.available = [e.name for e in entries if e.origin == catalog.ORIGIN_BUNDLED]
        self.imported = [e.name for e in entries if e.origin == catalog.ORIGIN_IMPORTED]

        def _listing(names, empty):
            return "\n".join(f"  - {n}" for n in names) if names else f"  {empty}"

        ruta = f"Ruta: {self.path}\n" if self.path is not None else ""
        Exception.__init__(
            self,
            f"No se pudo abrir la escena 3D.\n{ruta}Motivo: {reason}\n"
            f"Modelos incluidos en assets\\models:\n"
            f"{_listing(self.available, '(ninguno; ejecuta tools/make_model.py)')}\n"
            f"Modelos importados en assets\\models\\importados:\n"
            f"{_listing(self.imported, '(ninguno; usa --import-model RUTA)')}",
        )


def validate_mesh_path(mesh_path) -> Path:
    """Valida la ruta opcional de malla externa (R22.5). Lanza Scene3DOpenError (código 2)."""
    path = Path(mesh_path)
    suffix = path.suffix.lower()
    if suffix in VIDEO_ONLY_SUFFIXES:
        raise Scene3DOpenError(path, "es un archivo de vídeo; ábrelo con --video RUTA")
    if suffix not in MESH_SUFFIXES:
        raise Scene3DOpenError(
            path,
            f"extensión «{path.suffix}» no admitida; usa una de: " + ", ".join(MESH_SUFFIXES),
        )
    if not path.exists():
        raise Scene3DOpenError(path, "el archivo no existe")
    if not path.is_file():
        raise Scene3DOpenError(path, "la ruta no es un archivo")
    return path


class Scene3DSource:
    """Fuente de la escena 3D: posee el renderer y expone la textura de color.

    No crea el contexto GL por sí misma; recibe el renderer ya construido (que sí
    necesita el contexto de la App). Mantiene las mallas por nivel, las instancias y
    las últimas estadísticas de render (R25.7). El render concreto lo coordina la App
    con el estado 3D (state3d) en la tarea de integración.
    """

    backend = "scene3d"

    def __init__(self, settings: Scene3DSettings, mesh_path: Path | None = None):
        self.settings = settings
        self.mesh_path = mesh_path
        self.size = tuple(settings.fbo_size)  # (W, H)
        self.n_frames = None  # no es un vídeo; sin número de frames
        self.durations = None
        self.last_stats: dict = {}

    def describe(self) -> str:
        """Resumen en consola, una vez antes del primer frame (R22.6)."""
        w, h = self.size
        shapes = ", ".join(self.settings.shapes)
        extra = f" | malla: {self.mesh_path.name}" if self.mesh_path is not None else ""
        return (
            f"Escena 3D: {w}x{h} | {self.settings.instances} instancias | "
            f"semilla {self.settings.seed} | formas: {shapes}{extra} | "
            f"BVH SAH: hoja <= {self.settings.bvh_leaf_size}, "
            f"{self.settings.bvh_sah_bins} bins, grupos {self.settings.bvh_group_px:g} px"
        )

    def close(self) -> None:
        """La App libera el renderer; aquí no hay recursos propios adicionales."""


def open_scene3d(settings: Scene3DSettings, mesh_path=None) -> Scene3DSource:
    """Abre la fuente de escena 3D (R22.1). Valida la malla externa opcional (R22.5).

    No crea la ventana ni el contexto (eso lo hace la App, como con el vídeo). Lanza
    Scene3DOpenError (código 2) si la ruta de malla no es válida.
    """
    path = validate_mesh_path(mesh_path) if mesh_path is not None else None
    return Scene3DSource(settings, mesh_path=path)
