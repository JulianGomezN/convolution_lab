"""Carga y validación de config/settings.json (R7).

`load_settings` lanza ConfigError con un mensaje en español (y línea/columna si
el JSON está mal escrito). Quien la llama decide conservar la configuración
anterior (R7.4). `SettingsWatcher` detecta cambios por mtime para la recarga
automática (R7.3).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.json"


class ConfigError(Exception):
    """settings.json no se puede leer o no es válido."""

    def __init__(self, message: str, line: int | None = None, column: int | None = None):
        super().__init__(message)
        self.line = line
        self.column = column


# Claves numéricas opcionales: (valor por defecto, mínimo, máximo). Coinciden
# con los límites de las teclas (σ: R11.2; umbral alto: R12.11, S7).
NUMERIC_KEYS = {
    "sigma": (2.0, 0.5, 10.0),
    "canny_sigma": (1.4, 0.5, 10.0),
    "canny_high": (0.3, 0.05, 1.0),
    "canny_low_ratio": (0.4, 0.0, 1.0),
    "alpha": (1.0, 0.0, 5.0),  # unsharp (R13.2)
}


# Valores por defecto del bloque opcional scene3d (spec escena-3d-lod, diseño).
SCENE3D_DEFAULTS = {
    "fbo_size": (1280, 720),
    "fov_deg": 45.0,
    "instances": 10000,
    "seed": 1234,
    "lod_pixel_thresholds": (64.0, 32.0, 16.0, 8.0),
    "hysteresis_band": 4.0,
    # Forma por defecto de la escena: el nudo toroidal (alargado y curvado) va primero
    # para que esfera, AABB y OBB tengan radios efectivos claramente distintos y el
    # cambio de volumen con T mueva de verdad el nivel de LOD de varias instancias (E).
    "shapes": ("nudo_toroidal", "icosfera"),
    # BVH sobre las instancias (Fase 10, R33.6): tamaño de hoja, bins de la SAH y
    # umbral en píxeles del modo de LOD por grupos.
    "bvh_leaf_size": 8,
    "bvh_sah_bins": 12,
    "bvh_group_px": 64.0,
    # Límites_de_Modelo (spec carga-modelos-obj, S9/M4.4): tamaño máximo del archivo
    # y número máximo de vértices y triángulos de un modelo cargado o importado.
    "model_max_bytes": 52_428_800,
    "model_max_vertices": 500_000,
    "model_max_triangles": 500_000,
    # Oclusión (Fase 11, R40.5): profundidad de la BVH donde se lanzan las queries,
    # fracción de nodos más cercanos que se dibujan como ocluidores y muestras mínimas
    # para considerar visible un candidato.
    "occlusion_bvh_depth": 6,
    "occlusion_occluder_frac": 0.25,
    "occlusion_min_samples": 0,
    # Semilado del cubo donde se reparten las instancias (R23.4). E12 usa 8 para la
    # escena densa (R41.1); la app y E6–E11 usan 20.
    "extent": 20.0,
}


@dataclass(frozen=True)
class Scene3DSettings:
    """Parámetros de la etapa 3D (bloque opcional "scene3d" de settings.json)."""

    fbo_size: tuple[int, int] = SCENE3D_DEFAULTS["fbo_size"]
    fov_deg: float = SCENE3D_DEFAULTS["fov_deg"]
    instances: int = SCENE3D_DEFAULTS["instances"]
    seed: int = SCENE3D_DEFAULTS["seed"]
    lod_pixel_thresholds: tuple[float, ...] = SCENE3D_DEFAULTS["lod_pixel_thresholds"]
    hysteresis_band: float = SCENE3D_DEFAULTS["hysteresis_band"]
    shapes: tuple[str, ...] = SCENE3D_DEFAULTS["shapes"]
    bvh_leaf_size: int = SCENE3D_DEFAULTS["bvh_leaf_size"]
    bvh_sah_bins: int = SCENE3D_DEFAULTS["bvh_sah_bins"]
    bvh_group_px: float = SCENE3D_DEFAULTS["bvh_group_px"]
    model_max_bytes: int = SCENE3D_DEFAULTS["model_max_bytes"]
    model_max_vertices: int = SCENE3D_DEFAULTS["model_max_vertices"]
    model_max_triangles: int = SCENE3D_DEFAULTS["model_max_triangles"]
    occlusion_bvh_depth: int = SCENE3D_DEFAULTS["occlusion_bvh_depth"]
    occlusion_occluder_frac: float = SCENE3D_DEFAULTS["occlusion_occluder_frac"]
    occlusion_min_samples: int = SCENE3D_DEFAULTS["occlusion_min_samples"]
    extent: float = SCENE3D_DEFAULTS["extent"]


@dataclass(frozen=True)
class Settings:
    custom_kernel: tuple[float, ...]  # 9 pesos, fila superior primero
    data: dict  # contenido completo (default_image lo lee main.py)
    sigma: float = NUMERIC_KEYS["sigma"][0]
    canny_sigma: float = NUMERIC_KEYS["canny_sigma"][0]
    canny_high: float = NUMERIC_KEYS["canny_high"][0]
    canny_low_ratio: float = NUMERIC_KEYS["canny_low_ratio"][0]
    alpha: float = NUMERIC_KEYS["alpha"][0]
    scene3d: Scene3DSettings = Scene3DSettings()


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def parse_number(key: str, value) -> float:
    """Valida una clave de NUMERIC_KEYS: número finito dentro de su rango."""
    _, lo, hi = NUMERIC_KEYS[key]
    if not _is_number(value):
        raise ConfigError(f"{key} no es un número: {value!r}")
    if not math.isfinite(value):
        raise ConfigError(f"{key} no es finito: {value!r}")
    if not lo <= value <= hi:
        raise ConfigError(f"{key} debe estar entre {lo:g} y {hi:g}; vale {value!r}")
    return float(value)


def parse_kernel(value) -> tuple[float, ...]:
    """Acepta una matriz 3x3 o una lista plana de 9 números finitos."""
    if not isinstance(value, list):
        raise ConfigError("custom_kernel debe ser una matriz 3x3 de números, p. ej. [[0, 0, 0], [0, 1, 0], [0, 0, 0]]")
    if all(isinstance(row, list) for row in value) and value:
        flat = [v for row in value for v in row]
        if len(value) != 3 or any(len(row) != 3 for row in value):
            lengths = ", ".join(str(len(row)) for row in value)
            raise ConfigError(
                f"custom_kernel debe tener 9 valores en 3 filas de 3; tiene {len(flat)} "
                f"en {len(value)} filas (longitudes: {lengths})"
            )
    else:
        flat = list(value)
    if len(flat) != 9:
        raise ConfigError(f"custom_kernel debe tener 9 valores (3x3); tiene {len(flat)}")
    for i, v in enumerate(flat):
        if not _is_number(v):
            raise ConfigError(f"custom_kernel[{i // 3}][{i % 3}] no es un número: {v!r}")
        if not math.isfinite(v):
            raise ConfigError(f"custom_kernel[{i // 3}][{i % 3}] no es finito: {v!r}")
    return tuple(float(v) for v in flat)


def _require_int(value, name: str, lo: int, hi: int) -> int:
    if not _is_number(value) or float(value) != int(value):
        raise ConfigError(f"scene3d.{name} debe ser un entero; vale {value!r}")
    iv = int(value)
    if not lo <= iv <= hi:
        raise ConfigError(f"scene3d.{name} debe estar entre {lo} y {hi}; vale {iv}")
    return iv


def _require_finite(value, name: str, lo: float, hi: float) -> float:
    if not _is_number(value) or not math.isfinite(value):
        raise ConfigError(f"scene3d.{name} debe ser un número finito; vale {value!r}")
    if not lo <= float(value) <= hi:
        raise ConfigError(f"scene3d.{name} debe estar entre {lo:g} y {hi:g}; vale {value!r}")
    return float(value)


def parse_scene3d(value) -> Scene3DSettings:
    """Valida el bloque opcional scene3d (spec escena-3d-lod). Claves con default."""
    if value is None:
        return Scene3DSettings()
    if not isinstance(value, dict):
        raise ConfigError("scene3d debe ser un objeto JSON {...}")
    d = SCENE3D_DEFAULTS

    size = value.get("fbo_size", list(d["fbo_size"]))
    if not (isinstance(size, (list, tuple)) and len(size) == 2):
        raise ConfigError("scene3d.fbo_size debe ser [ancho, alto]")
    w = _require_int(size[0], "fbo_size[0]", 16, 16384)
    h = _require_int(size[1], "fbo_size[1]", 16, 16384)

    fov = _require_finite(value.get("fov_deg", d["fov_deg"]), "fov_deg", 1.0, 179.0)
    instances = _require_int(value.get("instances", d["instances"]), "instances", 1, 1_000_000)
    seed = _require_int(value.get("seed", d["seed"]), "seed", 0, 2**31 - 1)
    band = _require_finite(value.get("hysteresis_band", d["hysteresis_band"]), "hysteresis_band", 0.0, 1024.0)

    thr_raw = value.get("lod_pixel_thresholds", list(d["lod_pixel_thresholds"]))
    if not (isinstance(thr_raw, (list, tuple)) and len(thr_raw) >= 1):
        raise ConfigError("scene3d.lod_pixel_thresholds debe ser una lista no vacía")
    thresholds = tuple(
        _require_finite(t, f"lod_pixel_thresholds[{i}]", 0.0, 1e6) for i, t in enumerate(thr_raw)
    )
    if any(thresholds[i] <= thresholds[i + 1] for i in range(len(thresholds) - 1)):
        raise ConfigError("scene3d.lod_pixel_thresholds debe ser estrictamente decreciente")

    shapes_raw = value.get("shapes", list(d["shapes"]))
    if not (isinstance(shapes_raw, (list, tuple)) and shapes_raw):
        raise ConfigError("scene3d.shapes debe ser una lista no vacía de nombres de forma")
    shapes = tuple(str(s) for s in shapes_raw)

    leaf = _require_int(value.get("bvh_leaf_size", d["bvh_leaf_size"]), "bvh_leaf_size", 1, 256)
    bins = _require_int(value.get("bvh_sah_bins", d["bvh_sah_bins"]), "bvh_sah_bins", 2, 256)
    group_px = _require_finite(value.get("bvh_group_px", d["bvh_group_px"]), "bvh_group_px", 0.0, 1e6)

    # Límites_de_Modelo (M4.5): enteros > 0; si no, ConfigError con nombre y valor.
    model_limits = {
        key: _require_int(value.get(key, d[key]), key, 1, 2**63 - 1)
        for key in ("model_max_bytes", "model_max_vertices", "model_max_triangles")
    }

    occ_depth = _require_int(
        value.get("occlusion_bvh_depth", d["occlusion_bvh_depth"]), "occlusion_bvh_depth", 0, 64
    )
    occ_frac = _require_finite(
        value.get("occlusion_occluder_frac", d["occlusion_occluder_frac"]),
        "occlusion_occluder_frac", 0.0, 1.0,
    )
    occ_samples = _require_int(
        value.get("occlusion_min_samples", d["occlusion_min_samples"]),
        "occlusion_min_samples", 0, 2**31 - 1,
    )
    extent = _require_finite(value.get("extent", d["extent"]), "extent", 0.0, 1e4)
    if extent <= 0.0:
        raise ConfigError(f"scene3d.extent debe ser mayor que 0; vale {extent!r}")

    return Scene3DSettings(
        **model_limits,
        bvh_leaf_size=leaf,
        bvh_sah_bins=bins,
        bvh_group_px=group_px,
        occlusion_bvh_depth=occ_depth,
        occlusion_occluder_frac=occ_frac,
        occlusion_min_samples=occ_samples,
        extent=extent,
        fbo_size=(w, h),
        fov_deg=fov,
        instances=instances,
        seed=seed,
        lod_pixel_thresholds=thresholds,
        hysteresis_band=band,
        shapes=shapes,
    )


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    path = Path(path)
    try:
        # utf-8-sig: el Bloc de notas puede guardar con BOM.
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ConfigError(f"no se pudo leer {path}: {exc.strerror or exc}") from None
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path} no está en UTF-8: {exc}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"JSON inválido en {path}, línea {exc.lineno}, columna {exc.colno}: {exc.msg}",
            line=exc.lineno,
            column=exc.colno,
        ) from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} debe contener un objeto JSON {{...}}")
    if "custom_kernel" not in data:
        raise ConfigError(f"falta la clave custom_kernel en {path}")
    numbers = {key: parse_number(key, data[key]) for key in NUMERIC_KEYS if key in data}
    scene3d = parse_scene3d(data.get("scene3d"))
    return Settings(
        custom_kernel=parse_kernel(data["custom_kernel"]), data=data, scene3d=scene3d, **numbers
    )


class SettingsWatcher:
    """Detecta cambios de settings.json comparando mtime y tamaño."""

    def __init__(self, path: Path = SETTINGS_PATH):
        self.path = Path(path)
        self._stamp = self._read_stamp()

    def _read_stamp(self):
        try:
            st = os.stat(self.path)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def changed(self) -> bool:
        """True si el archivo cambió desde la última llamada (o desde la creación)."""
        stamp = self._read_stamp()
        if stamp == self._stamp:
            return False
        self._stamp = stamp
        return stamp is not None
