"""Selección de nivel de LOD e histéresis (tareas 27, 33).

Toda la lógica de selección vive en CPU con numpy (G10), para poder testearla contra
una referencia, igual que el resto del proyecto. OpenGL 3.3 no tiene compute shaders.

Sin culling (R19): la selección solo cambia qué malla usa cada instancia; nunca
descarta objetos. La suma de instancias por nivel es siempre N.

Niveles: 0 = más detalle (más triángulos), nivel_max = menos detalle. Más píxeles de
tamaño proyectado → nivel más fino (0); más distancia → nivel más grosero (R25.8).
"""

from __future__ import annotations

import math

import numpy as np


def projected_size(radius, distance, fov_y_deg: float, height_px: int) -> np.ndarray:
    """Tamaño proyectado en píxeles: px ≈ H·r / (d·tan(fov/2)) (R25.2).

    Admite escalares o arrays (una entrada por instancia). La distancia se acota por
    abajo a un épsilon para no dividir por cero cuando la cámara está sobre el objeto.
    """
    r = np.asarray(radius, dtype=np.float64)
    d = np.asarray(distance, dtype=np.float64)
    d = np.maximum(d, 1e-9)
    half_fov = math.radians(fov_y_deg) / 2.0
    return height_px * r / (d * math.tan(half_fov))


def select_by_size(px, thresholds) -> np.ndarray:
    """Nivel de LOD según el tamaño proyectado en píxeles (R25.2).

    `thresholds` son los límites decrecientes entre niveles finos y gruesos, p. ej.
    [64, 32, 16, 8]: px >= 64 → nivel 0; 32 <= px < 64 → 1; …; px < 8 → 4. Con K
    umbrales hay K+1 niveles (0..K). Más píxeles → nivel más fino.
    """
    px = np.asarray(px, dtype=np.float64)
    thr = np.asarray(thresholds, dtype=np.float64)
    if thr.ndim != 1 or len(thr) == 0:
        raise ValueError("thresholds debe ser una lista no vacía")
    # nivel = número de umbrales que px NO alcanza.
    level = np.sum(px[..., None] < thr, axis=-1)
    return level.astype(np.int64)


def select_by_distance(distance, thresholds) -> np.ndarray:
    """Nivel de LOD según la distancia (R25.3).

    `thresholds` son distancias crecientes; más distancia → nivel más grosero. Con K
    umbrales hay K+1 niveles. Es la alternativa a `select_by_size` para comparar.
    """
    d = np.asarray(distance, dtype=np.float64)
    thr = np.asarray(thresholds, dtype=np.float64)
    if thr.ndim != 1 or len(thr) == 0:
        raise ValueError("thresholds debe ser una lista no vacía")
    level = np.sum(d[..., None] >= thr, axis=-1)
    return level.astype(np.int64)


def select_with_hysteresis(px, thresholds, prev_level, band: float) -> np.ndarray:
    """Selección por tamaño con histéresis para evitar popping (R27.1, R27.2).

    Un objeto solo sube de detalle (baja de número de nivel) cuando px supera
    `umbral + band/2`, y solo baja de detalle cuando px cae por debajo de
    `umbral - band/2`. Si px queda dentro de la banda, conserva `prev_level`. A px
    constante nunca oscila (R27.2).
    """
    px = np.asarray(px, dtype=np.float64)
    prev = np.asarray(prev_level, dtype=np.int64)
    thr = np.asarray(thresholds, dtype=np.float64)
    half = band / 2.0
    finer = select_by_size(px, thr + half)  # nivel si solo pudiéramos ganar detalle
    coarser = select_by_size(px, thr - half)  # nivel si solo pudiéramos perder detalle
    # finer <= coarser siempre. Mantener prev si está dentro de [finer, coarser].
    level = np.clip(prev, finer, coarser)
    return level.astype(np.int64)


def level_colors(n_levels: int) -> np.ndarray:
    """Colores RGB por nivel para la vista de depuración (R25.5)."""
    palette = np.array(
        [
            [0.20, 0.80, 0.30],  # 0: verde (más detalle)
            [0.30, 0.65, 0.95],  # 1: azul
            [0.95, 0.85, 0.25],  # 2: amarillo
            [0.95, 0.55, 0.20],  # 3: naranja
            [0.90, 0.25, 0.25],  # 4: rojo (menos detalle)
            [0.70, 0.40, 0.90],  # 5: morado (reserva)
        ],
        dtype=np.float32,
    )
    if n_levels <= len(palette):
        return palette[:n_levels]
    reps = int(math.ceil(n_levels / len(palette)))
    return np.tile(palette, (reps, 1))[:n_levels]


def popping_count(level_sequence) -> int:
    """Número de cambios de nivel a lo largo de una secuencia (métrica de popping, R27.3).

    `level_sequence` es una lista/array de niveles de un mismo objeto a lo largo de
    una trayectoria determinista de cámara (un valor por fotograma). Cuenta cuántas
    veces el nivel cambia de un fotograma al siguiente.
    """
    seq = np.asarray(level_sequence, dtype=np.int64).ravel()
    if seq.size < 2:
        return 0
    return int(np.sum(seq[1:] != seq[:-1]))
