"""Escena con N instancias y agrupación por nivel de LOD (tareas 23, 25, 28).

Las posiciones y escalas de las N instancias se generan de forma determinista con una
semilla fija (R23.4): la misma semilla produce siempre la misma escena. La selección
de nivel y la agrupación por nivel se calculan en CPU con numpy (G10); la suma de
instancias por nivel es siempre N, porque el LOD nunca descarta objetos (R19.4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.scene3d import lod


@dataclass(frozen=True)
class Instances:
    """Instancias de la escena: centros, escalas y radios de malla base."""

    centers: np.ndarray  # (N, 3) float32
    scales: np.ndarray  # (N,) float32
    base_radius: float  # radio de la malla sin escalar (esfera unidad → 1.0)

    @property
    def count(self) -> int:
        return int(self.centers.shape[0])

    def radii(self) -> np.ndarray:
        """Radio del volumen envolvente de cada instancia (escala · radio base)."""
        return self.scales * self.base_radius

    def model_matrices(self) -> np.ndarray:
        """Matrices modelo (N, 4, 4): escala uniforme + traslación al centro.

        Solo escala y traslación (sin rotación): basta para variar el tamaño en
        pantalla y la posición de cada instancia (relajación acotada R18).
        """
        n = self.count
        m = np.zeros((n, 4, 4), dtype=np.float32)
        s = self.scales.astype(np.float32)
        m[:, 0, 0] = s
        m[:, 1, 1] = s
        m[:, 2, 2] = s
        m[:, 3, 3] = 1.0
        m[:, 0, 3] = self.centers[:, 0]
        m[:, 1, 3] = self.centers[:, 1]
        m[:, 2, 3] = self.centers[:, 2]
        return m


def make_instances(n: int, seed: int, base_radius: float = 1.0, extent: float = 20.0) -> Instances:
    """Genera N instancias deterministas con posiciones y escalas (R23.4).

    Las posiciones se reparten en un cubo de lado 2·extent centrado en el origen; las
    escalas varían en [0.3, 1.5]. La semilla fija hace la escena reproducible.

    Con n = 1 la única instancia va al origen con escala 1 (modo "modelo único"),
    para inspeccionar un solo modelo sin réplicas.
    """
    if n < 1:
        raise ValueError("n debe ser >= 1")
    if n == 1:
        # Modelo único: una sola instancia en el origen (donde mira la cámara órbita)
        # con escala 1, para ver el modelo cargado entero y sin réplicas.
        return Instances(
            centers=np.zeros((1, 3), dtype=np.float32),
            scales=np.ones(1, dtype=np.float32),
            base_radius=float(base_radius),
        )
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-extent, extent, size=(n, 3)).astype(np.float32)
    scales = rng.uniform(0.3, 1.5, size=n).astype(np.float32)
    return Instances(centers=centers, scales=scales, base_radius=float(base_radius))


def select_levels(
    instances: Instances,
    camera,
    fbo_height: int,
    thresholds,
    n_levels: int,
    by_size: bool = True,
    prev_levels: np.ndarray | None = None,
    hysteresis_band: float = 0.0,
    effective_radius_scale: float = 1.0,
) -> np.ndarray:
    """Nivel de LOD de cada instancia (0..n_levels-1) según cámara y umbrales.

    by_size: selección por tamaño proyectado (R25.2) o por distancia (R25.3). Con
    `hysteresis_band` > 0 y `prev_levels` se aplica histéresis (R27.1). El resultado
    se recorta al rango válido de niveles. `effective_radius_scale` ajusta el radio
    efectivo según el volumen envolvente elegido (R26.5).
    """
    eye = camera.eye()
    d = np.linalg.norm(instances.centers.astype(np.float64) - eye[None, :], axis=1)
    if by_size:
        r = instances.radii().astype(np.float64) * effective_radius_scale
        px = lod.projected_size(r, d, camera.fov_y_deg, fbo_height)
        if hysteresis_band > 0.0 and prev_levels is not None:
            levels = lod.select_with_hysteresis(px, thresholds, prev_levels, hysteresis_band)
        else:
            levels = lod.select_by_size(px, thresholds)
    else:
        levels = lod.select_by_distance(d, thresholds)
    return np.clip(levels, 0, n_levels - 1).astype(np.int64)


def popping_over_trajectory(
    instances: Instances,
    cameras,
    fbo_height: int,
    thresholds,
    n_levels: int,
    hysteresis_band: float,
    by_size: bool = True,
) -> int:
    """Nº total de cambios de nivel al recorrer una trayectoria de cámara (R27.3).

    Lógica pura (sin GPU): simula la selección de nivel de cada instancia en cada
    pose de `cameras` y suma los cambios entre fotogramas consecutivos. Con
    `hysteresis_band > 0` arrastra el nivel previo con la banda (R27.1), lo que reduce
    o iguala el popping frente a sin histéresis (R27.4). Se usa para la métrica de
    popping de los experimentos y para los tests sin contexto OpenGL.
    """
    prev = None
    prev_levels = np.zeros(instances.count, dtype=np.int64)
    total = 0
    for cam in cameras:
        levels = select_levels(
            instances,
            cam,
            fbo_height,
            thresholds,
            n_levels,
            by_size=by_size,
            prev_levels=prev_levels if hysteresis_band > 0.0 else None,
            hysteresis_band=hysteresis_band,
        )
        if prev is not None:
            total += int(np.sum(levels != prev))
        prev = levels
        prev_levels = levels
    return total


def group_by_level(levels: np.ndarray, n_levels: int) -> list[np.ndarray]:
    """Índices de instancia agrupados por nivel (una lista por nivel) (R25.4).

    La concatenación de todos los grupos cubre las N instancias sin pérdidas ni
    duplicados: el LOD agrupa, nunca descarta (R19.4).
    """
    levels = np.asarray(levels, dtype=np.int64)
    return [np.nonzero(levels == lvl)[0] for lvl in range(n_levels)]
