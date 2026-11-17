"""Cámara y matrices de vista/proyección con numpy (tarea 23).

Las matrices se construyen en Python con numpy (R18.1) y se suben a los shaders 3D
de shaders/scene3d/. Convenciones (como OpenGL):

- Sistema de la mano derecha; la cámara mira hacia -Z en espacio de vista.
- `look_at` y `perspective` devuelven matrices 4x4 float32 en convención
  fila-por-fila de numpy (M[fila, columna]); para subirlas a moderngl se transponen
  (column-major) en el renderer, o se escriben con el orden que espere el programa.
- `perspective` mapea la profundidad al rango NDC [-1, 1] de OpenGL.

La cámara interactiva es una cámara órbita (OrbitCamera): yaw/pitch/distancia
alrededor de un centro, sin pan (G9). `trajectory` genera una lista determinista de
poses para los experimentos y la métrica de popping (R30.4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def normalize(v: np.ndarray) -> np.ndarray:
    """Vector unitario; devuelve el vector tal cual si su norma es ~0."""
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return v.copy()
    return v / n


def look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """Matriz de vista que coloca la cámara en `eye` mirando a `target` (R23.2).

    Mano derecha, mirando hacia -Z en espacio de vista, igual que gluLookAt.
    """
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = normalize(target - eye)  # forward
    s = normalize(np.cross(f, up))  # right
    u = np.cross(s, f)  # true up
    m = np.eye(4, dtype=np.float64)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m.astype(np.float32)


def perspective(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Matriz de proyección en perspectiva con profundidad NDC [-1, 1] (OpenGL).

    fov_y_deg: campo de visión vertical en grados; aspect = ancho/alto.
    """
    if not (near > 0.0 and far > near):
        raise ValueError("se requiere 0 < near < far")
    if not (aspect > 0.0):
        raise ValueError("aspect debe ser > 0")
    f = 1.0 / math.tan(math.radians(fov_y_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m.astype(np.float32)


@dataclass(frozen=True)
class OrbitCamera:
    """Cámara órbita alrededor de un centro: yaw/pitch/distancia, sin pan (G9).

    yaw y pitch en radianes; pitch se limita para no cruzar los polos. La distancia
    (dolly) es siempre > 0. flechas = yaw/pitch, RePág/AvPág = dolly (R24.2).
    """

    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    pitch: float = 0.0
    distance: float = 6.0
    fov_y_deg: float = 45.0
    pitch_limit: float = math.radians(89.0)

    def eye(self) -> np.ndarray:
        """Posición de la cámara en coordenadas de mundo."""
        cx, cy, cz = self.center
        cp = math.cos(self.pitch)
        x = cx + self.distance * cp * math.sin(self.yaw)
        y = cy + self.distance * math.sin(self.pitch)
        z = cz + self.distance * cp * math.cos(self.yaw)
        return np.array([x, y, z], dtype=np.float64)

    def view_matrix(self) -> np.ndarray:
        return look_at(self.eye(), self.center)

    def projection(self, aspect: float, near: float = 0.05, far: float = 1000.0) -> np.ndarray:
        return perspective(self.fov_y_deg, aspect, near, far)

    def distance_to(self, point) -> float:
        """Distancia de la cámara a un punto de mundo (para la selección de LOD)."""
        return float(np.linalg.norm(self.eye() - np.asarray(point, dtype=np.float64)))

    def orbit(self, d_yaw: float, d_pitch: float) -> "OrbitCamera":
        """Nueva cámara con yaw/pitch desplazados (flechas, R24.2)."""
        import dataclasses

        pitch = max(-self.pitch_limit, min(self.pitch_limit, self.pitch + d_pitch))
        return dataclasses.replace(self, yaw=self.yaw + d_yaw, pitch=pitch)

    def dolly(self, factor: float, min_d: float = 0.1, max_d: float = 1000.0) -> "OrbitCamera":
        """Nueva cámara acercada/alejada (RePág/AvPág, R24.2). factor > 1 aleja."""
        import dataclasses

        distance = max(min_d, min(max_d, self.distance * factor))
        return dataclasses.replace(self, distance=distance)


def trajectory(seed: int, n_frames: int, center=(0.0, 0.0, 0.0), fov_y_deg: float = 45.0) -> list[OrbitCamera]:
    """Lista determinista de poses de cámara para experimentos y popping (R30.4).

    La misma semilla y n_frames producen exactamente la misma lista en cada
    ejecución: la cámara orbita suavemente y oscila la distancia de forma
    determinista (sin números aleatorios en el recorrido, solo la semilla fija la
    fase inicial). Así E6–E10 y la métrica de popping son reproducibles.
    """
    if n_frames < 1:
        raise ValueError("n_frames debe ser >= 1")
    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    base_distance = 8.0
    poses: list[OrbitCamera] = []
    for k in range(n_frames):
        t = k / max(1, n_frames - 1)  # 0..1
        yaw = phase + 2.0 * math.pi * t  # una vuelta completa
        pitch = math.radians(25.0) * math.sin(2.0 * math.pi * t)
        distance = base_distance * (1.0 + 0.5 * (0.5 - 0.5 * math.cos(2.0 * math.pi * t)))
        poses.append(
            OrbitCamera(
                center=tuple(float(c) for c in center),
                yaw=yaw,
                pitch=pitch,
                distance=distance,
                fov_y_deg=fov_y_deg,
            )
        )
    return poses
