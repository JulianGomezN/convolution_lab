"""Métrica de popping sobre trayectoria determinista (tarea 33; R27.3, R27.4, R30.4)."""

import numpy as np

from src.scene3d import scene
from src.scene3d.camera import OrbitCamera, trajectory


def _instances():
    return scene.make_instances(n=300, seed=11)


THRESHOLDS = (64.0, 32.0, 16.0, 8.0)
N_LEVELS = 5
H = 720


def test_popping_hysteresis_leq_without():
    inst = _instances()
    cams = trajectory(seed=3, n_frames=60)
    no_h = scene.popping_over_trajectory(inst, cams, H, THRESHOLDS, N_LEVELS, hysteresis_band=0.0)
    with_h = scene.popping_over_trajectory(inst, cams, H, THRESHOLDS, N_LEVELS, hysteresis_band=6.0)
    assert with_h <= no_h


def test_popping_zero_for_static_camera():
    inst = _instances()
    # Misma cámara repetida: ningún cambio de nivel (R27.2 a nivel de trayectoria).
    cam = OrbitCamera(distance=30.0)
    cams = [cam] * 20
    assert scene.popping_over_trajectory(inst, cams, H, THRESHOLDS, N_LEVELS, hysteresis_band=0.0) == 0
    assert scene.popping_over_trajectory(inst, cams, H, THRESHOLDS, N_LEVELS, hysteresis_band=6.0) == 0


def test_popping_trajectory_is_deterministic():
    inst = _instances()
    cams = trajectory(seed=5, n_frames=40)
    a = scene.popping_over_trajectory(inst, cams, H, THRESHOLDS, N_LEVELS, hysteresis_band=0.0)
    b = scene.popping_over_trajectory(inst, cams, H, THRESHOLDS, N_LEVELS, hysteresis_band=0.0)
    assert a == b


def test_popping_positive_when_camera_moves():
    inst = _instances()
    cams = trajectory(seed=1, n_frames=80)
    moved = scene.popping_over_trajectory(inst, cams, H, THRESHOLDS, N_LEVELS, hysteresis_band=0.0)
    # Una trayectoria que orbita y hace dolly debe producir algún cambio de nivel.
    assert moved > 0
