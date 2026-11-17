"""Matrices de vista/proyección y cámara órbita (tarea 23, R18.1, R23.2, R30.4)."""

import math

import numpy as np
import pytest

from src.scene3d import camera


def test_view_matrix_matches_numpy_reference():
    eye = np.array([0.0, 0.0, 5.0])
    target = np.array([0.0, 0.0, 0.0])
    m = camera.look_at(eye, target).astype(np.float64)
    # Un punto en el origen en espacio de vista debe quedar en (0, 0, -5).
    p = m @ np.array([0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(p[:3], [0.0, 0.0, -5.0], atol=1e-6)
    # La cámara mira hacia -Z: un punto delante (hacia el target) tiene z de vista menor.
    front = m @ np.array([0.0, 0.0, -1.0, 1.0])
    assert front[2] < p[2]


def test_view_matrix_is_rigid():
    m = camera.look_at([3.0, 2.0, 7.0], [0.0, 0.0, 0.0]).astype(np.float64)
    rot = m[:3, :3]
    # La parte rotacional es ortonormal.
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-6)
    assert abs(np.linalg.det(rot) - 1.0) < 1e-6


def test_perspective_matches_numpy_reference():
    fov, aspect, near, far = 45.0, 16 / 9, 0.1, 100.0
    m = camera.perspective(fov, aspect, near, far).astype(np.float64)
    f = 1.0 / math.tan(math.radians(fov) / 2.0)
    assert abs(m[0, 0] - f / aspect) < 1e-6
    assert abs(m[1, 1] - f) < 1e-6
    assert abs(m[3, 2] + 1.0) < 1e-6
    # El plano near mapea a NDC z = -1 y el far a +1 (OpenGL).
    pn = m @ np.array([0.0, 0.0, -near, 1.0])
    pf = m @ np.array([0.0, 0.0, -far, 1.0])
    assert abs(pn[2] / pn[3] + 1.0) < 1e-5
    assert abs(pf[2] / pf[3] - 1.0) < 1e-5


def test_perspective_rejects_bad_planes():
    with pytest.raises(ValueError):
        camera.perspective(45.0, 1.0, 0.0, 100.0)
    with pytest.raises(ValueError):
        camera.perspective(45.0, 1.0, 10.0, 1.0)


def test_orbit_camera_distance_and_dolly():
    cam = camera.OrbitCamera(distance=6.0)
    assert abs(np.linalg.norm(cam.eye()) - 6.0) < 1e-6
    nearer = cam.dolly(0.5)
    assert nearer.distance < cam.distance
    farther = cam.dolly(2.0)
    assert farther.distance > cam.distance


def test_orbit_pitch_is_clamped():
    cam = camera.OrbitCamera()
    up = cam.orbit(0.0, math.radians(200.0))
    assert abs(up.pitch) <= cam.pitch_limit + 1e-9


def test_trajectory_is_deterministic():
    a = camera.trajectory(seed=42, n_frames=20)
    b = camera.trajectory(seed=42, n_frames=20)
    assert len(a) == len(b) == 20
    for ca, cb in zip(a, b):
        assert ca == cb
    # Semilla distinta cambia la fase inicial.
    c = camera.trajectory(seed=43, n_frames=20)
    assert any(ca != cc for ca, cc in zip(a, c))
