"""Métricas de error visual: PSNR, SSIM, diferencia de bordes (tarea 37, R28.4)."""

import numpy as np
import pytest

from src.scene3d import metrics


def _rng_image(seed=0, shape=(32, 32, 3)):
    rng = np.random.default_rng(seed)
    return (rng.uniform(0, 255, shape)).astype(np.uint8)


def test_psnr_identical_is_inf():
    img = _rng_image()
    assert metrics.psnr(img, img) == float("inf")


def test_psnr_decreases_with_more_noise():
    img = _rng_image().astype(np.float64) / 255.0
    small = np.clip(img + 0.01, 0, 1)
    big = np.clip(img + 0.1, 0, 1)
    assert metrics.psnr(img, small) > metrics.psnr(img, big)


def test_psnr_known_value():
    # Diferencia constante de 0.1 en todos los píxeles: MSE = 0.01, PSNR = 20 dB.
    a = np.full((8, 8), 0.5)
    b = np.full((8, 8), 0.4)
    assert abs(metrics.psnr(a, b) - 20.0) < 1e-6


def test_ssim_identical_is_one():
    img = _rng_image()
    assert abs(metrics.ssim(img, img) - 1.0) < 1e-6


def test_ssim_lower_for_different_images():
    a = _rng_image(seed=1)
    b = _rng_image(seed=2)
    assert metrics.ssim(a, b) < metrics.ssim(a, a)


def test_edge_diff_zero_for_identical():
    img = _rng_image()
    assert metrics.edge_diff(img, img) == 0.0


def test_edge_diff_positive_for_different():
    a = np.zeros((16, 16), dtype=np.float64)
    b = a.copy()
    b[:, 8:] = 1.0  # introduce un borde vertical
    assert metrics.edge_diff(a, b) > 0.0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.psnr(np.zeros((4, 4)), np.zeros((5, 5)))
    with pytest.raises(ValueError):
        metrics.ssim(np.zeros((4, 4)), np.zeros((5, 5)))
