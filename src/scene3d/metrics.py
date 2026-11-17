"""Métricas de error visual del LOD en numpy (tarea 37).

PSNR, SSIM y diferencia de bordes, sin scipy ni skimage (G12), para mantener
requirements.txt en 4 dependencias. Operan sobre capturas (arrays H×W×C uint8 o
float). El error visual del LOD compara el render con LOD contra el de máxima calidad
(R28.4). La diferencia de bordes reutiliza el Sobel de la etapa de imagen.
"""

from __future__ import annotations

import numpy as np


def _as_float(img) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    if a.dtype == np.uint8 or a.max() > 1.0:
        # Se asume rango [0, 255] si hay valores > 1.
        a = a / 255.0
    return a


def _to_gray(img: np.ndarray) -> np.ndarray:
    """Luminancia Rec.601 (coherente con S4 del proyecto)."""
    a = _as_float(img)
    if a.ndim == 2:
        return a
    rgb = a[..., :3]
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float64)


def psnr(a, b, data_range: float = 1.0) -> float:
    """PSNR en dB entre dos imágenes del mismo tamaño (R28.4).

    Imágenes idénticas devuelven inf (MSE 0). Se comparan en [0, 1].
    """
    fa = _as_float(a)
    fb = _as_float(b)
    if fa.shape != fb.shape:
        raise ValueError(f"las imágenes deben tener el mismo tamaño: {fa.shape} vs {fb.shape}")
    mse = float(np.mean((fa - fb) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(20.0 * np.log10(data_range) - 10.0 * np.log10(mse))


def ssim(a, b, window: int = 7, data_range: float = 1.0) -> float:
    """SSIM global (media de la SSIM local) entre dos imágenes en gris (R28.4).

    Implementación numpy con ventana cuadrada uniforme (sin dependencias). Imágenes
    idénticas devuelven 1.0. Usa las constantes estándar C1, C2 de Wang et al. 2004.
    """
    ga = _to_gray(a)
    gb = _to_gray(b)
    if ga.shape != gb.shape:
        raise ValueError(f"las imágenes deben tener el mismo tamaño: {ga.shape} vs {gb.shape}")
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_a = _box_mean(ga, window)
    mu_b = _box_mean(gb, window)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    var_a = _box_mean(ga * ga, window) - mu_a2
    var_b = _box_mean(gb * gb, window) - mu_b2
    cov_ab = _box_mean(ga * gb, window) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * cov_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (var_a + var_b + c2)
    ssim_map = num / den
    return float(np.mean(ssim_map))


def _box_mean(img: np.ndarray, window: int) -> np.ndarray:
    """Media local con ventana cuadrada `window`×`window` y borde replicado."""
    if window < 1 or window % 2 == 0:
        raise ValueError("window debe ser impar y >= 1")
    r = window // 2
    padded = np.pad(img, r, mode="edge")
    # Suma por integral de área sumada (rápida y exacta).
    cumsum = padded.cumsum(axis=0).cumsum(axis=1)
    cumsum = np.pad(cumsum, ((1, 0), (1, 0)), mode="constant")
    h, w = img.shape
    total = (
        cumsum[window:window + h, window:window + w]
        - cumsum[0:h, window:window + w]
        - cumsum[window:window + h, 0:w]
        + cumsum[0:h, 0:w]
    )
    return total / (window * window)


def sobel_magnitude(img) -> np.ndarray:
    """Magnitud del gradiente Sobel sobre la luminancia (misma convención que la 2D).

    Gx = [-1 0 1; -2 0 2; -1 0 1], Gy = [-1 -2 -1; 0 0 0; 1 2 1], y hacia abajo.
    Borde replicado. Reutiliza la definición del Sobel de la etapa de imagen (R28.4).
    """
    g = _to_gray(img)
    p = np.pad(g, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.sqrt(gx * gx + gy * gy)


def edge_diff(a, b) -> float:
    """Diferencia de bordes: media del |Sobel(a) - Sobel(b)| (R28.4)."""
    ea = sobel_magnitude(a)
    eb = sobel_magnitude(b)
    if ea.shape != eb.shape:
        raise ValueError(f"las imágenes deben tener el mismo tamaño: {ea.shape} vs {eb.shape}")
    return float(np.mean(np.abs(ea - eb)))
