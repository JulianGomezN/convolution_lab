"""Experimentos E6-E10 de la etapa 3D (tarea 38; R30).

Recorren una trayectoria de cámara determinista (mismos fotogramas en cada ejecución,
semilla fija, R30.4), miden con calentamiento y repeticiones como el benchmark 2D
(R30.3) y añaden columnas nuevas a un manifest, sin tocar el manifest 2D (G12):

- E6: LOD desactivado frente a activado con varias cantidades de instancias
     (triángulos, llamadas de dibujo, tiempo de GPU, FPS).
- E7: barrido del umbral de tamaño en píxeles frente a error visual (PSNR, SSIM,
     diferencia de bordes) y frente a rendimiento.
- E8: esfera, AABB y OBB: ajuste y diferencias en la elección de nivel de LOD.
- E9: histéresis desactivada frente a activada: número de cambios de nivel (popping).
- E10: Sobel sobre color frente a Sobel sobre profundidad/normales (R28.1).

Error visual del LOD (R28.4): el render con LOD se compara con el render de máxima
calidad (todas las instancias en el nivel más fino) con PSNR/SSIM y diferencia de
bordes (Sobel), en numpy sobre las capturas.
"""

from __future__ import annotations

import csv
import dataclasses
from datetime import datetime
from pathlib import Path

import numpy as np

from src import benchmark, capture
from src.config import Scene3DSettings
from src.render_pass import Quad
from src.scene3d import metrics, scene, volumes
from src.scene3d.camera import trajectory
from src.scene3d.controller import SceneController
from src.scene3d.effects import SceneEffects
from src.scene3d.source import Scene3DSource
from src.scene3d.state3d import VOLUME_AABB, VOLUME_OBB, VOLUME_SPHERE

MANIFEST_COLUMNS_3D = (
    "experimento", "instancias", "lod_on", "lod_seleccion", "volumen", "umbral_px",
    "histeresis_on", "triangulos", "draw_calls", "gpu_ms_media", "fps", "psnr", "ssim",
    "dif_bordes", "cambios_nivel", "frame_cam",
)

E6_INSTANCES = (1000, 10000, 50000)
E7_THRESHOLDS = (1.0, 2.0, 4.0, 8.0)
TRAJECTORY_FRAMES = 30
TRAJECTORY_SEED = 2024


def _row(**kwargs) -> dict:
    row = dict.fromkeys(MANIFEST_COLUMNS_3D, "")
    row.update(kwargs)
    return row


def _settings_with(base: Scene3DSettings, **changes) -> Scene3DSettings:
    return dataclasses.replace(base, **changes)


def _mean_gpu_ms(timer, ctrl, reps: int) -> float:
    """Tiempo medio de GPU de un render con calentamiento y `reps` repeticiones (R30.3)."""
    ctrl.render()  # calentamiento
    samples = []
    for _ in range(reps):
        _, ms = timer.measure(ctrl.render)
        if ms is not None:
            samples.append(ms)
    return float(np.mean(samples)) if samples else 0.0


def _capture_color(ctrl, quad, prog_display) -> np.ndarray:
    """Captura el color del render actual como ndarray H×W×4 uint8."""
    return ctrl.renderer.read_color()


def run_experiments3d(
    ctx,
    out_dir: Path,
    base_settings: Scene3DSettings,
    quick: bool = False,
    instance_counts=E6_INSTANCES,
    frames: int = TRAJECTORY_FRAMES,
) -> Path:
    """Genera E6-E10 en `out_dir` y devuelve la ruta de manifest_3d.csv (R30.1)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reps = 3 if quick else 10
    cams = trajectory(TRAJECTORY_SEED, frames, fov_y_deg=base_settings.fov_deg)
    mid_cam = cams[len(cams) // 2]
    timer = benchmark.GpuTimer(ctx)
    rows: list[dict] = []
    resources = []
    try:
        quad = Quad(ctx)
        resources.append(quad)

        # --- E6: LOD off vs on, varias cantidades de instancias ---
        for n in instance_counts:
            s = _settings_with(base_settings, instances=n)
            source = Scene3DSource(s)
            ctrl = SceneController(ctx, source, s)
            try:
                ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=mid_cam)
                for lod_on in (False, True):
                    ctrl.state3d = dataclasses.replace(ctrl.state3d, lod_on=lod_on)
                    stats = ctrl.render()
                    ms = _mean_gpu_ms(timer, ctrl, reps)
                    fps = 1000.0 / ms if ms > 0 else 0.0
                    rows.append(_row(
                        experimento="E6", instancias=n, lod_on=int(lod_on),
                        triangulos=stats["triangles"], draw_calls=stats["draw_calls"],
                        gpu_ms_media=f"{ms:.3f}", fps=f"{fps:.1f}",
                    ))
            finally:
                ctrl.release()

        # Escena fija (tamaño medio) para E7-E10.
        s = _settings_with(base_settings, instances=min(base_settings.instances, 10000))
        source = Scene3DSource(s)
        ctrl = SceneController(ctx, source, s)
        try:
            ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=mid_cam)

            # Render de máxima calidad (LOD off) para el error visual (R28.4).
            ctrl.state3d = dataclasses.replace(ctrl.state3d, lod_on=False)
            ctrl.render()
            reference = ctrl.renderer.read_color()

            # --- E7: barrido del umbral de tamaño en píxeles vs error y rendimiento ---
            for thr in E7_THRESHOLDS:
                s7 = _settings_with(s, lod_pixel_thresholds=_descending_from(thr, len(s.lod_pixel_thresholds)))
                src7 = Scene3DSource(s7)
                c7 = SceneController(ctx, src7, s7)
                try:
                    c7.state3d = dataclasses.replace(c7.state3d, camera=mid_cam, lod_on=True)
                    stats = c7.render()
                    img = c7.renderer.read_color()
                    ms = _mean_gpu_ms(timer, c7, reps)
                    rows.append(_row(
                        experimento="E7", instancias=s7.instances, lod_on=1, umbral_px=f"{thr:g}",
                        triangulos=stats["triangles"], draw_calls=stats["draw_calls"],
                        gpu_ms_media=f"{ms:.3f}",
                        psnr=f"{metrics.psnr(reference, img):.3f}",
                        ssim=f"{metrics.ssim(reference, img):.4f}",
                        dif_bordes=f"{metrics.edge_diff(reference, img):.5f}",
                    ))
                finally:
                    c7.release()

            # --- E8: esfera/AABB/OBB: ajuste y diferencias de nivel ---
            base_verts = ctrl.level_meshes[0].vertices
            vol_objs = {
                VOLUME_SPHERE: volumes.bounding_sphere(base_verts),
                VOLUME_AABB: volumes.aabb(base_verts),
                VOLUME_OBB: volumes.obb(base_verts),
            }
            for name in (VOLUME_SPHERE, VOLUME_AABB, VOLUME_OBB):
                fit = volumes.fit_ratio(vol_objs[name], base_verts)
                levels = scene.select_levels(
                    ctrl.instances, mid_cam, s.fbo_size[1], s.lod_pixel_thresholds,
                    ctrl.n_levels, by_size=True,
                )
                rows.append(_row(
                    experimento="E8", instancias=s.instances, volumen=name,
                    dif_bordes=f"{fit:.4f}",  # reutiliza la columna para el ajuste
                    cambios_nivel=int(np.sum(levels != 0)),  # nº de instancias no al nivel 0
                ))

            # --- E9: histéresis off vs on: nº de cambios de nivel (popping) ---
            for hyst in (False, True):
                band = s.hysteresis_band if hyst else 0.0
                pop = scene.popping_over_trajectory(
                    ctrl.instances, cams, s.fbo_size[1], s.lod_pixel_thresholds,
                    ctrl.n_levels, hysteresis_band=band,
                )
                rows.append(_row(
                    experimento="E9", instancias=s.instances, histeresis_on=int(hyst),
                    cambios_nivel=pop, frame_cam=frames,
                ))

            # --- E10: Sobel sobre color vs sobre profundidad/normales ---
            effects = SceneEffects(ctx, quad, s.fbo_size)
            try:
                ctrl.state3d = dataclasses.replace(ctrl.state3d, lod_on=True)
                ctrl.render()
                r = ctrl.renderer
                # Sobel sobre el color (magnitud media de bordes en el render final).
                color_edges = float(np.mean(metrics.sobel_magnitude(r.read_color())))
                # Sobel sobre el G-buffer (profundidad/normales): fracción de contorno.
                gbuf = effects.outline(
                    r.color_tex, r.normal_tex, r.depth_tex, use_normal=True, use_depth=True,
                    threshold=0.3, edge_color=(1.0, 1.0, 1.0),
                )
                gbuf_img = gbuf.read()
                gbuf_edge_frac = float((gbuf_img[:, :, :3] > 200).all(axis=2).mean())
                rows.append(_row(
                    experimento="E10", instancias=s.instances, lod_on=1, lod_seleccion="color",
                    dif_bordes=f"{color_edges:.5f}",
                ))
                rows.append(_row(
                    experimento="E10", instancias=s.instances, lod_on=1, lod_seleccion="profundidad+normales",
                    dif_bordes=f"{gbuf_edge_frac:.5f}",
                ))
            finally:
                effects.release()
        finally:
            ctrl.release()

        manifest = out_dir / "manifest_3d.csv"
        with manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS_3D)
            writer.writeheader()
            writer.writerows(rows)
    finally:
        for obj in reversed(resources):
            obj.release()
    print(f"Experimentos 3D guardados en {out_dir} ({len(rows)} filas, manifest_3d.csv)")
    return manifest


def _descending_from(top: float, n: int) -> tuple[float, ...]:
    """Umbrales decrecientes a partir de `top` (p. ej. top=8 → 8, 4, 2, 1)."""
    return tuple(float(top / (2**i)) for i in range(n))


def default_out_dir(now: datetime | None = None, results_dir: Path | None = None) -> Path:
    stamp = (now or datetime.now()).strftime(capture.TIMESTAMP_FORMAT)
    return capture.unique_path(Path(results_dir or capture.RESULTS_DIR) / f"experimentos3d_{stamp}")
