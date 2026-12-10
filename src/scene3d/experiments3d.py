"""Experimentos E6-E12 de la etapa 3D (tareas 38, 53 y 61; R30, R36, R41).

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
- E11: BVH sobre las instancias (Fase 10): modos de LOD por instancia, BVH exacto y
     BVH por grupos (tiempo de CPU, nodos visitados, triángulos, PSNR/SSIM, popping) y
     construcción por tipo de volumen (tiempo, profundidad, nodos, solapamiento) (R36).
- E12: occlusion culling apagado frente a activo (Fase 11): escena normal y densa,
     instancias dibujadas, nodos consultados/ocultos, GPU/CPU ms, PSNR/SSIM (R41).
     E6–E11 se ejecutan siempre con la oclusión apagada (R37.4).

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
from src.scene3d import bvh, metrics, scene, volumes
from src.scene3d.camera import trajectory
from src.scene3d.controller import SceneController
from src.scene3d.effects import SceneEffects
from src.scene3d.source import Scene3DSource
from src.scene3d.state3d import (
    LOD_MODE_BVH_EXACT,
    LOD_MODE_BVH_GROUPS,
    LOD_MODE_INSTANCE,
    VOLUME_AABB,
    VOLUME_OBB,
    VOLUME_SPHERE,
)

MANIFEST_COLUMNS_3D = (
    "experimento", "instancias", "lod_on", "lod_seleccion", "volumen", "umbral_px",
    "histeresis_on", "triangulos", "draw_calls", "gpu_ms_media", "fps", "psnr", "ssim",
    "dif_bordes", "cambios_nivel", "frame_cam",
    # E11 (Fase 10, R36.3): añadidas al final, sin tocar las de E6–E10.
    "lod_modo", "cpu_ms_seleccion", "nodos_visitados", "bvh_build_ms", "bvh_profundidad",
    "bvh_nodos", "bvh_solapamiento",
    # E12 (Fase 11, R41.3): añadidas al final, sin tocar las de E6–E11.
    "oclusion_modo", "escena", "instancias_dibujadas", "nodos_consultados", "nodos_ocultos",
    "ocluidores_frac", "cpu_ms_oclusion",
)

E12_DENSE_EXTENT = 8.0  # escena densa de E12 (R41.1); la app y E6–E11 usan 20
E12_OCCLUDER_FRACS = (0.1, 0.25, 0.5)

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
    """Genera E6-E12 en `out_dir` y devuelve la ruta de manifest_3d.csv (R30.1, R36.1, R41.1)."""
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

        # --- E11: BVH frente a fuerza bruta (Fase 10, R36) ---
        rows.extend(_run_e11(ctx, base_settings, instance_counts, cams, mid_cam))

        # --- E12: occlusion culling apagado frente a activo (Fase 11, R41) ---
        rows.extend(_run_e12(ctx, base_settings, instance_counts, cams, mid_cam, timer, reps))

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


def _run_e11(ctx, base_settings: Scene3DSettings, instance_counts, cams, mid_cam) -> list[dict]:
    """E11: modos de LOD (instancia / BVH exacto / BVH grupos) y tipos de volumen (R36).

    Por cada cantidad de instancias:
    - Filas `lod_modo` ∈ {instancia, bvh_exacto, bvh_grupos}: tiempo medio de CPU de
      la selección y nodos visitados (media sobre la trayectoria), triángulos y
      PSNR/SSIM frente al render de máximo detalle en la pose central, y cambios de
      nivel (popping) a lo largo de la trayectoria. El modo por grupos depende del
      volumen activo, así que tiene una fila por volumen.
    - Filas `lod_modo` = "construccion" por volumen: tiempo de construcción (SAH +
      volúmenes de ese tipo), profundidad, nodos y solapamiento de la BVH.

    Todo salvo las columnas de tiempo es determinista (R36.4).
    """
    import time

    rows: list[dict] = []
    modes = (
        (LOD_MODE_INSTANCE, VOLUME_SPHERE),
        (LOD_MODE_BVH_EXACT, VOLUME_SPHERE),
        (LOD_MODE_BVH_GROUPS, VOLUME_SPHERE),
        (LOD_MODE_BVH_GROUPS, VOLUME_AABB),
        (LOD_MODE_BVH_GROUPS, VOLUME_OBB),
    )
    for n in instance_counts:
        s = _settings_with(base_settings, instances=n)
        ctrl = SceneController(ctx, Scene3DSource(s), s)
        try:
            # Construcción por volumen: SAH (común) + volúmenes de nodo de ese tipo.
            inst_aabb = volumes.instance_volumes(
                ctrl._volumes[VOLUME_AABB], ctrl.instances.centers, ctrl.instances.scales
            )
            t0 = time.perf_counter()
            tree = bvh.build_sah(
                ctrl.instances.centers, inst_aabb, radii=ctrl.instances.radii(),
                leaf_size=s.bvh_leaf_size, bins=s.bvh_sah_bins,
            )
            sah_ms = (time.perf_counter() - t0) * 1000.0
            stats = bvh.bvh_stats(tree, ctrl.bvh_volumes)
            for name in (VOLUME_SPHERE, VOLUME_AABB, VOLUME_OBB):
                inst = volumes.instance_volumes(
                    ctrl._volumes[name], ctrl.instances.centers, ctrl.instances.scales
                )
                t0 = time.perf_counter()
                bvh.node_volumes(tree, inst, name)
                vol_ms = (time.perf_counter() - t0) * 1000.0
                rows.append(_row(
                    experimento="E11", instancias=n, lod_modo="construccion", volumen=name,
                    bvh_build_ms=f"{sah_ms + vol_ms:.2f}",
                    bvh_profundidad=stats["profundidad_max"], bvh_nodos=stats["nodos"],
                    bvh_solapamiento=f"{stats[f'solapamiento_{name}']:.4f}",
                ))

            # Referencia de máximo detalle en la pose central (R28.4).
            ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=mid_cam, lod_on=False)
            ctrl.render()
            reference = ctrl.renderer.read_color()

            for mode, vol in modes:
                st = dataclasses.replace(
                    ctrl.state3d, lod_on=True, lod_mode=mode, volume=vol, hysteresis_on=False
                )
                times, visited, prev, changes = [], [], None, 0
                for cam in cams:
                    st_cam = dataclasses.replace(st, camera=cam)
                    t0 = time.perf_counter()
                    levels, vis = ctrl.select_levels(st_cam)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    visited.append(0 if vis is None else vis)
                    if prev is not None:
                        changes += int(np.sum(levels != prev))
                    prev = levels
                ctrl.state3d = dataclasses.replace(st, camera=mid_cam)
                r = ctrl.render()
                img = ctrl.renderer.read_color()
                rows.append(_row(
                    experimento="E11", instancias=n, lod_on=1, lod_seleccion="tamaño",
                    volumen=vol, lod_modo=mode,
                    triangulos=r["triangles"], draw_calls=r["draw_calls"],
                    psnr=f"{metrics.psnr(reference, img):.3f}",
                    ssim=f"{metrics.ssim(reference, img):.4f}",
                    cambios_nivel=changes, frame_cam=len(cams),
                    cpu_ms_seleccion=f"{float(np.mean(times)):.3f}",
                    nodos_visitados=f"{float(np.mean(visited)):.1f}" if mode != LOD_MODE_INSTANCE else "",
                    bvh_nodos=ctrl.bvh.n_nodes, bvh_profundidad=ctrl.bvh.max_depth,
                ))
        finally:
            ctrl.release()
    return rows


def _run_e12(ctx, base_settings: Scene3DSettings, instance_counts, cams, mid_cam, timer, reps) -> list[dict]:
    """E12: occlusion culling apagado frente a "culling" (Fase 11, R41).

    Escenas: la normal (`extent` 20) con cada cantidad de instancias y, con 10.000
    (o la mayor cantidad si 10.000 no está en `instance_counts`), también la densa
    (mismos objetos, `extent` 8). Por escena, en la pose central: una fila "apagado"
    (referencia) y filas "culling" con la fracción de ocluidores por defecto; en la
    cantidad de la escena densa, un barrido de `occlusion_occluder_frac`. Cada fila
    registra triángulos, instancias dibujadas, nodos consultados/ocultos, tiempo de
    GPU (calentamiento + repeticiones), PSNR/SSIM frente a "apagado" y el tiempo
    medio de CPU de la oclusión a lo largo de la trayectoria (planificación + queries).
    Todo salvo las columnas de tiempo es determinista (R41.4).
    """
    from src.scene3d.state3d import OCCLUSION_CULL, OCCLUSION_OFF

    counts = tuple(instance_counts)
    dense_n = 10000 if 10000 in counts else max(counts)
    scenes = [("normal", n, base_settings.extent) for n in counts]
    scenes.append(("densa", dense_n, E12_DENSE_EXTENT))
    rows: list[dict] = []
    for scene_name, n, extent in scenes:
        s = _settings_with(base_settings, instances=n, extent=extent)
        ctrl = SceneController(ctx, Scene3DSource(s), s)
        try:
            ctrl.state3d = dataclasses.replace(
                ctrl.state3d, camera=mid_cam, lod_on=True, occlusion_mode=OCCLUSION_OFF
            )
            ref_stats = ctrl.render()
            reference = ctrl.renderer.read_color()
            ms = _mean_gpu_ms(timer, ctrl, reps)
            rows.append(_row(
                experimento="E12", instancias=n, lod_on=1, escena=scene_name,
                oclusion_modo=OCCLUSION_OFF, triangulos=ref_stats["triangles"],
                draw_calls=ref_stats["draw_calls"], instancias_dibujadas=ref_stats["instances_total"],
                gpu_ms_media=f"{ms:.3f}", frame_cam=1,
            ))
            fracs = E12_OCCLUDER_FRACS if n == dense_n else (base_settings.occlusion_occluder_frac,)
            for frac in fracs:
                ctrl.settings = _settings_with(s, occlusion_occluder_frac=frac)
                ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=mid_cam, occlusion_mode=OCCLUSION_CULL)
                st = ctrl.render()
                img = ctrl.renderer.read_color()
                ms = _mean_gpu_ms(timer, ctrl, reps)
                occ_ms = []
                for cam in cams:
                    ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=cam)
                    occ_ms.append(ctrl.render()["cpu_ms_oclusion"])
                ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=mid_cam)
                rows.append(_row(
                    experimento="E12", instancias=n, lod_on=1, escena=scene_name,
                    oclusion_modo=OCCLUSION_CULL, ocluidores_frac=f"{frac:g}",
                    triangulos=st["triangles"], draw_calls=st["draw_calls"],
                    instancias_dibujadas=st["instances_total"],
                    nodos_consultados=st["nodes_queried"], nodos_ocultos=st["nodes_culled"],
                    gpu_ms_media=f"{ms:.3f}",
                    psnr=f"{metrics.psnr(reference, img):.3f}",
                    ssim=f"{metrics.ssim(reference, img):.4f}",
                    cpu_ms_oclusion=f"{float(np.mean(occ_ms)):.3f}", frame_cam=len(cams),
                ))
        finally:
            ctrl.release()
    return rows


def _descending_from(top: float, n: int) -> tuple[float, ...]:
    """Umbrales decrecientes a partir de `top` (p. ej. top=8 → 8, 4, 2, 1)."""
    return tuple(float(top / (2**i)) for i in range(n))


def default_out_dir(now: datetime | None = None, results_dir: Path | None = None) -> Path:
    stamp = (now or datetime.now()).strftime(capture.TIMESTAMP_FORMAT)
    return capture.unique_path(Path(results_dir or capture.RESULTS_DIR) / f"experimentos3d_{stamp}")
