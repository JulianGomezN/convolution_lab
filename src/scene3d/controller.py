"""Coordinación de la etapa 3D: estado, mallas, instancias y render (tarea 26/28/29).

El SceneController une el SceneRenderer (GPU), las mallas por nivel, las instancias de
la escena y el estado 3D (State3D). La App lo usa como puente: en cada cambio de
cámara o de LOD, `render()` selecciona el nivel de cada instancia (CPU, numpy, G10),
agrupa por nivel y dibuja una llamada instanciada por nivel (R25.4), devolviendo la
textura de color (entrada de la etapa de imagen) y las estadísticas (R25.7).

Sin culling (R19): la suma de instancias por nivel es siempre N.
"""

from __future__ import annotations

import numpy as np

from src.config import Scene3DSettings
from src.scene3d import lod, meshes, scene, volumes
from src.scene3d.renderer import SceneRenderer
from src.scene3d.state3d import (
    SELECTION_SIZE,
    VOLUME_AABB,
    VOLUME_OBB,
    VOLUME_SPHERE,
    State3D,
    handle_key3d,
)

# Nº máximo de instancias cuyos volúmenes se dibujan en alambre a la vez (R26.6):
# dibujar los 10k+ saturaría; una submuestra determinista basta para inspeccionar.
_WIRE_MAX_INSTANCES = 400

# Color del alambre según el volumen activo (A): esfera = cian, AABB = verde,
# OBB = magenta. Refuerza la etiqueta de nombre del panel/título para que al ciclar
# con T se note de inmediato qué volumen está activo. Colores brillantes y planos
# (el shader de alambre no ilumina), para que destaquen sobre la geometría (C).
_VOLUME_WIRE_COLOR = {
    VOLUME_SPHERE: (0.0, 1.0, 1.0),  # cian
    VOLUME_AABB: (0.1, 1.0, 0.2),  # verde
    VOLUME_OBB: (1.0, 0.1, 0.9),  # magenta
}


class SceneController:
    def __init__(self, ctx, source, settings: Scene3DSettings):
        self.ctx = ctx
        self.source = source
        self.settings = settings
        self.renderer = SceneRenderer(ctx, settings.fbo_size)
        # Niveles de LOD: malla externa por decimación (R29.3; código 5 si falta el
        # backend, R29.4) o forma procedural por subdivisión/resolución (R23.1).
        mesh_path = getattr(source, "mesh_path", None)
        if mesh_path is not None:
            from src.scene3d import meshio
            from src.scene3d.source import Scene3DOpenError

            try:
                external = meshio.load_mesh(mesh_path)
            except meshio.MeshLoadError as exc:
                # Error de lectura/formato → código 2 (R32.3), como el resto de
                # fallos de apertura. La falta de dependencia (código 5) la propaga
                # decimation_levels sin capturar.
                raise Scene3DOpenError(mesh_path, str(exc)) from None
            self.level_meshes = meshio.decimation_levels(external, n_levels=5)
        else:
            shape = settings.shapes[0]
            self.level_meshes = meshes.levels_for(shape)
        self.n_levels = len(self.level_meshes)
        for i, m in enumerate(self.level_meshes):
            self.renderer.upload_mesh(i, m)
        self.gpu_meshes = [self.renderer.upload_mesh(i, m) for i, m in enumerate(self.level_meshes)]
        # Volúmenes envolventes de la malla base (nivel 0) y sus alambres unidad.
        # Se calculan de los vértices reales de la malla cargada (no se asume icosfera),
        # para que sigan siendo correctos con mallas OBJ arbitrarias del usuario.
        base_verts = self.level_meshes[0].vertices
        self._volumes = {
            VOLUME_SPHERE: volumes.bounding_sphere(base_verts),
            VOLUME_AABB: volumes.aabb(base_verts),
            VOLUME_OBB: volumes.obb(base_verts),
        }
        self._wire_unit = {
            name: volumes.wire_segments(vol) for name, vol in self._volumes.items()
        }
        # Radio de la malla base sin escalar = radio de su esfera envolvente REAL (E).
        # Antes se asumía 1.0 (esfera unidad); tomarlo de la malla hace que el tamaño
        # proyectado sea correcto para cualquier forma (p. ej. el nudo toroidal, o una
        # OBJ futura) y no solo para la icosfera.
        sphere_r = self._volumes[VOLUME_SPHERE].effective_radius()
        base_radius = sphere_r if sphere_r > 0.0 else 1.0
        self.instances = scene.make_instances(
            settings.instances, settings.seed, base_radius=base_radius
        )
        self.state3d = State3D()
        self._prev_levels = np.zeros(self.instances.count, dtype=np.int64)
        self.level_colors = lod.level_colors(self.n_levels)
        # Escala de radio efectivo por volumen (E, R26.5): radio efectivo REAL de cada
        # volumen, relativo a la esfera (la referencia del tamaño de instancia, ya
        # incluida en base_radius). Cambiar de volumen con T cambia este factor y, con
        # él, el tamaño proyectado (px) y el nivel de LOD; nunca descarta objetos (R19).
        self._volume_radius_scale = {
            name: vol.effective_radius() / base_radius for name, vol in self._volumes.items()
        }

    @property
    def color_texture(self):
        return self.renderer.color_tex

    def handle_key(self, key) -> bool:
        """Aplica una tecla 3D. Devuelve True si el estado cambió (hay que re-render)."""
        new = handle_key3d(self.state3d, key)
        if new is self.state3d:
            return False
        self.state3d = new
        return True

    def render(self) -> dict:
        """Renderiza la escena al FBO y devuelve las estadísticas (R25.7)."""
        st = self.state3d
        aspect = self.settings.fbo_size[0] / self.settings.fbo_size[1]
        view = st.camera.view_matrix()
        proj = st.camera.projection(aspect)
        if st.lod_on:
            levels = scene.select_levels(
                self.instances,
                st.camera,
                self.settings.fbo_size[1],
                self.settings.lod_pixel_thresholds,
                self.n_levels,
                by_size=(st.selection == SELECTION_SIZE),
                prev_levels=self._prev_levels if st.hysteresis_on else None,
                hysteresis_band=self.settings.hysteresis_band if st.hysteresis_on else 0.0,
                effective_radius_scale=self._volume_radius_scale.get(st.volume, 1.0),
            )
        else:
            # LOD desactivado: todas las instancias al nivel más fino (0).
            levels = np.zeros(self.instances.count, dtype=np.int64)
        self._prev_levels = levels

        models = self.instances.model_matrices()
        groups = []
        for lvl, idx in enumerate(scene.group_by_level(levels, self.n_levels)):
            if len(idx) == 0:
                continue
            groups.append((self.gpu_meshes[lvl], models[idx], levels[idx]))

        stats = self.renderer.render(
            groups,
            view,
            proj,
            level_view=st.level_view,
            level_colors=self.level_colors,
        )
        # El alambre se dibuja con el toggle manual Z (st.wireframe) o automáticamente
        # tras cambiar de volumen con T (st.wire_flash), para que el cambio se note sin
        # tener que acordarse de Z (B). Ambos son bool; comprobación booleana directa.
        if st.wireframe or st.wire_flash:
            self._draw_wireframes(view, proj)
        self.source.last_stats = stats
        return stats

    def _draw_wireframes(self, view, proj) -> None:
        """Dibuja los volúmenes envolventes de una submuestra de instancias (R26.6).

        El alambre del volumen activo (esfera/AABB/OBB) se calcula sobre la malla base
        una vez y se transforma por instancia (escala + traslación), igual que la
        geometría. Se dibuja una submuestra determinista para no saturar la pantalla.
        """
        unit = self._wire_unit[self.state3d.volume]  # (2E, 3) en espacio de malla base
        n = self.instances.count
        step = max(1, n // _WIRE_MAX_INSTANCES)
        idx = np.arange(0, n, step)
        centers = self.instances.centers[idx]
        scales = self.instances.scales[idx]
        # Transformar los segmentos: p' = centro + escala · p (misma escala uniforme).
        pts = unit[None, :, :] * scales[:, None, None] + centers[:, None, :]
        segments = pts.reshape(-1, 3).astype("f4")
        color = _VOLUME_WIRE_COLOR.get(self.state3d.volume, (1.0, 0.9, 0.2))
        self.renderer.render_wireframe(segments, view, proj, color=color)

    def measure_popping(self, cameras, hysteresis: bool) -> int:
        """Nº total de cambios de nivel al recorrer una trayectoria de cámara (R27.3).

        Simula en CPU (sin GPU) la selección de nivel de cada instancia en cada pose
        de `cameras` y suma los cambios de nivel entre fotogramas consecutivos. Con
        `hysteresis=True` arrastra el nivel previo con la banda (R27.1), lo que reduce
        o iguala el popping frente a `hysteresis=False` (R27.4).
        """
        band = self.settings.hysteresis_band if hysteresis else 0.0
        return scene.popping_over_trajectory(
            self.instances,
            cameras,
            self.settings.fbo_size[1],
            self.settings.lod_pixel_thresholds,
            self.n_levels,
            hysteresis_band=band,
            by_size=(self.state3d.selection == SELECTION_SIZE),
        )

    def stats_label(self) -> str:
        """Resumen de estadísticas para el panel/título (R25.7)."""
        s = self.source.last_stats
        if not s:
            return ""
        per = " ".join(f"L{k}:{v}" for k, v in sorted(s.get("instances_per_level", {}).items()))
        return (
            f"tri: {s.get('triangles', 0)} | draws: {s.get('draw_calls', 0)} | "
            f"inst: {per}"
        )

    def release(self) -> None:
        self.renderer.release()
