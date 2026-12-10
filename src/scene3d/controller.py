"""Coordinación de la etapa 3D: estado, mallas, instancias y render (tarea 26/28/29).

El SceneController une el SceneRenderer (GPU), las mallas por nivel, las instancias de
la escena y el estado 3D (State3D). La App lo usa como puente: en cada cambio de
cámara o de LOD, `render()` selecciona el nivel de cada instancia (CPU, numpy, G10),
agrupa por nivel y dibuja una llamada instanciada por nivel (R25.4), devolviendo la
textura de color (entrada de la etapa de imagen) y las estadísticas (R25.7).

Sin culling (R19): la suma de instancias por nivel es siempre N, salvo con el
Modo_Oclusión "culling" de la Fase 11 (R37), activable con F2 y apagado por defecto.

Selector_de_Modelo (spec carga-modelos-obj, M6, M7, M10): `_build_from_mesh` construye
en CPU niveles, volúmenes, instancias y BVH de un modelo; `_install` libera las mallas
GPU anteriores y sube las nuevas; `load_entry` cambia de modelo en ejecución y, si el
modelo se rechaza o falta el backend de decimación, mantiene el anterior.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import Scene3DSettings
from src.scene3d import bvh, lod, meshes, occlusion, scene, volumes
from src.scene3d.renderer import SceneRenderer
from src.scene3d.state3d import (
    LOD_MODE_BVH_EXACT,
    LOD_MODE_BVH_GROUPS,
    LOD_MODE_INSTANCE,
    LOD_MODE_NAMES,
    SELECTION_SIZE,
    VOLUME_AABB,
    VOLUME_OBB,
    VOLUME_SPHERE,
    OCCLUSION_CULL,
    OCCLUSION_OFF,
    State3D,
    bvh_label,
    handle_key3d,
    occlusion_label,
)

# Plano cercano de la cámara (OrbitCamera.projection, near=0.05): un candidato a menos
# de 2·near del ojo se da por visible sin query (R38.4).
_CAMERA_NEAR = 0.05
# Alambre de los candidatos ocultos por la oclusión (R40.4).
_HIDDEN_WIRE_COLOR = (1.0, 0.15, 0.1)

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


class _MeshRejected(Exception):
    """Uso interno: la malla externa no se pudo leer o no superó el validador."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class LoadOutcome:
    """Resultado de `SceneController.load_entry` (M7.8–M7.10).

    `ok=True`: el modelo `name` quedó cargado con `levels` Niveles_de_LOD en `ms`
    milisegundos. `ok=False`: se mantiene el modelo anterior y `reason` explica en
    español por qué no se cargó (rechazo del validador o falta de backend).
    """

    ok: bool
    name: str
    levels: int | None = None
    ms: float | None = None
    reason: str | None = None

    def message(self) -> str:
        """Texto en español para consola y panel (M7.8, M7.9, M7.10)."""
        if self.ok:
            return (
                f"Modelo cargado: {self.name} | {self.levels} niveles de LOD | "
                f"{self.ms:.1f} ms"
            )
        return f"No se cargó el modelo {self.name}: {self.reason}"


@dataclass
class _ModelBuild:
    """Datos de CPU de un modelo listo para instalar en el Controller (sin GPU)."""

    name: str
    level_meshes: list
    volumes: dict
    wire_unit: dict
    base_radius: float
    instances: object
    volume_radius_scale: dict
    bvh: object
    bvh_volumes: dict
    bvh_build_ms: float


class SceneController:
    def __init__(self, ctx, source, settings: Scene3DSettings):
        self.ctx = ctx
        self.source = source
        self.settings = settings
        self.renderer = SceneRenderer(ctx, settings.fbo_size)
        self.state3d = State3D()
        # Catálogo y posición actual para el panel/título (`k/n`, M7.7). La App lo
        # fija con `set_catalog`; mientras tanto está vacío.
        self.catalog: list = []
        self.catalog_index = 0
        # Niveles de LOD: malla externa validada, normalizada y decimada (M6.3,
        # R29.3; código 5 si falta el backend, R29.4/M10.4) o forma procedural por
        # subdivisión/resolución (R23.1).
        mesh_path = getattr(source, "mesh_path", None)
        if mesh_path is not None:
            from src.scene3d.source import Scene3DOpenError

            try:
                external = self._load_valid_mesh(mesh_path)
            except _MeshRejected as exc:
                # Error de lectura/formato/validación → código 2 (R32.3), como el
                # resto de fallos de apertura. La falta de dependencia (código 5) la
                # propaga decimation_levels sin capturar.
                raise Scene3DOpenError(mesh_path, exc.reason) from None
            build = self._build_from_mesh(external, name=Path(mesh_path).name)
        else:
            shape = settings.shapes[0]
            build = self._build_from_mesh(shape, name=f"procedural ({shape})")
        self._install(build)

    # -- construcción e instalación de un modelo -------------------------

    def _load_valid_mesh(self, path):
        """Lee y valida una malla externa; lanza `_MeshRejected` con el motivo en español."""
        from src.scene3d import meshio
        from src.scene3d.validator import (
            ModelValidationError,
            load_and_validate,
            model_limits_from_settings,
        )

        try:
            return load_and_validate(path, model_limits_from_settings(self.settings))
        except ModelValidationError as exc:
            raise _MeshRejected(exc.reason) from None
        except meshio.MeshLoadError as exc:
            raise _MeshRejected(str(exc)) from None
        except (OSError, ValueError, IndexError) as exc:  # p. ej. PLY ASCII mal formado
            raise _MeshRejected(f"no se pudo leer el modelo: {exc}") from None

    def _build_from_mesh(self, mesh_or_shape, name: str) -> _ModelBuild:
        """Construye en CPU todo lo que depende del modelo, sin tocar `self` ni la GPU.

        `mesh_or_shape` es una `Mesh` externa (ya validada) o el nombre de una forma
        procedural. La malla externa se normaliza (centro del AABB en el origen y radio
        de la esfera envolvente 1, M6.3) antes de decimarla en hasta 5 niveles
        estrictamente decrecientes (M10.1). La forma procedural NO se normaliza: así la
        escena procedural por defecto y los experimentos E6–E11 no cambian (M11.6).

        Después calcula los volúmenes envolventes del nivel 0 y sus alambres, el radio
        base, las instancias (misma semilla y mismo N, M7.4), las escalas de radio por
        volumen y la BVH. Si algo falla (p. ej. falta el backend de decimación), el
        modelo actual sigue intacto porque aquí no se modifica el Controller.
        """
        settings = self.settings
        if isinstance(mesh_or_shape, str):
            level_meshes = list(meshes.levels_for(mesh_or_shape))
        else:
            from src.scene3d import meshio
            from src.scene3d.normalize import normalize_mesh

            level_meshes = meshio.decimation_levels(normalize_mesh(mesh_or_shape), n_levels=5)
        # Volúmenes envolventes de la malla base (nivel 0) y sus alambres unidad.
        # Se calculan de los vértices reales de la malla cargada (no se asume icosfera),
        # para que sigan siendo correctos con mallas OBJ arbitrarias del usuario.
        base_verts = level_meshes[0].vertices
        vols = {
            VOLUME_SPHERE: volumes.bounding_sphere(base_verts),
            VOLUME_AABB: volumes.aabb(base_verts),
            VOLUME_OBB: volumes.obb(base_verts),
        }
        wire_unit = {name_: volumes.wire_segments(vol) for name_, vol in vols.items()}
        # Radio de la malla base sin escalar = radio de su esfera envolvente REAL (E),
        # para que el tamaño proyectado sea correcto para cualquier forma.
        sphere_r = vols[VOLUME_SPHERE].effective_radius()
        base_radius = sphere_r if sphere_r > 0.0 else 1.0
        instances = scene.make_instances(
            settings.instances, settings.seed, base_radius=base_radius, extent=settings.extent
        )
        # Escala de radio efectivo por volumen (E, R26.5): radio efectivo REAL de cada
        # volumen, relativo a la esfera (la referencia del tamaño de instancia, ya
        # incluida en base_radius). Cambiar de volumen con T cambia este factor y, con
        # él, el tamaño proyectado (px) y el nivel de LOD; nunca descarta objetos (R19).
        radius_scale = {name_: vol.effective_radius() / base_radius for name_, vol in vols.items()}
        # BVH sobre las instancias (Fase 10, R33) con los tres volúmenes por nodo. Solo
        # decide el nivel de detalle y se visualiza; nunca descarta (G17).
        t0 = time.perf_counter()
        tree, tree_volumes = bvh.build_for_instances(
            instances,
            vols,
            leaf_size=settings.bvh_leaf_size,
            bins=settings.bvh_sah_bins,
        )
        build_ms = (time.perf_counter() - t0) * 1000.0
        return _ModelBuild(
            name=name,
            level_meshes=level_meshes,
            volumes=vols,
            wire_unit=wire_unit,
            base_radius=base_radius,
            instances=instances,
            volume_radius_scale=radius_scale,
            bvh=tree,
            bvh_volumes=tree_volumes,
            bvh_build_ms=build_ms,
        )

    def _install(self, build: _ModelBuild) -> None:
        """Libera las mallas GPU anteriores, sube los niveles nuevos y adopta el modelo.

        Cada nivel se sube una sola vez (corrige el doble upload previo) y, tras
        `release_meshes`, el nº de mallas GPU vivas es el nº de niveles (M7.5). Se
        conserva `state3d` (cámara, LOD, vista, volumen, histéresis, selección, modo,
        alambres), acotando `bvh_depth` a la profundidad del árbol nuevo (M7.6), y se
        reinician los niveles previos de la histéresis (M7.4).
        """
        self.renderer.release_meshes()
        self.model_name = build.name
        self.level_meshes = build.level_meshes
        self.n_levels = len(self.level_meshes)
        self.gpu_meshes = [self.renderer.upload_mesh(i, m) for i, m in enumerate(self.level_meshes)]
        self._volumes = build.volumes
        self._wire_unit = build.wire_unit
        self.base_radius = build.base_radius
        self.instances = build.instances
        self._volume_radius_scale = build.volume_radius_scale
        self.bvh = build.bvh
        self.bvh_volumes = build.bvh_volumes
        self.bvh_build_ms = build.bvh_build_ms
        self.bvh_summary = bvh.describe(self.bvh)
        self.level_colors = lod.level_colors(self.n_levels)
        self._prev_levels = np.zeros(self.instances.count, dtype=np.int64)
        self._last_nodes_visited: int | None = None
        self._last_hidden_nodes = np.zeros(0, dtype=np.int64)
        if self.state3d.bvh_depth > self.bvh.max_depth:
            self.state3d = dataclasses.replace(self.state3d, bvh_depth=self.bvh.max_depth)

    # -- Selector_de_Modelo ------------------------------------------------

    def set_catalog(self, catalog, index: int) -> None:
        """Fija el Catálogo_de_Modelos y la posición actual (M7.7, M7.11)."""
        self.catalog = list(catalog)
        self.catalog_index = int(index)

    def catalog_position(self) -> tuple[int, int] | None:
        """Posición `(k, n)` 1-based en el catálogo, o None si no hay catálogo (M7.7)."""
        if not self.catalog:
            return None
        return self.catalog_index + 1, len(self.catalog)

    @property
    def base_triangles(self) -> int:
        """Nº de triángulos del nivel 0 del modelo actual (M7.7)."""
        return int(self.level_meshes[0].triangle_count)

    def load_entry(self, entry, index: int | None = None, catalog=None) -> LoadOutcome:
        """Carga una entrada del Catálogo_de_Modelos en ejecución (M7.4–M7.10).

        Si se pasan `catalog` y/o `index`, se adoptan como catálogo y posición actual
        tanto si la carga tiene éxito como si se rechaza (M7.9: la posición avanza a
        la entrada rechazada). Si la malla no supera el Validador_de_Modelos o falta el
        Backend_de_Decimación, se mantiene el modelo anterior y se devuelve el motivo
        en español sin lanzar excepciones (M7.9, M7.10). Si va bien, se reconstruye y
        resube todo y se devuelve el nombre, el nº de niveles y el tiempo en ms (M7.8).
        """
        from src.scene3d import meshio

        if catalog is not None:
            self.catalog = list(catalog)
        if index is not None:
            self.catalog_index = int(index)
        t0 = time.perf_counter()
        try:
            if entry.path is None:
                shape = entry.shape or self.settings.shapes[0]
                build = self._build_from_mesh(shape, name=entry.name)
            else:
                mesh = self._load_valid_mesh(entry.path)
                build = self._build_from_mesh(mesh, name=entry.name)
        except _MeshRejected as exc:
            return LoadOutcome(ok=False, name=entry.name, reason=exc.reason)
        except meshio.Missing3DDependencyError as exc:
            reason = str(exc)
            if "requirements-3d.txt" not in reason:
                reason += f"; instala con: {meshio.INSTALL_HINT}"
            return LoadOutcome(ok=False, name=entry.name, reason=reason)
        except ValueError as exc:  # p. ej. forma procedural desconocida
            return LoadOutcome(ok=False, name=entry.name, reason=str(exc))
        self._install(build)
        self.source.last_stats = {}
        ms = (time.perf_counter() - t0) * 1000.0
        return LoadOutcome(ok=True, name=entry.name, levels=self.n_levels, ms=ms)

    def step_model(self, step: int, models_dir=None, imported_dir=None) -> LoadOutcome:
        """Teclas A (`step=-1`) / D (`step=+1`): relee el catálogo del disco y carga
        la entrada anterior/siguiente (M7.1–M7.3, S12).

        Los modelos importados mientras la app corre aparecen en el catálogo nuevo.
        Nunca lanza por un modelo inválido: `load_entry` devuelve el motivo (M7.9).
        """
        from src.scene3d import catalog as _catalog

        kwargs = {"shapes": self.settings.shapes}
        if models_dir is not None:
            kwargs["models_dir"] = models_dir
        if imported_dir is not None:
            kwargs["imported_dir"] = imported_dir
        fresh = _catalog.build_catalog(**kwargs)
        catalog, index = _catalog.step_catalog(self.catalog, self.catalog_index, fresh, step)
        return self.load_entry(catalog[index], index, catalog)

    @property
    def color_texture(self):
        return self.renderer.color_tex

    def handle_key(self, key) -> bool:
        """Aplica una tecla 3D. Devuelve True si el estado cambió (hay que re-render)."""
        new = handle_key3d(self.state3d, key)
        if new is self.state3d:
            return False
        # La profundidad del alambre de la BVH (Q/E) se acota a la del árbol (R35.2).
        if new.bvh_depth > self.bvh.max_depth:
            if self.state3d.bvh_depth == self.bvh.max_depth and new.bvh_depth > self.state3d.bvh_depth:
                return False  # E en la profundidad máxima: sin cambios
            new = dataclasses.replace(new, bvh_depth=self.bvh.max_depth)
        self.state3d = new
        return True

    def select_levels(self, st: State3D | None = None) -> tuple[np.ndarray, int | None]:
        """Nivel de cada instancia según el modo de LOD activo (R25, R34).

        Devuelve (levels (N,), nodos visitados o None si el modo no usa la BVH). Los
        tres modos asignan un nivel a TODAS las instancias (G17, R19).
        """
        st = st or self.state3d
        if not st.lod_on:
            # LOD desactivado: todas las instancias al nivel más fino (0).
            return np.zeros(self.instances.count, dtype=np.int64), None
        kwargs = dict(
            by_size=(st.selection == SELECTION_SIZE),
            prev_levels=self._prev_levels if st.hysteresis_on else None,
            hysteresis_band=self.settings.hysteresis_band if st.hysteresis_on else 0.0,
            effective_radius_scale=self._volume_radius_scale.get(st.volume, 1.0),
        )
        h = self.settings.fbo_size[1]
        thr = self.settings.lod_pixel_thresholds
        if st.lod_mode == LOD_MODE_BVH_EXACT:
            return bvh.select_levels_exact(
                self.bvh, self.instances, st.camera, h, thr, self.n_levels, **kwargs
            )
        if st.lod_mode == LOD_MODE_BVH_GROUPS:
            levels, cut = bvh.select_levels_groups(
                self.bvh,
                self.bvh_volumes[st.volume],
                self.instances,
                st.camera,
                h,
                thr,
                self.n_levels,
                self.settings.bvh_group_px,
                **kwargs,
            )
            # Un corte de C nodos en un árbol binario exige bajar por C-1 internos:
            # se visitan 2C-1 nodos.
            return levels, int(2 * len(cut) - 1)
        return scene.select_levels(self.instances, st.camera, h, thr, self.n_levels, **kwargs), None

    def render(self) -> dict:
        """Renderiza la escena al FBO y devuelve las estadísticas (R25.7)."""
        st = self.state3d
        aspect = self.settings.fbo_size[0] / self.settings.fbo_size[1]
        view = st.camera.view_matrix()
        proj = st.camera.projection(aspect)
        t0 = time.perf_counter()
        levels, visited = self.select_levels(st)
        cpu_ms = (time.perf_counter() - t0) * 1000.0
        self._prev_levels = levels
        self._last_nodes_visited = visited

        models = self.instances.model_matrices()
        self._last_hidden_nodes = np.zeros(0, dtype=np.int64)
        if st.occlusion_mode == OCCLUSION_OFF:
            # Camino de siempre (R37.2): sin queries, se dibujan las N instancias.
            stats = self.renderer.render(
                self._level_groups(levels, models),
                view,
                proj,
                level_view=st.level_view,
                level_colors=self.level_colors,
            )
        else:
            stats = self._render_with_occlusion(st, levels, models, view, proj)
        # El alambre se dibuja con el toggle manual Z (st.wireframe) o automáticamente
        # tras cambiar de volumen con T (st.wire_flash), para que el cambio se note sin
        # tener que acordarse de Z (B). Ambos son bool; comprobación booleana directa.
        if st.wireframe or st.wire_flash:
            self._draw_wireframes(view, proj)
        if st.bvh_wire:
            self._draw_bvh_wire(view, proj)
            if st.occlusion_mode != OCCLUSION_OFF:
                # Candidatos ocultos en rojo, sobre el alambre de la BVH (R40.4).
                segs, nodes = self.hidden_wire_segments()
                if len(nodes):
                    self.renderer.render_wireframe(segs, view, proj, color=_HIDDEN_WIRE_COLOR)
        stats["lod_mode"] = st.lod_mode if st.lod_on else "off"
        stats["nodes_visited"] = visited
        stats["cpu_ms_seleccion"] = cpu_ms
        self.source.last_stats = stats
        return stats

    def _level_groups(self, levels: np.ndarray, models: np.ndarray, mask: np.ndarray | None = None):
        """Grupos (malla del nivel, modelos, niveles) por nivel, opcionalmente filtrados."""
        groups = []
        for lvl, idx in enumerate(scene.group_by_level(levels, self.n_levels)):
            if mask is not None:
                idx = idx[mask[idx]]
            if len(idx) == 0:
                continue
            groups.append((self.gpu_meshes[lvl], models[idx], levels[idx]))
        return groups

    def _render_with_occlusion(self, st: State3D, levels, models, view, proj) -> dict:
        """Render en dos fases con occlusion queries (Fase 11, R37–R40).

        1. Se dibujan las instancias de los Ocluidores (nodos del corte de la BVH más
           cercanos), con los niveles de LOD ya calculados para las N (R37.5).
        2. Se consultan en un lote las AABB de los Candidatos no forzados contra ese
           z-buffer, sin escribir color ni profundidad (una sola espera a la GPU).
        3. Se dibujan los Candidatos: solo los visibles en "culling" (R37.1); todos en
           "medir" (R40.2), que solo cuenta lo que se descartaría.
        """
        s = self.settings
        t0 = time.perf_counter()
        plan = occlusion.plan_occlusion(
            self.bvh, st.camera.eye(), s.occlusion_bvh_depth, s.occlusion_occluder_frac,
            near=_CAMERA_NEAR,
        )
        plan_ms = (time.perf_counter() - t0) * 1000.0

        self.renderer.begin_frame(view, proj, level_view=st.level_view)
        occ_mask = occlusion.visible_instance_mask(self.bvh, plan.occluders)
        first = self.renderer.draw_groups(
            self._level_groups(levels, models, occ_mask),
            level_view=st.level_view, level_colors=self.level_colors,
        )

        t1 = time.perf_counter()
        queried = plan.queried
        samples = self.renderer.query_boxes(self.bvh.bmin[queried], self.bvh.bmax[queried], view, proj)
        query_ms = (time.perf_counter() - t1) * 1000.0
        hidden = queried[samples <= s.occlusion_min_samples]
        hidden_mask = occlusion.visible_instance_mask(self.bvh, hidden)
        cand_mask = occlusion.visible_instance_mask(self.bvh, plan.candidates)
        if st.occlusion_mode == OCCLUSION_CULL:
            rest_mask = cand_mask & ~hidden_mask
        else:  # medir: se dibuja todo
            rest_mask = cand_mask
        second = self.renderer.draw_groups(
            self._level_groups(levels, models, rest_mask),
            level_view=st.level_view, level_colors=self.level_colors,
        )

        per_level = dict(first["instances_per_level"])
        for lvl, k in second["instances_per_level"].items():
            per_level[lvl] = per_level.get(lvl, 0) + k
        self._last_hidden_nodes = hidden
        return {
            "triangles": first["triangles"] + second["triangles"],
            "draw_calls": first["draw_calls"] + second["draw_calls"],
            "instances_per_level": per_level,
            "instances_total": first["instances_total"] + second["instances_total"],
            "instances_culled": int(hidden_mask.sum()),
            "occlusion_mode": st.occlusion_mode,
            "nodes_queried": int(len(queried)),
            "nodes_culled": int(len(hidden)),
            "nodes_occluders": int(len(plan.occluders)),
            "cpu_ms_oclusion": plan_ms + query_ms,
        }

    def occlusion_label(self) -> str:
        """Fila del panel de la oclusión (R40.3)."""
        return occlusion_label(self.state3d, self.source.last_stats)

    def hidden_wire_segments(self):
        """Segmentos del alambre de los candidatos ocultos del último fotograma (R40.4)."""
        nodes = np.asarray(self._last_hidden_nodes, dtype=np.int64)[: bvh.WIRE_MAX_NODES]
        return bvh.wire_segments_for_nodes(self.bvh_volumes[VOLUME_AABB], nodes), nodes

    def bvh_wire_segments(self, st: State3D | None = None):
        """Segmentos del alambre de la BVH a la profundidad elegida (R35.2).

        Devuelve (segmentos (2E, 3) float32, nodos dibujados).
        """
        st = st or self.state3d
        depth = min(max(st.bvh_depth, 0), self.bvh.max_depth)
        return bvh.wire_segments_at_depth(self.bvh, self.bvh_volumes[st.volume], depth)

    def _draw_bvh_wire(self, view, proj) -> None:
        """Dibuja los nodos de la BVH de la profundidad elegida con el volumen activo."""
        segments, nodes = self.bvh_wire_segments()
        if len(nodes) == 0:
            return
        base = np.asarray(_VOLUME_WIRE_COLOR.get(self.state3d.volume, (1.0, 0.9, 0.2)))
        # Atenuado con la profundidad: la raíz a color pleno, las hojas a ~40 %.
        depth = min(self.state3d.bvh_depth, self.bvh.max_depth)
        fade = 1.0 - 0.6 * depth / max(1, self.bvh.max_depth)
        color = tuple(float(c) for c in base * fade)
        self.renderer.render_wireframe(segments, view, proj, color=color)

    def bvh_label(self) -> str:
        """Fila del panel con modo, profundidad y nodos visitados de la BVH (R35.3)."""
        return bvh_label(self.state3d, self.bvh.max_depth, self._last_nodes_visited)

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
        label = (
            f"tri: {s.get('triangles', 0)} | draws: {s.get('draw_calls', 0)} | "
            f"inst: {per}"
        )
        mode = s.get("lod_mode")
        if mode in LOD_MODE_NAMES and mode != LOD_MODE_INSTANCE:
            label += f" | {LOD_MODE_NAMES[mode]}: {s.get('nodes_visited')} nodos"
        if "instances_culled" in s:
            label += f" | ocultas: {s['instances_culled']}"
        return label

    def release(self) -> None:
        self.renderer.release()
