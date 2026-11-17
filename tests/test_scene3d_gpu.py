"""Render de la escena 3D en GPU (tareas 25, 28, 29; R22, R23, R19, R25).

Se saltan sin contexto OpenGL 3.3 (fixture `ctx` de conftest.py).
"""

import numpy as np
import pytest

from src.config import Scene3DSettings
from src.scene3d import meshes, renderer as rnd, scene
from src.scene3d.camera import OrbitCamera
from src.scene3d.controller import SceneController
from src.scene3d.source import Scene3DSource


@pytest.fixture
def small_settings():
    # FBO pequeño y pocas instancias para que los tests de GPU sean rápidos.
    return Scene3DSettings(
        fbo_size=(64, 48),
        fov_deg=45.0,
        instances=200,
        seed=7,
        lod_pixel_thresholds=(40.0, 20.0, 10.0, 5.0),
        hysteresis_band=4.0,
        shapes=("icosfera",),
    )


def test_renderer_fbo_size_and_nonempty(ctx):
    renderer = rnd.SceneRenderer(ctx, (64, 48))
    try:
        gm = renderer.upload_mesh(0, meshes.icosphere(1))
        inst = np.eye(4, dtype="f4")[None]  # una instancia en el origen (escala 1)
        models = inst
        levels = np.array([0])
        cam = OrbitCamera(distance=5.0)
        stats = renderer.render(
            [(gm, models, levels)],
            cam.view_matrix(),
            cam.projection(64 / 48),
        )
        color = renderer.read_color()
        assert color.shape == (48, 64, 4)
        # La esfera en el centro deja píxeles no de fondo.
        assert stats["draw_calls"] == 1
        assert stats["triangles"] == gm.triangle_count
        # Algo se dibujó (no todo es el color de fondo).
        assert not np.all(color[:, :, :3] == color[0, 0, :3])
    finally:
        renderer.release()


def test_cull_face_state_is_fixed(ctx):
    # R19.2: el estado de caras traseras es fijo y documentado (desactivado); sin culling.
    # El renderer no activa GL_CULL_FACE: se dibujan las dos caras de cada triángulo,
    # así que el conteo de triángulos refleja solo el LOD, nunca un descarte (R19.4).
    assert rnd.CULL_FACE_ENABLED is False
    renderer = rnd.SceneRenderer(ctx, (32, 32))
    try:
        gm = renderer.upload_mesh(0, meshes.icosphere(0))
        cam = OrbitCamera(distance=5.0)
        stats = renderer.render(
            [(gm, np.eye(4, dtype="f4")[None], np.array([0]))],
            cam.view_matrix(),
            cam.projection(1.0),
        )
        # Todas las instancias del grupo se dibujan (sin descarte).
        assert stats["instances_total"] == 1
    finally:
        renderer.release()


def test_controller_instances_per_level_sum_to_n(ctx, small_settings):
    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    try:
        stats = ctrl.render()
        # R19.4: la suma de instancias por nivel es N (nunca se descarta).
        assert stats["instances_total"] == small_settings.instances
        # R25.4: una llamada de dibujo por nivel usado.
        assert stats["draw_calls"] == len(stats["instances_per_level"])
        assert stats["draw_calls"] >= 1
    finally:
        ctrl.release()


def test_controller_lod_off_uses_finest_level(ctx, small_settings):
    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    try:
        import dataclasses

        # LOD on.
        on = ctrl.render()
        # LOD off: todas al nivel 0 (más fino) → más triángulos o igual.
        ctrl.state3d = dataclasses.replace(ctrl.state3d, lod_on=False)
        off = ctrl.render()
        assert off["instances_per_level"].get(0, 0) == small_settings.instances
        assert off["triangles"] >= on["triangles"]
    finally:
        ctrl.release()


def test_controller_color_texture_is_input_size(ctx, small_settings):
    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    try:
        ctrl.render()
        assert tuple(ctrl.color_texture.size) == small_settings.fbo_size
        assert ctrl.color_texture.dtype == "f1"  # RGBA8, entrada del Processor
    finally:
        ctrl.release()


def test_group_by_level_covers_all_instances():
    levels = np.array([0, 1, 1, 2, 0, 3])
    groups = scene.group_by_level(levels, 4)
    covered = np.concatenate(groups)
    assert sorted(covered.tolist()) == list(range(len(levels)))


def test_renderer_wireframe_draws(ctx):
    # R26.6: dibujar segmentos de línea no lanza y modifica el color del FBO.
    from src.scene3d import volumes

    renderer = rnd.SceneRenderer(ctx, (64, 64))
    try:
        cam = OrbitCamera(distance=5.0)
        gm = renderer.upload_mesh(0, meshes.icosphere(1))
        renderer.render([(gm, np.eye(4, dtype="f4")[None], np.array([0]))], cam.view_matrix(), cam.projection(1.0))
        before = renderer.read_color()
        box = volumes.aabb(meshes.icosphere(1).vertices)
        segs = volumes.box_wire(box)
        renderer.render_wireframe(segs, cam.view_matrix(), cam.projection(1.0), color=(1.0, 0.0, 0.0))
        after = renderer.read_color()
        # El alambre rojo cambia algunos píxeles.
        assert not np.array_equal(before, after)
    finally:
        renderer.release()


def test_controller_wireframe_toggle_renders(ctx, small_settings):
    import dataclasses

    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    try:
        ctrl.render()
        no_wire = ctrl.renderer.read_color()
        ctrl.state3d = dataclasses.replace(ctrl.state3d, wireframe=True)
        ctrl.render()
        with_wire = ctrl.renderer.read_color()
        # Con el wireframe activo cambia la imagen (se dibujan los volúmenes).
        assert not np.array_equal(no_wire, with_wire)
    finally:
        ctrl.release()


@pytest.fixture
def knot_settings():
    # Nudo toroidal: esfera, AABB y OBB tienen radios efectivos claramente distintos.
    return Scene3DSettings(
        fbo_size=(64, 48),
        fov_deg=45.0,
        instances=200,
        seed=7,
        lod_pixel_thresholds=(40.0, 20.0, 10.0, 5.0),
        hysteresis_band=4.0,
        shapes=("nudo_toroidal",),
    )


def test_controller_effective_radius_scale_is_real_per_volume(ctx, knot_settings):
    # E: el radio efectivo por volumen sale de la malla real (no forzado a 1.0) y los
    # tres difieren de verdad para una forma alargada.
    from src.scene3d import controller as ctrl_mod

    source = Scene3DSource(knot_settings)
    ctrl = SceneController(ctx, source, knot_settings)
    try:
        scales = ctrl._volume_radius_scale
        assert abs(scales[ctrl_mod.VOLUME_SPHERE] - 1.0) < 1e-6  # esfera = referencia
        assert scales[ctrl_mod.VOLUME_AABB] > 1.05  # AABB más grande que la esfera
        assert scales[ctrl_mod.VOLUME_OBB] > 1.05
    finally:
        ctrl.release()


def test_controller_volume_change_shifts_lod_without_culling(ctx, knot_settings):
    # E: cambiar de volumen con T cambia el nivel de al menos una instancia y la suma
    # de instancias por nivel sigue siendo N (sin culling, R19.4).
    import dataclasses

    from src.scene3d import controller as ctrl_mod

    source = Scene3DSource(knot_settings)
    ctrl = SceneController(ctx, source, knot_settings)
    try:
        ctrl.state3d = dataclasses.replace(ctrl.state3d, volume=ctrl_mod.VOLUME_SPHERE)
        s_sphere = ctrl.render()
        levels_sphere = ctrl._prev_levels.copy()
        ctrl.state3d = dataclasses.replace(ctrl.state3d, volume=ctrl_mod.VOLUME_AABB)
        s_aabb = ctrl.render()
        levels_aabb = ctrl._prev_levels.copy()
        assert int(np.sum(levels_sphere != levels_aabb)) >= 1  # algún objeto salta de nivel
        assert s_sphere["instances_total"] == knot_settings.instances
        assert s_aabb["instances_total"] == knot_settings.instances
    finally:
        ctrl.release()


def test_controller_wire_color_depends_on_volume(ctx, knot_settings):
    # A: el color del alambre depende del tipo de volumen activo.
    import dataclasses

    from src.scene3d import controller as ctrl_mod

    captured = []

    source = Scene3DSource(knot_settings)
    ctrl = SceneController(ctx, source, knot_settings)
    try:
        real = ctrl.renderer.render_wireframe

        def spy(segments, view, proj, color=(1.0, 0.9, 0.2), **kw):
            captured.append(color)
            return real(segments, view, proj, color=color, **kw)

        ctrl.renderer.render_wireframe = spy
        for vol in (ctrl_mod.VOLUME_SPHERE, ctrl_mod.VOLUME_AABB, ctrl_mod.VOLUME_OBB):
            ctrl.state3d = dataclasses.replace(ctrl.state3d, volume=vol, wireframe=True)
            ctrl.render()
        assert captured[0] == ctrl_mod._VOLUME_WIRE_COLOR[ctrl_mod.VOLUME_SPHERE]
        assert captured[1] == ctrl_mod._VOLUME_WIRE_COLOR[ctrl_mod.VOLUME_AABB]
        assert captured[2] == ctrl_mod._VOLUME_WIRE_COLOR[ctrl_mod.VOLUME_OBB]
        # Los tres colores son distintos entre sí.
        assert len(set(captured[:3])) == 3
    finally:
        ctrl.release()


def test_controller_wire_flash_renders_without_z(ctx, knot_settings):
    # B: con wire_flash (lo activa T) el alambre se dibuja aunque Z (wireframe) esté off.
    import dataclasses

    source = Scene3DSource(knot_settings)
    ctrl = SceneController(ctx, source, knot_settings)
    try:
        ctrl.render()
        base = ctrl.renderer.read_color()
        ctrl.state3d = dataclasses.replace(ctrl.state3d, wireframe=False, wire_flash=True)
        ctrl.render()
        flashed = ctrl.renderer.read_color()
        assert not np.array_equal(base, flashed)
    finally:
        ctrl.release()


def test_outline_produces_edges(ctx, small_settings):
    # R28.1: Sobel sobre el G-buffer (profundidad/normales) pinta contornos.
    from src.render_pass import Quad
    from src.scene3d.effects import SceneEffects

    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    quad = Quad(ctx)
    effects = SceneEffects(ctx, quad, small_settings.fbo_size)
    try:
        ctrl.render()
        r = ctrl.renderer
        out = effects.outline(
            r.color_tex, r.normal_tex, r.depth_tex,
            use_normal=True, use_depth=True, threshold=0.3, edge_color=(1.0, 0.0, 0.0),
        )
        img = out.read()
        assert img.shape == (small_settings.fbo_size[1], small_settings.fbo_size[0], 4)
        # Hay píxeles de contorno rojos (R alto, G y B bajos) en algún lugar.
        red = (img[:, :, 0] > 200) & (img[:, :, 1] < 80) & (img[:, :, 2] < 80)
        assert red.any()
    finally:
        effects.release()
        quad.release()
        ctrl.release()


def test_bloom_spreads_brightness(ctx, small_settings):
    # R28.2: el bloom difumina el brillo (reutiliza el gaussiano separable 2D).
    from src.render_pass import Quad
    from src.scene3d.effects import SceneEffects

    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    quad = Quad(ctx)
    effects = SceneEffects(ctx, quad, small_settings.fbo_size)
    try:
        ctrl.render()
        base = ctrl.renderer.read_color().astype("int32")
        out = effects.bloom(ctrl.renderer.color_tex, threshold=0.3, sigma=3.0, intensity=1.0)
        bloomed = out.read().astype("int32")
        assert bloomed.shape == base.shape
        # El bloom suma brillo: la luminancia media no disminuye.
        assert bloomed[:, :, :3].mean() >= base[:, :, :3].mean() - 1.0
    finally:
        effects.release()
        quad.release()
        ctrl.release()
