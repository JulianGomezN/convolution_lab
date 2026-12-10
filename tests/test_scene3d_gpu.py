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


def test_release_meshes_empties_cache_and_allows_reupload(ctx):
    # M7.5: al cambiar de modelo se liberan las mallas y se resuben con las mismas claves.
    renderer = rnd.SceneRenderer(ctx, (32, 32))
    try:
        old = [renderer.upload_mesh(i, meshes.icosphere(i)) for i in range(3)]
        cam = OrbitCamera(distance=5.0)
        renderer.render(
            [(old[0], np.eye(4, dtype="f4")[None], np.array([0]))],
            cam.view_matrix(),
            cam.projection(1.0),
        )
        assert renderer.live_mesh_count == 3
        renderer.release_meshes()
        assert renderer.live_mesh_count == 0
        new = [renderer.upload_mesh(i, meshes.icosphere(2 - i)) for i in range(2)]
        assert renderer.live_mesh_count == 2
        assert all(n is not o for n, o in zip(new, old))
        assert new[0].triangle_count == meshes.icosphere(2).triangle_count
        # FBO y programas siguen usables tras liberar solo las mallas.
        stats = renderer.render(
            [(new[0], np.eye(4, dtype="f4")[None], np.array([0]))],
            cam.view_matrix(),
            cam.projection(1.0),
        )
        assert stats["triangles"] == new[0].triangle_count
        assert renderer.read_color().shape == (32, 32, 4)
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


# --- BVH en el controlador (Fase 10, tareas 51–52; R34, R35) ------------


def test_controller_bvh_modes_draw_all_instances(ctx, small_settings):
    # R34.4 / G17: en los tres modos se dibujan las N instancias (sin descarte).
    import dataclasses

    from src.scene3d import state3d as s3

    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    try:
        assert ctrl.bvh.n_instances == small_settings.instances
        for mode in s3.LOD_MODE_CYCLE:
            for hyst in (False, True):
                ctrl.state3d = dataclasses.replace(ctrl.state3d, lod_mode=mode, hysteresis_on=hyst)
                stats = ctrl.render()
                assert stats["instances_total"] == small_settings.instances
                assert sum(stats["instances_per_level"].values()) == small_settings.instances
                assert stats["lod_mode"] == mode
                assert stats["cpu_ms_seleccion"] >= 0.0
                if mode == s3.LOD_MODE_INSTANCE:
                    assert stats["nodes_visited"] is None
                else:
                    assert 1 <= stats["nodes_visited"] <= ctrl.bvh.n_nodes
        assert "nodos" in ctrl.stats_label()
        assert "BVH" in ctrl.bvh_label()
    finally:
        ctrl.release()


def test_controller_exact_mode_equals_instance_mode(ctx, small_settings):
    # R34.2: el modo BVH exacto da los mismos niveles y la misma imagen.
    import dataclasses

    from src.scene3d import state3d as s3

    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    try:
        for cam in (OrbitCamera(distance=6.0), OrbitCamera(yaw=1.0, pitch=0.4, distance=40.0)):
            ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=cam, lod_mode=s3.LOD_MODE_INSTANCE)
            ref_levels, _ = ctrl.select_levels()
            ctrl.render()
            ref_img = ctrl.renderer.read_color()
            ctrl.state3d = dataclasses.replace(ctrl.state3d, lod_mode=s3.LOD_MODE_BVH_EXACT)
            levels, _ = ctrl.select_levels()
            ctrl.render()
            assert np.array_equal(levels, ref_levels)
            assert np.array_equal(ctrl.renderer.read_color(), ref_img)
    finally:
        ctrl.release()


def test_controller_bvh_wire_and_depth_clamp(ctx, small_settings):
    # R35.2: W dibuja la BVH a la profundidad elegida; E no pasa de la máxima.
    import dataclasses

    from src.scene3d import state3d as s3

    source = Scene3DSource(small_settings)
    ctrl = SceneController(ctx, source, small_settings)
    try:
        ctrl.render()
        base = ctrl.renderer.read_color()
        assert ctrl.handle_key(s3.KEY_BVH_WIRE)
        ctrl.render()
        assert not np.array_equal(base, ctrl.renderer.read_color())
        for _ in range(ctrl.bvh.max_depth + 5):
            ctrl.handle_key(s3.KEY_BVH_DEPTH_UP)
        assert ctrl.state3d.bvh_depth == ctrl.bvh.max_depth
        assert ctrl.handle_key(s3.KEY_BVH_DEPTH_UP) is False
        for vol in (s3.VOLUME_SPHERE, s3.VOLUME_AABB, s3.VOLUME_OBB):
            ctrl.state3d = dataclasses.replace(ctrl.state3d, volume=vol)
            segs, nodes = ctrl.bvh_wire_segments()
            assert len(nodes) >= 1 and segs.shape[0] > 0
            ctrl.render()  # no falla con ningún volumen
    finally:
        ctrl.release()


def test_source_describe_mentions_bvh(small_settings):
    assert "BVH" in Scene3DSource(small_settings).describe()


# --- occlusion queries en el renderer (Fase 11, tarea 57; R39) ----------


def _wall_setup(ctx):
    """Renderer con una esfera grande (muro) en el origen y la cámara a distancia 10."""
    renderer = rnd.SceneRenderer(ctx, (64, 48))
    gm = renderer.upload_mesh(0, meshes.icosphere(3))
    cam = OrbitCamera(distance=10.0)
    view, proj = cam.view_matrix(), cam.projection(64 / 48)
    model = np.eye(4, dtype="f4")
    model[0, 0] = model[1, 1] = model[2, 2] = 3.0  # radio 3
    renderer.begin_frame(view, proj)
    renderer.draw_groups([(gm, model[None], np.array([0]))])
    eye = cam.eye()
    fwd = -eye / np.linalg.norm(eye)  # hacia el origen
    return renderer, view, proj, eye, fwd


def _box(center, half=0.4):
    c = np.asarray(center, dtype=np.float64)
    return (c - half)[None], (c + half)[None]


def test_query_box_visible_hidden_and_offscreen(ctx):
    renderer, view, proj, eye, fwd = _wall_setup(ctx)
    try:
        front = _box(eye + fwd * 4.0)  # entre la cámara y la esfera
        behind = _box(fwd * 6.0)  # detrás de la esfera (tapada)
        offscreen = _box(eye - fwd * 5.0)  # detrás de la cámara
        lo = np.concatenate([front[0], behind[0], offscreen[0]])
        hi = np.concatenate([front[1], behind[1], offscreen[1]])
        samples = renderer.query_boxes(lo, hi, view, proj)
        assert samples.shape == (3,)
        assert samples[0] > 0
        assert samples[1] == 0
        assert samples[2] == 0
        # Reutiliza el pool: una segunda tanda da el mismo resultado.
        assert np.array_equal(renderer.query_boxes(lo, hi, view, proj), samples)
        assert renderer.query_boxes(np.zeros((0, 3)), np.zeros((0, 3)), view, proj).shape == (0,)
    finally:
        renderer.release()


def test_query_boxes_do_not_write_color_or_depth(ctx):
    renderer, view, proj, eye, fwd = _wall_setup(ctx)
    try:
        color0, depth0 = renderer.read_color(), renderer.read_depth()
        lo, hi = _box(eye + fwd * 4.0, half=1.5)
        assert renderer.query_boxes(lo, hi, view, proj)[0] > 0
        assert np.array_equal(renderer.read_color(), color0)
        assert np.array_equal(renderer.read_depth(), depth0)
        # Las máscaras quedan restauradas: un dibujo posterior sí escribe.
        assert renderer.fbo.depth_mask is True
        assert all(all(m) for m in renderer.fbo.color_mask)
    finally:
        renderer.release()


# --- oclusión en el controlador (Fase 11, tareas 59–60; R37–R40) --------


def _with_mode(ctrl, mode, **kw):
    import dataclasses

    ctrl.state3d = dataclasses.replace(ctrl.state3d, occlusion_mode=mode, **kw)
    stats = ctrl.render()
    return stats, ctrl.renderer.read_color()


def _wall_controller(ctx):
    """Controlador con una escena muro: una instancia grande delante y pequeñas detrás."""
    import dataclasses

    from src.scene3d import bvh as bvh_mod

    s = Scene3DSettings(
        fbo_size=(96, 72), instances=41, seed=3, shapes=("icosfera",), bvh_leaf_size=1,
        occlusion_bvh_depth=64, occlusion_occluder_frac=0.05,
    )
    ctrl = SceneController(ctx, Scene3DSource(s), s)
    cam = OrbitCamera(distance=8.0)
    eye = cam.eye()
    fwd = -eye / np.linalg.norm(eye)
    side = np.cross(fwd, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, fwd)
    centers = [np.zeros(3)]
    for i in range(40):
        a, b = (i % 8) - 3.5, (i // 8) - 2.0
        centers.append(fwd * 10.0 + side * 0.3 * a + up * 0.3 * b)
    centers = np.asarray(centers, dtype=np.float32)
    scales = np.full(41, 0.12, dtype=np.float32)
    scales[0] = 3.0
    inst = scene.Instances(centers=centers, scales=scales, base_radius=ctrl.base_radius)
    ctrl.instances = inst
    ctrl.bvh, ctrl.bvh_volumes = bvh_mod.build_for_instances(inst, ctrl._volumes, leaf_size=1)
    ctrl._prev_levels = np.zeros(41, dtype=np.int64)
    ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=cam)
    return ctrl


def test_occlusion_off_is_unchanged_and_measure_draws_all(ctx, small_settings):
    from src.scene3d import state3d as s3

    ctrl = SceneController(ctx, Scene3DSource(small_settings), small_settings)
    try:
        off, img_off = _with_mode(ctrl, s3.OCCLUSION_OFF)
        assert "instances_culled" not in off  # mismas estadísticas que antes (R37.2)
        assert off["instances_total"] == small_settings.instances
        meas, img_meas = _with_mode(ctrl, s3.OCCLUSION_MEASURE)
        assert meas["instances_total"] == small_settings.instances  # R37.3
        assert meas["triangles"] == off["triangles"]
        assert np.array_equal(img_meas, img_off)
        assert meas["nodes_queried"] >= 0 and meas["cpu_ms_oclusion"] >= 0.0
        assert "Oclusión: medir" in ctrl.occlusion_label()
    finally:
        ctrl.release()


def test_occlusion_cull_wall_scene_hides_back_and_keeps_image(ctx):
    from src.scene3d import state3d as s3

    ctrl = _wall_controller(ctx)
    try:
        off, img_off = _with_mode(ctrl, s3.OCCLUSION_OFF)
        cull, img_cull = _with_mode(ctrl, s3.OCCLUSION_CULL)
        assert cull["instances_culled"] >= 30  # casi todas las pequeñas, tapadas
        assert cull["instances_total"] + cull["instances_culled"] == 41
        assert cull["triangles"] < off["triangles"]
        assert np.array_equal(img_cull, img_off)  # culling conservador (R39.3)
        again, _ = _with_mode(ctrl, s3.OCCLUSION_CULL)
        assert again["instances_culled"] == cull["instances_culled"]  # determinista
        # Alambre de los nodos ocultos (R40.4).
        segs, nodes = ctrl.hidden_wire_segments()
        assert len(nodes) == cull["nodes_culled"] and segs.shape == (len(nodes) * 24, 3)
        _with_mode(ctrl, s3.OCCLUSION_CULL, bvh_wire=True)  # no falla con W
    finally:
        ctrl.release()


def test_occlusion_cull_random_scene_all_modes(ctx, small_settings):
    import dataclasses

    from src.scene3d import state3d as s3

    ctrl = SceneController(ctx, Scene3DSource(small_settings), small_settings)
    try:
        for cam in (OrbitCamera(distance=6.0), OrbitCamera(yaw=0.7, pitch=0.3, distance=45.0)):
            for lod_mode in s3.LOD_MODE_CYCLE:
                for vol in s3.VOLUME_CYCLE:
                    ctrl.state3d = dataclasses.replace(ctrl.state3d, camera=cam, lod_mode=lod_mode, volume=vol)
                    _, img_off = _with_mode(ctrl, s3.OCCLUSION_OFF)
                    cull, img_cull = _with_mode(ctrl, s3.OCCLUSION_CULL)
                    n = small_settings.instances
                    assert cull["instances_total"] + cull["instances_culled"] == n
                    assert sum(cull["instances_per_level"].values()) == cull["instances_total"]
                    same = np.all(img_off == img_cull, axis=2).mean()
                    assert same > 0.999
    finally:
        ctrl.release()
