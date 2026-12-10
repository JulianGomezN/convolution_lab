"""Estado 3D puro y teclado de la etapa de geometría (tarea 30, R24)."""

import pytest

import src.state as st
from src.scene3d import state3d as s3


def test_camera_toggle_switches_mode():
    state = s3.State3D()
    assert state.camera_mode is False
    on = s3.handle_key3d(state, s3.KEY_CAMERA_TOGGLE)
    assert on.camera_mode is True
    off = s3.handle_key3d(on, s3.KEY_CAMERA_TOGGLE)
    assert off.camera_mode is False


def test_arrows_orbit_only_in_camera_mode():
    state = s3.State3D(camera_mode=False)
    # Sin modo cámara, las flechas no tocan el estado 3D (R24.3).
    assert s3.handle_key3d(state, s3.KEY_LEFT) is state
    assert s3.handle_key3d(state, s3.KEY_PAGE_UP) is state
    # Con modo cámara, orbitan y hacen dolly (R24.2).
    cam = s3.State3D(camera_mode=True)
    left = s3.handle_key3d(cam, s3.KEY_LEFT)
    assert left.camera.yaw != cam.camera.yaw
    up = s3.handle_key3d(cam, s3.KEY_UP)
    assert up.camera.pitch > cam.camera.pitch
    out = s3.handle_key3d(cam, s3.KEY_PAGE_UP)
    assert out.camera.distance > cam.camera.distance
    inn = s3.handle_key3d(cam, s3.KEY_PAGE_DOWN)
    assert inn.camera.distance < cam.camera.distance


def test_lod_and_view_toggles():
    state = s3.State3D()
    assert s3.handle_key3d(state, s3.KEY_LOD_TOGGLE).lod_on is not state.lod_on
    assert s3.handle_key3d(state, s3.KEY_LEVEL_VIEW).level_view is not state.level_view
    assert s3.handle_key3d(state, s3.KEY_HYSTERESIS_TOGGLE).hysteresis_on is not state.hysteresis_on
    assert s3.handle_key3d(state, s3.KEY_WIREFRAME_TOGGLE).wireframe is not state.wireframe


def test_selection_toggle():
    state = s3.State3D()
    assert state.selection == s3.SELECTION_SIZE
    flipped = s3.handle_key3d(state, s3.KEY_SELECTION_TOGGLE)
    assert flipped.selection == s3.SELECTION_DISTANCE
    back = s3.handle_key3d(flipped, s3.KEY_SELECTION_TOGGLE)
    assert back.selection == s3.SELECTION_SIZE


def test_volume_cycle():
    state = s3.State3D()
    seen = [state.volume]
    for _ in range(3):
        state = s3.handle_key3d(state, s3.KEY_VOLUME_CYCLE)
        seen.append(state.volume)
    assert seen[:3] == [s3.VOLUME_SPHERE, s3.VOLUME_AABB, s3.VOLUME_OBB]
    assert seen[3] == s3.VOLUME_SPHERE  # cicla


def test_volume_cycle_auto_shows_wireframe_flash():
    """Pulsar T enciende el auto-mostrado del alambre (wire_flash) sin tocar Z (B)."""
    state = s3.State3D()
    assert state.wire_flash is False
    assert state.wireframe is False
    after = s3.handle_key3d(state, s3.KEY_VOLUME_CYCLE)
    assert after.wire_flash is True  # el alambre se muestra al cambiar de volumen
    assert after.wireframe is False  # Z (toggle manual) queda intacto


def test_wire_flash_clears_on_next_changing_key():
    """El flash del alambre se apaga en la siguiente tecla que cambia el estado (B)."""
    state = s3.handle_key3d(s3.State3D(), s3.KEY_VOLUME_CYCLE)
    assert state.wire_flash is True
    # Otra tecla que cambia el estado (p. ej. LOD on/off) apaga el flash.
    nxt = s3.handle_key3d(state, s3.KEY_LOD_TOGGLE)
    assert nxt.wire_flash is False
    # Z (toggle manual del alambre) también apaga el flash transitorio.
    z = s3.handle_key3d(state, s3.KEY_WIREFRAME_TOGGLE)
    assert z.wire_flash is False
    assert z.wireframe is True


def test_wire_flash_persists_through_ignored_key():
    """Una tecla sin asignar no cambia el estado ni apaga el flash (R16.5)."""
    state = s3.handle_key3d(s3.State3D(), s3.KEY_VOLUME_CYCLE)
    same = s3.handle_key3d(state, "QWERTY")
    assert same is state
    assert same.wire_flash is True


def test_unassigned_key_is_ignored():
    state = s3.State3D()
    assert s3.handle_key3d(state, "QWERTY") is state


def test_no_collision_with_2d_keys():
    """Las teclas exclusivas 3D no colisionan con las de la etapa 2D (R24.5)."""
    keys_2d = {
        st.KEY_0, st.KEY_1, st.KEY_2, st.KEY_3, st.KEY_4, st.KEY_5, st.KEY_6, st.KEY_7, st.KEY_8,
        st.KEY_B, st.KEY_N, st.KEY_V, st.KEY_R, st.KEY_H, st.KEY_M, st.KEY_X, st.KEY_C, st.KEY_S,
        st.KEY_G, st.KEY_P, st.KEY_L, st.KEY_LBRACKET, st.KEY_RBRACKET,
        st.KEY_ESCAPE, st.KEY_SPACE, st.KEY_PERIOD, st.KEY_COMMA, st.KEY_HOME, st.KEY_O,
    }
    assert s3.KEYS_3D_EXCLUSIVE.isdisjoint(keys_2d)


def test_consumes_shared_key():
    cam = s3.State3D(camera_mode=True)
    assert s3.consumes_shared_key(cam, s3.KEY_LEFT) is True
    assert s3.consumes_shared_key(cam, "QWERTY") is False
    no_cam = s3.State3D(camera_mode=False)
    assert s3.consumes_shared_key(no_cam, s3.KEY_LEFT) is False


def test_help_lists_3d_keys():
    text = s3.HELP_TEXT_3D
    for token in ("K", "J", "U", "Y", "T", "F", "Z"):
        assert token in text


# --- teclas de la BVH (Fase 10, tarea 50; R35.1, R35.4) -----------------


def test_lod_mode_cycle_goes_through_three_modes():
    state = s3.State3D()
    assert state.lod_mode == s3.LOD_MODE_INSTANCE
    seen = []
    for _ in range(3):
        state = s3.handle_key3d(state, s3.KEY_LOD_MODE_CYCLE)
        seen.append(state.lod_mode)
    assert seen == [s3.LOD_MODE_BVH_EXACT, s3.LOD_MODE_BVH_GROUPS, s3.LOD_MODE_INSTANCE]
    assert state.dirty


def test_bvh_wire_toggle_and_depth_keys():
    state = s3.handle_key3d(s3.State3D(), s3.KEY_BVH_WIRE)
    assert state.bvh_wire is True
    assert s3.handle_key3d(state, s3.KEY_BVH_WIRE).bvh_wire is False
    # Q no baja de 0: estado sin cambios.
    zero = s3.State3D()
    assert s3.handle_key3d(zero, s3.KEY_BVH_DEPTH_DOWN) is zero
    up = s3.handle_key3d(s3.handle_key3d(zero, s3.KEY_BVH_DEPTH_UP), s3.KEY_BVH_DEPTH_UP)
    assert up.bvh_depth == 2
    assert s3.handle_key3d(up, s3.KEY_BVH_DEPTH_DOWN).bvh_depth == 1


def test_bvh_keys_turn_off_wire_flash():
    flashed = s3.handle_key3d(s3.State3D(), s3.KEY_VOLUME_CYCLE)
    assert flashed.wire_flash
    assert s3.handle_key3d(flashed, s3.KEY_LOD_MODE_CYCLE).wire_flash is False


def test_bvh_keys_are_new_and_do_not_collide():
    new = {s3.KEY_LOD_MODE_CYCLE, s3.KEY_BVH_WIRE, s3.KEY_BVH_DEPTH_DOWN, s3.KEY_BVH_DEPTH_UP}
    assert new == {"I", "W", "Q", "E"}
    assert new <= s3.KEYS_3D_EXCLUSIVE
    old_3d = {"K", "J", "U", "Y", "T", "F", "Z"}
    assert new.isdisjoint(old_3d)


def test_app_maps_bvh_keys():
    import glfw

    from src import app

    assert app.KEY_MAP_3D[glfw.KEY_I] == s3.KEY_LOD_MODE_CYCLE
    assert app.KEY_MAP_3D[glfw.KEY_W] == s3.KEY_BVH_WIRE
    assert app.KEY_MAP_3D[glfw.KEY_Q] == s3.KEY_BVH_DEPTH_DOWN
    assert app.KEY_MAP_3D[glfw.KEY_E] == s3.KEY_BVH_DEPTH_UP
    # Las teclas 2D no usan estas letras (siguen siendo inertes con imagen/vídeo).
    for key in (glfw.KEY_I, glfw.KEY_W, glfw.KEY_Q, glfw.KEY_E):
        assert key not in app.KEY_MAP


def test_help_and_labels_mention_bvh():
    for token in ("I ", "W ", "Q / E", "BVH"):
        assert token in s3.HELP_TEXT_3D
    state = s3.State3D(lod_mode=s3.LOD_MODE_BVH_GROUPS, bvh_depth=3, bvh_wire=True)
    assert "BVH grupos" in s3.status_label(state)
    label = s3.bvh_label(state, max_depth=12, nodes_visited=40)
    assert "3/12" in label and "40" in label and "alambre on" in label


def test_model_keys_a_d_are_free_in_2d_and_in_help():
    """A/D (Selector_de_Modelo) no colisionan con 2D ni con 3D y salen en la ayuda (M7.14)."""
    assert (s3.KEY_MODEL_PREV, s3.KEY_MODEL_NEXT) == ("A", "D")
    assert s3.MODEL_KEYS <= s3.KEYS_3D_EXCLUSIVE
    assert "A / D" in s3.HELP_TEXT_3D
    state = s3.State3D()
    assert s3.handle_key3d(state, s3.KEY_MODEL_PREV) is state
    assert s3.handle_key3d(state, s3.KEY_MODEL_NEXT) is state

    import glfw

    from src import app

    assert app.KEY_MAP_3D[glfw.KEY_A] == s3.KEY_MODEL_PREV
    assert app.KEY_MAP_3D[glfw.KEY_D] == s3.KEY_MODEL_NEXT
    # Con imagen/vídeo, A/D no están en el mapa 2D: se ignoran (M7.13).
    assert glfw.KEY_A not in app.KEY_MAP and glfw.KEY_D not in app.KEY_MAP


# --- modelo actual en panel y título (tarea 11.5, M7.7) ------------------


def test_model_label_with_and_without_position():
    assert s3.model_label("bunny.obj", (2, 5), 4968) == "modelo: bunny.obj 2/5 · 4968 tri"
    # Sin catálogo se omite k/n.
    assert s3.model_label("esfera", None, 320) == "modelo: esfera · 320 tri"


def test_model_label_shortens_long_names_only_when_asked():
    long = "un_nombre_de_modelo_muy_largo_de_verdad.obj"
    short = s3.model_label(long, (1, 3), 10, max_name=12)
    assert "un_nombre_d…" in short and short.endswith(" 1/3 · 10 tri")
    assert long in s3.model_label(long, (1, 3), 10)


def test_message_rows_wraps_limits_and_handles_empty():
    assert s3.message_rows(None) == []
    assert s3.message_rows("") == []
    assert s3.message_rows("hola mundo") == ["hola mundo"]
    rows = s3.message_rows("uno dos tres cuatro cinco seis", width=10, max_rows=2)
    assert len(rows) == 2 and all(len(r) <= 10 for r in rows)
    assert rows[0] == "uno dos" and rows[-1].endswith("…")
    # Respeta los saltos de línea del mensaje.
    assert s3.message_rows("a\nb", max_rows=3) == ["a", "b"]


# --- oclusión y F2 (Fase 11, tarea 58; R40.1, R40.6) --------------------


def test_occlusion_cycle_three_states():
    state = s3.State3D()
    assert state.occlusion_mode == s3.OCCLUSION_OFF  # apagado por defecto (R37.2)
    seen = []
    for _ in range(3):
        state = s3.handle_key3d(state, s3.KEY_OCCLUSION_CYCLE)
        seen.append(state.occlusion_mode)
    assert seen == [s3.OCCLUSION_MEASURE, s3.OCCLUSION_CULL, s3.OCCLUSION_OFF]
    flashed = s3.handle_key3d(s3.State3D(), s3.KEY_VOLUME_CYCLE)
    assert s3.handle_key3d(flashed, s3.KEY_OCCLUSION_CYCLE).wire_flash is False


def test_f2_is_free_and_mapped_only_in_3d():
    import glfw

    from src import app

    assert s3.KEY_OCCLUSION_CYCLE == "F2" and s3.KEY_OCCLUSION_CYCLE in s3.KEYS_3D_EXCLUSIVE
    assert app.KEY_MAP_3D[glfw.KEY_F2] == s3.KEY_OCCLUSION_CYCLE
    assert glfw.KEY_F2 not in app.KEY_MAP  # inerte con imagen/vídeo (R24.6)
    others = set(app.KEY_MAP_3D) - {glfw.KEY_F2}
    assert glfw.KEY_F2 not in others


def test_occlusion_help_and_labels():
    assert "F2" in s3.HELP_TEXT_3D
    off = s3.State3D()
    assert "oclusión" not in s3.status_label(off)  # apagado: título como antes
    assert s3.occlusion_label(off, {}) == "Oclusión: apagada (F2)"
    cull = s3.State3D(occlusion_mode=s3.OCCLUSION_CULL)
    assert "oclusión: culling" in s3.status_label(cull)
    stats = {"nodes_queried": 40, "nodes_culled": 12, "instances_culled": 300}
    label = s3.occlusion_label(cull, stats)
    assert "consultados 40" in label and "ocultos 12" in label and "descartadas 300" in label
    measure = s3.occlusion_label(s3.State3D(occlusion_mode=s3.OCCLUSION_MEASURE), stats)
    assert "se descartarían 300" in measure
