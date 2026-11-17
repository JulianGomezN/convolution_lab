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
