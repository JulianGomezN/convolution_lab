"""Unit tests de `plan_drop`, la decisión pura del Receptor_de_Arrastre (M8.1–M8.3, M8.7)."""

from pathlib import Path

from src.app import plan_drop


def test_primer_obj_o_ply_se_importa_y_el_resto_se_ignora():
    plan = plan_drop(["notas.txt", "a.obj", "b.ply", "c.png"], True)
    assert plan.path == Path("a.obj")
    assert plan.ignored == 3
    assert "3 archivos" in plan.message and "a.obj" in plan.message


def test_un_solo_modelo_sin_mensaje():
    plan = plan_drop(["C:/x/Modelo.PLY"], True)
    assert plan.path == Path("C:/x/Modelo.PLY")  # extensión en mayúsculas admitida
    assert plan.ignored == 0
    assert plan.message is None


def test_ninguno_admitido_muestra_extensiones():
    plan = plan_drop(["foto.png", "malla.stl"], True)
    assert plan.path is None
    assert plan.ignored == 2
    assert ".obj" in plan.message and ".ply" in plan.message


def test_sin_archivos():
    plan = plan_drop([], True)
    assert plan.path is None and plan.ignored == 0


def test_con_imagen_o_video_se_ignora():
    plan = plan_drop(["a.obj", "b.obj"], False)
    assert plan.path is None
    assert plan.ignored == 2
    assert "--scene3d" in plan.message


def test_filas_de_mensaje_muestran_rechazo_sin_repetir_el_motivo():
    from src.app import App
    from src.scene3d.controller import LoadOutcome

    app = App.__new__(App)  # solo se usan los atributos de mensajes (sin GLFW)
    app.last_model_outcome = None
    app.last_drop_message = None
    assert app._model_message_rows() == []

    app.last_model_outcome = LoadOutcome(ok=False, name="roto.obj", reason="sin caras")
    app.last_drop_message = "Se ignoraron 2 archivos\nsin caras"
    rows = app._model_message_rows()
    assert rows[0].startswith("No se cargó el modelo roto.obj")
    assert sum("sin caras" in r for r in rows) == 1  # el motivo aparece una sola vez
    assert any("ignoraron" in r for r in rows)
    # Una carga correcta no deja fila de error.
    app.last_model_outcome = LoadOutcome(ok=True, name="ok.obj", levels=5, ms=1.0)
    app.last_drop_message = None
    assert app._model_message_rows() == []
