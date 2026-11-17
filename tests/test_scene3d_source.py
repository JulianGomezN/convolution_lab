"""Fuente --scene3d y su CLI (tarea 26; R22, R32)."""

import pytest

import main
from src import app
from src.config import Scene3DSettings
from src.scene3d import source as s3src
from src.scene3d.source import Scene3DOpenError, open_scene3d, validate_mesh_path


@pytest.fixture
def no_window(monkeypatch):
    """Falla si se intenta crear la ventana (para probar errores de apertura)."""

    def forbidden(*args, **kwargs):
        pytest.fail("no se debe crear ventana ante un error de apertura")

    monkeypatch.setattr(app.App, "init", forbidden)
    monkeypatch.setattr(app.glfw, "init", forbidden)


def test_open_scene3d_without_mesh():
    src = open_scene3d(Scene3DSettings())
    assert src.mesh_path is None
    assert src.size == (1280, 720)
    assert "Escena 3D" in src.describe()


def test_validate_mesh_missing_path_raises():
    with pytest.raises(Scene3DOpenError):
        validate_mesh_path("assets/models/no_existe.ply")


def test_validate_mesh_bad_extension_raises(tmp_path):
    bad = tmp_path / "malla.txt"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(Scene3DOpenError):
        validate_mesh_path(str(bad))


def test_validate_mesh_video_extension_raises(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00")
    with pytest.raises(Scene3DOpenError):
        validate_mesh_path(str(clip))


def test_scene3d_error_is_image_load_error():
    # Subclase de ImageLoadError para que main.py la mapee a código 2 (R32.3).
    from src.texture_loader import ImageLoadError

    assert issubclass(Scene3DOpenError, ImageLoadError)


def test_cli_scene3d_and_image_mutually_exclusive(capsys):
    """R22.2: --scene3d con --image → código 2 y mensaje de argparse."""
    with pytest.raises(SystemExit) as info:
        main.main(["--scene3d", "--image", "foto.png"])
    assert info.value.code == 2


def test_cli_scene3d_and_video_mutually_exclusive(capsys):
    """R22.2: --scene3d con --video → código 2."""
    with pytest.raises(SystemExit) as info:
        main.main(["--scene3d", "clip.gif", "--video", "clip.gif"])
    assert info.value.code == 2


def test_cli_scene3d_bad_mesh_exits_2(no_window, capsys):
    """R22.5/R32.3: ruta de malla inválida → código 2 sin abrir ventana."""
    assert main.main(["--scene3d", "assets/models/no_existe.ply"]) == 2
    err = capsys.readouterr().err
    assert "escena 3D" in err.lower() or "No se pudo abrir la escena 3D" in err


def test_help_mentions_scene3d(monkeypatch, capsys):
    """R22.8: la ayuda menciona --scene3d."""
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as info:
        main.main(["--help"])
    assert info.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "--scene3d" in out


def test_cli_missing_3d_dependency_exits_5(monkeypatch, capsys):
    """R29.4/R32.2: decimación sin OpenMesh/fast-simplification → código 5."""
    from src.scene3d.meshio import Missing3DDependencyError

    def boom(*args, **kwargs):
        raise Missing3DDependencyError("necesita OpenMesh o fast-simplification; pip install -r requirements-3d.txt")

    monkeypatch.setattr(app, "run_scene3d", boom)
    code = main.main(["--scene3d", "assets/models/icosfera_cc0.obj"])
    assert code == 5
    err = capsys.readouterr().err
    assert "dependencia opcional 3D" in err.lower() or "fast-simplification" in err


def test_cli_scene3d_bundled_obj_bad_mesh_still_code2(no_window, capsys):
    """Una ruta .obj inexistente da código 2 (no 5): el 5 es solo por dependencia."""
    assert main.main(["--scene3d", "assets/models/no_existe.obj"]) == 2
