"""Modo "modelo único": una sola instancia en el origen, sin réplicas (--instancias 1)."""

import numpy as np
import pytest

import main
from src import app
from src.scene3d import scene


def test_single_instance_is_centered_with_unit_scale():
    inst = scene.make_instances(1, seed=1234, base_radius=0.8)
    assert inst.count == 1
    np.testing.assert_array_equal(inst.centers, np.zeros((1, 3), dtype=np.float32))
    np.testing.assert_array_equal(inst.scales, np.ones(1, dtype=np.float32))
    assert inst.radii()[0] == pytest.approx(0.8)
    # La matriz modelo es la identidad: el modelo se dibuja tal cual, en el centro.
    np.testing.assert_array_equal(inst.model_matrices()[0], np.eye(4, dtype=np.float32))


def test_more_instances_unchanged():
    a = scene.make_instances(5, seed=7)
    rng = np.random.default_rng(7)
    np.testing.assert_array_equal(a.centers, rng.uniform(-20.0, 20.0, size=(5, 3)).astype(np.float32))


def test_instancias_flag_is_passed_to_the_scene(monkeypatch):
    seen = {}

    def fake_run_scene3d(settings, mesh_path=None):
        seen["instances"] = settings.instances
        seen["mesh"] = mesh_path
        return main.EXIT_OK

    monkeypatch.setattr(app, "run_scene3d", fake_run_scene3d)
    assert main.main(["--scene3d", "assets/models/toro_cc0.obj", "--instancias", "1"]) == main.EXIT_OK
    assert seen == {"instances": 1, "mesh": "assets/models/toro_cc0.obj"}


@pytest.mark.parametrize(
    "argv",
    [
        ["--instancias", "1"],  # sin --scene3d
        ["--scene3d", "--instancias", "0"],  # fuera de rango
        ["--scene3d", "--experiments", "--instancias", "1"],  # con experimentos
    ],
)
def test_instancias_flag_invalid_uses_exit_2(argv, monkeypatch, capsys):
    monkeypatch.setattr(app, "run_scene3d", lambda *a, **k: pytest.fail("no debe abrir la escena"))
    monkeypatch.setattr(app, "run_experiments3d", lambda *a, **k: pytest.fail("no debe ejecutar"))
    with pytest.raises(SystemExit) as info:
        main.main(argv)
    assert info.value.code == 2
    assert "--instancias" in capsys.readouterr().err
