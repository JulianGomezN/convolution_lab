"""Validación del bloque opcional scene3d de settings.json (tarea 22, R20.4)."""

import json

import pytest

from src.config import ConfigError, Scene3DSettings, load_settings, parse_scene3d


def test_defaults_when_absent():
    s3d = parse_scene3d(None)
    assert isinstance(s3d, Scene3DSettings)
    assert s3d.fbo_size == (1280, 720)
    assert s3d.lod_pixel_thresholds[0] > s3d.lod_pixel_thresholds[-1]


def test_valid_block():
    s3d = parse_scene3d(
        {
            "fbo_size": [640, 480],
            "fov_deg": 60.0,
            "instances": 5000,
            "seed": 7,
            "lod_pixel_thresholds": [50, 20, 5],
            "hysteresis_band": 2.0,
            "shapes": ["icosfera"],
        }
    )
    assert s3d.fbo_size == (640, 480)
    assert s3d.fov_deg == 60.0
    assert s3d.instances == 5000
    assert s3d.lod_pixel_thresholds == (50.0, 20.0, 5.0)
    assert s3d.shapes == ("icosfera",)


@pytest.mark.parametrize(
    "block",
    [
        {"fbo_size": [0, 100]},  # fuera de rango
        {"fbo_size": [100]},  # no son dos valores
        {"fov_deg": 200.0},  # fuera de rango
        {"instances": 0},  # < 1
        {"instances": 2.5},  # no entero
        {"lod_pixel_thresholds": []},  # vacío
        {"lod_pixel_thresholds": [10, 20]},  # no decreciente
        {"shapes": []},  # vacío
    ],
)
def test_invalid_blocks_raise(block):
    full = {"fbo_size": [1280, 720], **block}
    with pytest.raises(ConfigError):
        parse_scene3d(full)


def test_load_settings_includes_scene3d(tmp_path):
    cfg = {
        "custom_kernel": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        "scene3d": {"fbo_size": [800, 600], "instances": 1000},
    }
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    settings = load_settings(path)
    assert settings.scene3d.fbo_size == (800, 600)
    assert settings.scene3d.instances == 1000


def test_load_settings_without_scene3d_uses_defaults(tmp_path):
    cfg = {"custom_kernel": [[0, 0, 0], [0, 1, 0], [0, 0, 0]]}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    settings = load_settings(path)
    assert settings.scene3d == Scene3DSettings()
