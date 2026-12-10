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


# --- parámetros de la BVH (Fase 10, tarea 47; R33.6) --------------------


def test_bvh_defaults():
    s3d = parse_scene3d({})
    assert s3d.bvh_leaf_size == 8
    assert s3d.bvh_sah_bins == 12
    assert s3d.bvh_group_px == 64.0
    assert Scene3DSettings().bvh_leaf_size == 8


@pytest.mark.parametrize(
    "block",
    [
        {"bvh_leaf_size": 0},
        {"bvh_leaf_size": 2.5},
        {"bvh_sah_bins": 1},
        {"bvh_sah_bins": "doce"},
        {"bvh_group_px": -1.0},
        {"bvh_group_px": float("inf")},
    ],
)
def test_bvh_invalid_values_raise(block):
    with pytest.raises(ConfigError):
        parse_scene3d(block)


def test_bvh_values_load_from_json(tmp_path):
    cfg = {
        "custom_kernel": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        "scene3d": {"bvh_leaf_size": 4, "bvh_sah_bins": 16, "bvh_group_px": 32},
    }
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    s3d = load_settings(path).scene3d
    assert (s3d.bvh_leaf_size, s3d.bvh_sah_bins, s3d.bvh_group_px) == (4, 16, 32.0)


def test_repo_settings_json_has_bvh_keys():
    s3d = load_settings().scene3d
    assert s3d.bvh_leaf_size >= 1 and s3d.bvh_sah_bins >= 2 and s3d.bvh_group_px >= 0.0


# --- Límites_de_Modelo (spec carga-modelos-obj; M4.4, M4.5) ----------------

_MODEL_LIMIT_KEYS = ("model_max_bytes", "model_max_vertices", "model_max_triangles")


def test_model_limits_defaults():
    expected = (52_428_800, 500_000, 500_000)
    for s3d in (parse_scene3d(None), parse_scene3d({}), Scene3DSettings()):
        assert (s3d.model_max_bytes, s3d.model_max_vertices, s3d.model_max_triangles) == expected


def test_model_limits_valid_values_read_from_scene3d(tmp_path):
    cfg = {
        "custom_kernel": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        "scene3d": {"model_max_bytes": 1024, "model_max_vertices": 3, "model_max_triangles": 1},
    }
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    s3d = load_settings(path).scene3d
    assert (s3d.model_max_bytes, s3d.model_max_vertices, s3d.model_max_triangles) == (1024, 3, 1)


@pytest.mark.parametrize("key", _MODEL_LIMIT_KEYS)
@pytest.mark.parametrize("bad", [0, -1, 1.5, "10", True])
def test_model_limits_invalid_raise_with_name_and_value(key, bad):
    with pytest.raises(ConfigError) as info:
        parse_scene3d({key: bad})
    msg = str(info.value)
    assert key in msg
    assert repr(bad) in msg


def test_repo_settings_json_has_model_limits():
    s3d = load_settings().scene3d
    assert (s3d.model_max_bytes, s3d.model_max_vertices, s3d.model_max_triangles) == (
        52_428_800,
        500_000,
        500_000,
    )


# --- oclusión y extent (Fase 11, tarea 55; R40.5, R41.1) ----------------


def test_occlusion_defaults():
    s3d = parse_scene3d({})
    assert s3d.occlusion_bvh_depth == 6
    assert s3d.occlusion_occluder_frac == 0.25
    assert s3d.occlusion_min_samples == 0
    assert s3d.extent == 20.0
    assert Scene3DSettings().extent == 20.0


@pytest.mark.parametrize(
    "block",
    [
        {"occlusion_bvh_depth": -1},
        {"occlusion_bvh_depth": 65},
        {"occlusion_bvh_depth": 2.5},
        {"occlusion_occluder_frac": -0.1},
        {"occlusion_occluder_frac": 1.5},
        {"occlusion_occluder_frac": "mitad"},
        {"occlusion_min_samples": -1},
        {"occlusion_min_samples": 0.5},
        {"extent": 0.0},
        {"extent": -3.0},
        {"extent": float("nan")},
    ],
)
def test_occlusion_invalid_values_raise(block):
    with pytest.raises(ConfigError):
        parse_scene3d(block)


def test_occlusion_values_load_from_json(tmp_path):
    cfg = {
        "custom_kernel": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
        "scene3d": {
            "occlusion_bvh_depth": 4,
            "occlusion_occluder_frac": 0.5,
            "occlusion_min_samples": 3,
            "extent": 8,
        },
    }
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    s3d = load_settings(path).scene3d
    assert (s3d.occlusion_bvh_depth, s3d.occlusion_occluder_frac, s3d.occlusion_min_samples, s3d.extent) == (
        4, 0.5, 3, 8.0)
