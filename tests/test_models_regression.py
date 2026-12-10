"""No regresión de la ampliación carga-modelos-obj (tarea 12.1; M11.2, M11.3, M11.6, M11.7).

- `requirements.txt` sigue con exactamente 4 dependencias fijadas con `==` (M11.2).
- Los módulos nuevos o reescritos solo importan biblioteca estándar, numpy y `src` (M11.2).
- La escena procedural por defecto (niveles, volúmenes, instancias, BVH) se construye
  igual que antes de la ampliación: sin normalizar y con los mismos datos (M11.6).
- Los códigos de salida conservan su significado; `--list-models` e `--import-model`
  solo usan 0 y 2 (M11.3).
- Las columnas no temporales de `manifest_3d.csv` para la escena procedural son las de
  una referencia construida con la ruta procedural previa (M11.6). Es el único test de
  GPU del archivo y se salta sin OpenGL 3.3 (fixture `ctx` de conftest, M11.7).
"""

from __future__ import annotations

import ast
import csv
import dataclasses
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import main
from src import app
from src.config import Scene3DSettings
from src.scene3d import bvh, meshes, scene, volumes
from src.scene3d.controller import SceneController, _ModelBuild
from src.scene3d.state3d import VOLUME_AABB, VOLUME_OBB, VOLUME_SPHERE

ROOT = Path(__file__).resolve().parents[1]


# --- M11.2: dependencias ------------------------------------------------


def test_requirements_txt_has_exactly_four_pinned_deps():
    lines = [
        ln.strip()
        for ln in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    pinned = {}
    for ln in lines:
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)==([0-9][0-9A-Za-z.\-+]*)", ln)
        assert m is not None, f"dependencia sin versión exacta: {ln!r}"
        pinned[m.group(1).lower()] = m.group(2)
    assert len(lines) == 4
    assert set(pinned) == {"moderngl", "glfw", "pillow", "numpy"}


_PURE_MODULES = ("catalog", "importer", "validator", "normalize", "meshio")


@pytest.mark.parametrize("name", _PURE_MODULES)
def test_new_modules_import_only_stdlib_numpy_and_src(name):
    path = ROOT / "src" / "scene3d" / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    allowed = set(sys.stdlib_module_names) | {"numpy", "src", "__future__"}
    # meshio importa OpenMesh / fast_simplification de forma perezosa y opcional
    # (Backend_de_Decimación, requirements-3d.txt), fuera de requirements.txt (R29).
    optional = {"openmesh", "fast_simplification"} if name == "meshio" else set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # import relativo dentro de src
                continue
            tops = [node.module.split(".")[0]]
        else:
            continue
        for top in tops:
            assert top in allowed | optional, f"{name}.py importa {top!r}"


# --- M11.6: escena procedural sin cambios (sin GPU) ----------------------


def _legacy_procedural_build(settings: Scene3DSettings, shape: str) -> _ModelBuild:
    """Construcción procedural tal como era antes de la ampliación (referencia).

    Reproduce el `__init__` previo del SceneController: niveles por `levels_for` (sin
    normalizar), volúmenes del nivel 0, radio base = radio de la esfera, instancias con
    la misma semilla y N, escalas de radio por volumen y BVH sobre las instancias.
    """
    level_meshes = list(meshes.levels_for(shape))
    base = level_meshes[0].vertices
    vols = {
        VOLUME_SPHERE: volumes.bounding_sphere(base),
        VOLUME_AABB: volumes.aabb(base),
        VOLUME_OBB: volumes.obb(base),
    }
    sphere_r = vols[VOLUME_SPHERE].effective_radius()
    base_radius = sphere_r if sphere_r > 0.0 else 1.0
    instances = scene.make_instances(settings.instances, settings.seed, base_radius=base_radius)
    t0 = time.perf_counter()
    tree, tree_volumes = bvh.build_for_instances(
        instances, vols, leaf_size=settings.bvh_leaf_size, bins=settings.bvh_sah_bins
    )
    return _ModelBuild(
        name=f"procedural ({shape})",
        level_meshes=level_meshes,
        volumes=vols,
        wire_unit={k: volumes.wire_segments(v) for k, v in vols.items()},
        base_radius=base_radius,
        instances=instances,
        volume_radius_scale={k: v.effective_radius() / base_radius for k, v in vols.items()},
        bvh=tree,
        bvh_volumes=tree_volumes,
        bvh_build_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _assert_same(a, b, where="raíz"):
    """Igualdad estructural exacta (arrays bit a bit, dataclasses campo a campo)."""
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), where
        for f in dataclasses.fields(a):
            _assert_same(getattr(a, f.name), getattr(b, f.name), f"{where}.{f.name}")
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            _assert_same(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{where}[{i}]")
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        x, y = np.asarray(a), np.asarray(b)
        assert x.dtype == y.dtype and x.shape == y.shape, where
        assert np.array_equal(x, y), where
    else:
        assert a == b, where


def test_default_procedural_scene_is_unchanged():
    settings = Scene3DSettings()  # escena procedural por defecto
    shape = settings.shapes[0]
    holder = SimpleNamespace(settings=settings)  # _build_from_mesh solo lee settings
    build = SceneController._build_from_mesh(holder, shape, name=f"procedural ({shape})")
    ref = _legacy_procedural_build(settings, shape)
    for field in ("level_meshes", "volumes", "wire_unit", "base_radius", "instances",
                  "volume_radius_scale", "bvh", "bvh_volumes"):
        _assert_same(getattr(build, field), getattr(ref, field), field)
    # Valores fijados de la escena por defecto (nudo_toroidal, N=10 000, semilla 1234).
    assert [len(m.indices) for m in build.level_meshes] == [16384, 5120, 1536, 512, 192]
    assert build.instances.count == 10000
    assert (build.bvh.n_nodes, build.bvh.max_depth) == (3503, 13)


# --- M11.3: códigos de salida ---------------------------------------------


def test_exit_codes_keep_their_meaning():
    assert (main.EXIT_OK, main.EXIT_UNEXPECTED, main.EXIT_IMAGE, main.EXIT_GL,
            main.EXIT_SHADER, main.EXIT_MISSING_3D_DEP, main.EXIT_INTERRUPTED) == (
        0, 1, 2, 3, 4, 5, 130)


@pytest.fixture
def no_window(monkeypatch):
    def forbidden(*a, **k):
        pytest.fail("no se debe crear ventana con --list-models / --import-model")

    monkeypatch.setattr(app.App, "init", forbidden)
    monkeypatch.setattr(app.glfw, "init", forbidden)


def test_list_models_and_import_model_only_use_0_and_2(tmp_path, capsys, no_window):
    assert main.main(["--list-models"]) == main.EXIT_OK
    missing = tmp_path / "no_existe.obj"
    assert main.main(["--import-model", str(missing)]) == main.EXIT_IMAGE
    capsys.readouterr()
    for argv in (["--list-models", "--scene3d"], ["--import-model", str(missing), "--list-models"]):
        with pytest.raises(SystemExit) as info:
            main.main(argv)
        assert info.value.code == 2


# --- M11.6: manifest_3d.csv (GPU; se salta sin OpenGL 3.3) ----------------

_TIME_COLUMNS = ("gpu_ms_media", "fps", "cpu_ms_seleccion", "bvh_build_ms")


def _non_timing_rows(manifest):
    # Solo E6–E11 (M11.6, R37.4): E12 (Fase 11) usa la escena densa con `extent`, que el
    # constructor de referencia anterior a la Fase 11 no conoce.
    with open(manifest, newline="", encoding="utf-8") as f:
        return [
            {k: v for k, v in r.items() if k not in _TIME_COLUMNS}
            for r in csv.DictReader(f)
            if r["experimento"] != "E12"
        ]


def test_manifest_3d_non_timing_columns_match_procedural_reference(ctx, tmp_path, monkeypatch):
    from src.scene3d import experiments3d

    # Escena procedural por defecto (formas, semilla, umbrales) reducida para que sea rápida.
    small = dataclasses.replace(Scene3DSettings(), fbo_size=(48, 48), instances=150)
    actual = _non_timing_rows(experiments3d.run_experiments3d(
        ctx, tmp_path / "actual", small, quick=True, instance_counts=(100,), frames=6
    ))

    def legacy(self, mesh_or_shape, name):
        assert isinstance(mesh_or_shape, str)  # los experimentos usan la escena procedural
        return _legacy_procedural_build(self.settings, mesh_or_shape)

    monkeypatch.setattr(SceneController, "_build_from_mesh", legacy)
    reference = _non_timing_rows(experiments3d.run_experiments3d(
        ctx, tmp_path / "referencia", small, quick=True, instance_counts=(100,), frames=6
    ))
    assert {r["experimento"] for r in actual} >= {"E6", "E7", "E8", "E9", "E10", "E11"}
    assert actual == reference
