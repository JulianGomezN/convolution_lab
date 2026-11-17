"""Reglas propias de los shaders 3D de shaders/scene3d/ (R18.4).

Los shaders 3D usan matrices modelo/vista/proyección legítimamente (relajación
acotada R18), así que NO se les aplican las restricciones 2D de test_constraints.py.
Sí deben respetar el máximo de OpenGL 3.3 core: #version 330 core y ninguna función
posterior a 3.3.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCENE3D_DIR = ROOT / "shaders" / "scene3d"
SCENE3D_SHADERS = sorted(
    p for p in SCENE3D_DIR.iterdir() if p.suffix in (".vert", ".frag", ".glsl")
) if SCENE3D_DIR.is_dir() else []

# Funciones/palabras introducidas después de GLSL 3.30 (OpenGL 3.3) que no deben
# aparecer en los shaders 3D (R18.4, "OpenGL 3.3 core como máximo").
_POST_330 = (
    r"\btexture(Query|Samples)\b",  # GL 4.x
    r"\bimageLoad\b|\bimageStore\b",  # image load/store (GL 4.2)
    r"\bgl_SampleID\b|\bgl_SampleMask\b",
    r"\bbarrier\s*\(",  # compute (GL 4.3)
    r"\blayout\s*\(\s*local_size",  # compute shaders
)


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def test_scene3d_dir_exists():
    assert SCENE3D_DIR.is_dir(), "falta shaders/scene3d/"
    names = {p.name for p in SCENE3D_SHADERS}
    assert {"scene.vert", "scene.frag", "wire.vert", "wire.frag"} <= names


@pytest.mark.parametrize("path", SCENE3D_SHADERS, ids=lambda p: p.name)
def test_scene3d_shaders_are_gl33(path):
    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0].strip() == "#version 330 core", path.name
    code = _strip_comments(text)
    for pattern in _POST_330:
        assert not re.search(pattern, code), f"{path.name}: usa {pattern} (posterior a 3.3)"


@pytest.mark.parametrize("path", SCENE3D_SHADERS, ids=lambda p: p.name)
def test_scene3d_may_use_matrices(path):
    """Los shaders 3D SÍ pueden declarar mat4 (relajación R18); esto lo documenta."""
    # No es una aserción de prohibición: comprobamos que al menos los vertex shaders
    # usan matrices, para dejar constancia de que la relajación está en uso.
    if path.name in ("scene.vert", "wire.vert"):
        assert re.search(r"\bmat[34]\b", path.read_text(encoding="utf-8")), path.name
