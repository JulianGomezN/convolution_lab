"""Panel lateral con la escena 3D: filas cortas que nunca se cortan (R25.7, R35.3, R40.3)."""

import types
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src import app
from src.scene3d import state3d as s3
from src.scene3d.controller import LoadOutcome

_STATS = {
    "triangles": 812_345_678,
    "draw_calls": 10,
    "instances_per_level": {0: 312_345, 1: 222_222, 2: 111_111, 3: 99_999, 4: 88_888},
    "instances_total": 834_565,
    "instances_culled": 165_435,
    "occlusion_mode": s3.OCCLUSION_CULL,
    "nodes_queried": 1_536,
    "nodes_culled": 1_024,
}


def test_panel_pairs_one_idea_per_row():
    st = s3.State3D(occlusion_mode=s3.OCCLUSION_CULL, bvh_wire=True, bvh_depth=3)
    pairs = dict(s3.panel_pairs(
        st, (1280, 720), 10000, model=("toro_cc0.obj", (12, 12), 2304), stats=_STATS,
        bvh_max_depth=13, nodes_visited=2793, gpu_ms=0.28,
    ))
    assert pairs["Escena"] == "1280x720 · 10.000 inst."
    assert pairs["Modelo"] == "toro_cc0.obj · 12/12 · 2.304 tri"
    assert pairs["LOD"] == "on · por instancia"
    assert pairs["Render"] == "812.345.678 tri · 10 draws"
    assert pairs["Instancias"] == "834.565 dibujadas · 165.435 ocultas"
    assert pairs["Niveles"].startswith("L0 312.345 · L1 222.222")
    assert pairs["BVH"] == "prof 3/13 · alambre on · 2.793 nodos"
    assert pairs["Oclusión"] == "culling · 1.536 consultados · 1.024 ocultos · 165.435 descartadas"
    assert pairs["GPU 2D"] == "0.28 ms"
    off = dict(s3.panel_pairs(s3.State3D(), (64, 48), 5))
    assert off["Render"] == "sin render" and off["Oclusión"] == "apagada (F2)"
    assert "Modelo" not in off


def test_fit_text_never_exceeds_width_and_keeps_data():
    font = app._load_font(12)
    text = "culling · 1.536 consultados · 1.024 ocultos · 165.435 descartadas"
    for width in (60, 120, 236):
        lines = app.fit_text(text, font, width)
        assert all(font.getlength(line) <= width for line in lines)
        if width >= 120:  # cada dato cabe entero: se conservan todos
            assert " · ".join(lines) == text
    long = app.fit_text("un_nombre_de_modelo_larguisimo_sin_espacios_importado.obj", font, 100)
    assert len(long) == 1 and long[0].endswith("…") and font.getlength(long[0]) <= 100


def test_scene3d_panel_fits_width_and_height(monkeypatch):
    frame = np.zeros((720, 1280, 4), dtype=np.uint8)
    scene = types.SimpleNamespace(size=(1280, 720), settings=types.SimpleNamespace(instances=1_000_000))
    a = app.App(frame, Path("escena 3D"), scene=scene)
    assert a.window_size[1] == app.PANEL_MIN_HEIGHT_3D
    a.scene_ctrl = types.SimpleNamespace(
        state3d=s3.State3D(occlusion_mode=s3.OCCLUSION_MEASURE, bvh_wire=True, hysteresis_on=True,
                           camera_mode=True, lod_mode=s3.LOD_MODE_BVH_GROUPS, bvh_depth=15),
        model_name="un_modelo_importado_con_un_nombre_muy_largo_de_verdad.obj",
        catalog_position=lambda: (123, 456),
        base_triangles=499_999,
        source=types.SimpleNamespace(last_stats={**_STATS, "occlusion_mode": s3.OCCLUSION_MEASURE}),
        bvh=types.SimpleNamespace(max_depth=15),
        _last_nodes_visited=17_639,
    )
    a.last_gpu_ms = 12.34
    a.last_model_outcome = LoadOutcome(
        ok=False, name="otro_modelo_roto.obj",
        reason="el modelo tiene 2790689 vértices y el límite es 500000 (model_max_vertices)",
    )
    a.last_drop_message = "Se ignoraron 3 archivos soltados (solo se procesa el primero .obj/.ply)"
    a._init_fonts()

    lines = []
    original = ImageDraw.ImageDraw.text

    def recording(self, xy, text, *args, font=None, **kwargs):
        lines.append((xy[0], text, font))
        return original(self, xy, text, *args, font=font, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", recording)
    _, content_height = a._draw_panel()

    # Cabe en alto con holgura inferior.
    assert content_height + 20 <= a.window_size[1]
    # Ningún texto pasa del filo de acento del panel.
    measure = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    for x, text, font in lines:
        assert x + measure.textlength(text, font=font) <= app.PANEL_WIDTH - 2, text
    texts = " ".join(t for _, t, _ in lines)
    for token in ("se descartarían", "1.536 consultados", "prof 15/15", "123/456", "GPU 2D", "No se cargó"):
        assert token in texts
