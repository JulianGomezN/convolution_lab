"""Render fuera de pantalla de la escena 3D (FBO_Escena) — tarea 25.

El renderer posee el FBO_Escena de tamaño fijo W×H (G1, G3) con tres adjuntos (G4):
color RGBA8 (entrada de la etapa de imagen), normales en punto flotante y
profundidad (z-buffer). Dibuja la escena con instancing (R23.4), iluminación difusa
(R23.3) y una llamada de dibujo instanciada por nivel de LOD (R25.4, se usa desde la
tarea 28). GL_CULL_FACE queda DESACTIVADO de forma fija y documentada (R19.2): sin
culling de ningún tipo (R19), solo LOD.

Las matrices modelo/vista/proyección (relajación acotada R18) se construyen con numpy
(camera.py) y se suben a shaders/scene3d/. moderngl espera las matrices en orden
column-major, así que se transponen al escribirlas.
"""

from __future__ import annotations

import numpy as np

from src.scene3d.meshes import Mesh
from src.shader_loader import SHADER_DIR, load_program

SCENE3D_SHADER_DIR = SHADER_DIR / "scene3d"

# Estado fijo y documentado de las caras traseras (R19.2): desactivado. No depende
# del devanado de las mallas procedurales y no es una variable de experimento (G7).
CULL_FACE_ENABLED = False

# Dirección de la luz difusa en espacio de vista (R23.3). Fija.
LIGHT_DIR = (-0.4, -0.7, -0.6)


def _mat_bytes(m: np.ndarray) -> bytes:
    """Matriz 4x4 numpy (fila-por-fila) → bytes column-major f4 para moderngl."""
    return np.ascontiguousarray(np.asarray(m, dtype="f4").T).tobytes()


class GpuMesh:
    """Malla subida a la GPU: VBO de vértices+normales e IBO de índices."""

    def __init__(self, ctx, mesh: Mesh):
        self.ctx = ctx
        self.triangle_count = mesh.triangle_count
        # Interleaved: posición (3f) + normal (3f) por vértice.
        interleaved = np.hstack([mesh.vertices, mesh.normals]).astype("f4")
        self.vbo = ctx.buffer(np.ascontiguousarray(interleaved).tobytes())
        self.ibo = ctx.buffer(np.ascontiguousarray(mesh.indices.astype("u4")).tobytes())
        self.index_count = int(mesh.indices.size)

    def release(self) -> None:
        self.vbo.release()
        self.ibo.release()


class SceneRenderer:
    """Dibuja la escena 3D en el FBO_Escena y expone sus adjuntos (tarea 25)."""

    def __init__(self, ctx, size: tuple[int, int]):
        self.ctx = ctx
        self.size = (int(size[0]), int(size[1]))
        w, h = self.size
        import moderngl

        # Adjuntos del G-buffer (G4).
        self.color_tex = ctx.texture((w, h), 4, dtype="f1")  # RGBA8: entrada 2D
        self.color_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.normal_tex = ctx.texture((w, h), 4, dtype="f4")  # normales (punto flotante)
        self.normal_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth_tex = ctx.depth_texture((w, h))  # z-buffer (R23.2)
        self.fbo = ctx.framebuffer(
            color_attachments=[self.color_tex, self.normal_tex],
            depth_attachment=self.depth_tex,
        )
        self.prog = load_program(
            ctx, "scene.frag", vert_name="scene.vert", shader_dir=SCENE3D_SHADER_DIR
        )
        self.prog_wire = load_program(
            ctx, "wire.frag", vert_name="wire.vert", shader_dir=SCENE3D_SHADER_DIR
        )
        self._identity = np.eye(4, dtype="f4")
        self._gpu_meshes: dict[int, GpuMesh] = {}
        self._instance_buffers: list = []
        self._vaos: list = []
        self._wire_buffers: list = []
        self._wire_vaos: list = []

    # -- mallas ----------------------------------------------------------

    def upload_mesh(self, key: int, mesh: Mesh) -> GpuMesh:
        """Sube (una vez) la malla de un nivel y la cachea por clave."""
        if key not in self._gpu_meshes:
            self._gpu_meshes[key] = GpuMesh(self.ctx, mesh)
        return self._gpu_meshes[key]

    # -- render ----------------------------------------------------------

    def _make_vao(self, gpu_mesh: GpuMesh, instance_buf):
        """VAO con geometría (vbo) y atributos por instancia (mat4 modelo + nivel)."""
        content = [
            (gpu_mesh.vbo, "3f 3f", "in_pos", "in_normal"),
            (instance_buf, "16f 1f/i", "in_model", "in_level"),
        ]
        return self.ctx.vertex_array(self.prog, content, index_buffer=gpu_mesh.ibo)

    def render(
        self,
        groups: list[tuple[GpuMesh, np.ndarray, np.ndarray]],
        view: np.ndarray,
        proj: np.ndarray,
        level_view: bool = False,
        level_colors: np.ndarray | None = None,
        clear_color: tuple[float, float, float, float] = (0.06, 0.07, 0.10, 1.0),
    ) -> dict:
        """Dibuja una llamada instanciada por grupo (nivel) y devuelve estadísticas (R25.4, R25.7).

        `groups`: lista de (gpu_mesh, models, levels) donde `models` es (I, 4, 4) float
        (matriz modelo por instancia) y `levels` es (I,) con el índice de nivel. Cada
        grupo es una sola llamada de dibujo instanciada (una por nivel). Sin culling:
        se dibujan todas las instancias de cada grupo (R19.4).
        """
        import moderngl

        self.ctx.enable(moderngl.DEPTH_TEST)
        if CULL_FACE_ENABLED:
            self.ctx.enable(moderngl.CULL_FACE)
        else:
            self.ctx.disable(moderngl.CULL_FACE)

        self.fbo.use()
        self.ctx.viewport = (0, 0, *self.size)
        self.fbo.clear(*clear_color)

        self.prog["u_view"].write(_mat_bytes(view))
        self.prog["u_proj"].write(_mat_bytes(proj))
        if "u_light_dir" in self.prog:
            self.prog["u_light_dir"].value = LIGHT_DIR
        if "u_level_view" in self.prog:
            self.prog["u_level_view"].value = 1 if level_view else 0

        # Limpiar VAOs y buffers de instancia del frame anterior.
        self._release_frame()

        triangles = 0
        draw_calls = 0
        instances_per_level: dict[int, int] = {}
        for gpu_mesh, models, levels in groups:
            n = len(models)
            if n == 0:
                continue
            inst = self._pack_instances(models, levels)
            buf = self.ctx.buffer(inst.tobytes())
            self._instance_buffers.append(buf)
            if level_view and level_colors is not None and len(levels) > 0:
                lvl = int(levels[0])
                if "u_level_color" in self.prog:
                    self.prog["u_level_color"].value = tuple(
                        float(c) for c in level_colors[lvl % len(level_colors)]
                    )
            vao = self._make_vao(gpu_mesh, buf)
            self._vaos.append(vao)
            vao.render(moderngl.TRIANGLES, instances=n)
            triangles += gpu_mesh.triangle_count * n
            draw_calls += 1
            for lvl in np.unique(levels):
                instances_per_level[int(lvl)] = instances_per_level.get(int(lvl), 0) + int(
                    np.sum(levels == lvl)
                )
        return {
            "triangles": triangles,
            "draw_calls": draw_calls,
            "instances_per_level": instances_per_level,
            "instances_total": sum(instances_per_level.values()),
        }

    def render_wireframe(
        self,
        segments_world: np.ndarray,
        view: np.ndarray,
        proj: np.ndarray,
        color: tuple[float, float, float] = (1.0, 0.9, 0.2),
        line_width: float = 2.0,
    ) -> None:
        """Dibuja segmentos de línea (coordenadas de mundo) sobre el FBO (R26.6, C).

        Se llama tras `render()`: el FBO ya tiene la escena y su z-buffer. Para que el
        alambre sea legible y no quede sepultado entre la geometría (C), se dibuja como
        superposición de depuración: con DEPTH_TEST DESACTIVADO (las líneas siempre se
        ven sobre los objetos, técnica estándar en GL 3.3 core y robusta en GPU
        integrada), con un ancho de línea mayor y con el color plano brillante del
        shader de alambre (sin iluminar). `u_model` es la identidad porque los
        segmentos ya vienen en coordenadas de mundo.
        """
        import moderngl

        seg = np.ascontiguousarray(np.asarray(segments_world, dtype="f4"))
        if seg.size == 0:
            return
        self.fbo.use()
        self.ctx.viewport = (0, 0, *self.size)
        # Superposición: sin test de profundidad para que el alambre no quede oculto
        # tras la geometría (C). Se restaura DEPTH_TEST para el resto del pipeline.
        self.ctx.disable(moderngl.DEPTH_TEST)
        prev_line_width = self.ctx.line_width
        try:
            self.ctx.line_width = float(line_width)
        except Exception:
            # Algunos drivers de GPU integrada limitan el ancho de línea; no es crítico.
            pass
        self.prog_wire["u_view"].write(_mat_bytes(view))
        self.prog_wire["u_proj"].write(_mat_bytes(proj))
        self.prog_wire["u_model"].write(_mat_bytes(self._identity))
        if "u_wire_color" in self.prog_wire:
            self.prog_wire["u_wire_color"].value = color
        buf = self.ctx.buffer(seg.tobytes())
        self._wire_buffers.append(buf)
        vao = self.ctx.vertex_array(self.prog_wire, [(buf, "3f", "in_pos")])
        self._wire_vaos.append(vao)
        vao.render(moderngl.LINES, vertices=len(seg))
        try:
            self.ctx.line_width = prev_line_width
        except Exception:
            pass
        self.ctx.enable(moderngl.DEPTH_TEST)

    @staticmethod
    def _pack_instances(models: np.ndarray, levels: np.ndarray) -> np.ndarray:
        """Empaqueta (I,4,4) modelos (column-major) + (I,) niveles en filas de 17 floats."""
        models = np.asarray(models, dtype="f4")
        levels = np.asarray(levels, dtype="f4").reshape(-1, 1)
        i = len(models)
        # Transponer cada matriz a column-major para que coincida con mat4 de GLSL.
        cm = np.transpose(models, (0, 2, 1)).reshape(i, 16)
        return np.ascontiguousarray(np.hstack([cm, levels]).astype("f4"))

    def read_color(self) -> np.ndarray:
        """Color del FBO como H×W×4 uint8, fila 0 arriba (D2, R22.7)."""
        w, h = self.size
        data = self.fbo.read(viewport=(0, 0, w, h), components=4, dtype="f1", attachment=0)
        return np.frombuffer(data, dtype=np.uint8).reshape(h, w, 4).copy()

    # -- liberación ------------------------------------------------------

    def _release_frame(self) -> None:
        for vao in self._vaos:
            vao.release()
        self._vaos.clear()
        for buf in self._instance_buffers:
            buf.release()
        self._instance_buffers.clear()
        for vao in self._wire_vaos:
            vao.release()
        self._wire_vaos.clear()
        for buf in self._wire_buffers:
            buf.release()
        self._wire_buffers.clear()

    def release(self) -> None:
        self._release_frame()
        for gm in self._gpu_meshes.values():
            gm.release()
        self._gpu_meshes.clear()
        self.fbo.release()
        self.color_tex.release()
        self.normal_tex.release()
        self.depth_tex.release()
        self.prog.release()
        self.prog_wire.release()
