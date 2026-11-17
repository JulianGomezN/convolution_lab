"""Efectos de post-proceso sobre el render 3D: contornos cómic y bloom (tareas 35, 36).

Operan sobre el G-buffer del SceneRenderer (color, normales, profundidad; G4) y
reutilizan el quad y run_pass de la etapa de imagen. Los contornos cómic aplican
Sobel sobre profundidad y/o normales (R28.1); el bloom reutiliza el gaussiano
separable 2D existente (blur_1d.frag) con umbral y suma (R28.2). El pipeline Canny
(R28.3) se aplica tal cual sobre la textura de color por el Processor, sin cambios.

Los shaders de contorno/bloom específicos viven en shaders/scene3d/ (post-proceso a
pantalla completa, solo texelFetch, sin matrices). El gaussiano separable es el
shader 2D sin modificar.
"""

from __future__ import annotations

from src import kernels
from src.framebuffers import RenderTarget
from src.render_pass import Quad, run_pass
from src.shader_loader import SHADER_DIR, load_program

SCENE3D_SHADER_DIR = SHADER_DIR / "scene3d"


class SceneEffects:
    """Post-procesos 3D que reutilizan el quad y los shaders 2D donde aplica."""

    def __init__(self, ctx, quad: Quad, size: tuple[int, int]):
        self.ctx = ctx
        self.quad = quad
        self.size = (int(size[0]), int(size[1]))
        self.prog_outline = load_program(
            ctx, "outline.frag", shader_dir=SCENE3D_SHADER_DIR, vert_dir=SHADER_DIR
        )
        self.prog_bloom_threshold = load_program(
            ctx, "bloom_threshold.frag", shader_dir=SCENE3D_SHADER_DIR, vert_dir=SHADER_DIR
        )
        self.prog_bloom_combine = load_program(
            ctx, "bloom_combine.frag", shader_dir=SCENE3D_SHADER_DIR, vert_dir=SHADER_DIR
        )
        # Gaussiano separable 2D EXISTENTE, sin modificar (R28.2).
        self.prog_blur = load_program(ctx, "blur_1d.frag")
        # Targets de trabajo (RGBA8 para que la salida sirva de entrada 2D).
        self._a = RenderTarget.create(ctx, self.size, dtype="f1")
        self._b = RenderTarget.create(ctx, self.size, dtype="f1")
        self._out = RenderTarget.create(ctx, self.size, dtype="f1")

    def outline(
        self,
        color_tex,
        normal_tex,
        depth_tex,
        use_normal: bool = True,
        use_depth: bool = True,
        threshold: float = 0.5,
        edge_color=(0.0, 0.0, 0.0),
    ) -> RenderTarget:
        """Contornos cómic: Sobel sobre profundidad/normales pintado sobre el color (R28.1)."""
        run_pass(
            self.quad,
            self.prog_outline,
            self._out,
            {"u_color": color_tex, "u_normal": normal_tex, "u_depth": depth_tex},
            {
                "u_use_normal": 1 if use_normal else 0,
                "u_use_depth": 1 if use_depth else 0,
                "u_threshold": float(threshold),
                "u_edge_color": tuple(float(c) for c in edge_color),
            },
        )
        return self._out

    def bloom(self, color_tex, threshold: float = 0.7, sigma: float = 3.0,
              intensity: float = 1.0, border: int = 1) -> RenderTarget:
        """Bloom: umbral + gaussiano separable 2D existente + suma (R28.2)."""
        weights = kernels.gaussian_1d(sigma)
        r = (len(weights) - 1) // 2
        # 1) extraer brillo → _a
        run_pass(self.quad, self.prog_bloom_threshold, self._a, {"u_color": color_tex},
                 {"u_threshold": float(threshold)})
        # 2) blur H (_a → _b) y blur V (_b → _a) con el gaussiano separable 2D.
        blur_uniforms = {"u_weights": weights, "u_radius": r, "u_border": border}
        run_pass(self.quad, self.prog_blur, self._b, {"u_src": self._a.texture},
                 {**blur_uniforms, "u_direction": (1, 0)})
        run_pass(self.quad, self.prog_blur, self._a, {"u_src": self._b.texture},
                 {**blur_uniforms, "u_direction": (0, 1)})
        # 3) sumar color + brillo desenfocado → _out
        run_pass(self.quad, self.prog_bloom_combine, self._out,
                 {"u_color": color_tex, "u_bloom": self._a.texture},
                 {"u_intensity": float(intensity)})
        return self._out

    def release(self) -> None:
        self._a.release()
        self._b.release()
        self._out.release()
        self.prog_outline.release()
        self.prog_bloom_threshold.release()
        self.prog_bloom_combine.release()
        self.prog_blur.release()
