"""Etapa de geometría 3D: LOD y volúmenes envolventes (spec escena-3d-lod).

Subsistema nuevo que renderiza una escena 3D con Level of Detail en un framebuffer
fuera de pantalla de tamaño fijo. Su textura de color es la nueva fuente de entrada
del pipeline 2D existente (Processor, display.frag, panel, lupa, capturas), igual que
el vídeo fue una fuente nueva.

La restricción R2 (sin transformaciones geométricas) se relaja de forma acotada SOLO
en este paquete y en shaders/scene3d/ (R18): matrices modelo/vista/proyección, cámara,
rotación y traslación, construidas con numpy. La etapa de imagen 2D no cambia.

Sin culling de ningún tipo (R19): solo LOD. Los volúmenes envolventes miden el tamaño
en pantalla, nunca descartan objetos.
"""

from __future__ import annotations
