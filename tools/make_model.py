"""Genera un OBJ CC0 propio en assets/models/ para la ruta de malla externa (R29.7).

La malla se genera proceduralmente (icosfera subdivisión 2), así que es claramente
nuestra y de dominio público (CC0): no usa datos de terceros ni del proyecto Digital
Michelangelo. Sirve para demostrar la carga y la decimación (tarea 40) sin que el
usuario tenga que aportar un archivo.

Uso: .venv\\Scripts\\python.exe tools\\make_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scene3d import meshes

MODELS_DIR = PROJECT_ROOT / "assets" / "models"


def write_obj(mesh: meshes.Mesh, path: Path, name: str) -> None:
    lines = [
        f"# {name} - icosfera procedural (CC0, generada por tools/make_model.py)",
        "# Malla propia de dominio publico; no usa datos de terceros.",
    ]
    for v in mesh.vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for tri in mesh.indices:  # OBJ es 1-based
        lines.append(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    mesh = meshes.icosphere(2)  # 320 triángulos: suficiente para decimar de forma visible
    out = MODELS_DIR / "icosfera_cc0.obj"
    write_obj(mesh, out, "icosfera_cc0")
    print(f"Generado {out} ({mesh.vertex_count} vertices, {mesh.triangle_count} triangulos)")


if __name__ == "__main__":
    main()
