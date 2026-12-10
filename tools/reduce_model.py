"""Reduce una malla OBJ/PLY grande a un número de triángulos manejable.

Pensado para modelos que superan los Límites_de_Modelo de `settings.json`
(tamaño, vértices o triángulos) y por eso la app rechaza. Lee la malla sin aplicar
los límites, la decima con OpenMesh o fast-simplification (requirements-3d.txt) en
pasadas sucesivas hasta quedar en `--triangulos` o menos, y escribe un OBJ nuevo con
el Escritor_OBJ del proyecto. El original no se modifica.

Uso:
    .venv\\Scripts\\python.exe tools\\reduce_model.py ENTRADA.obj SALIDA.obj [--triangulos 20000]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scene3d import meshio  # noqa: E402

# fast-simplification reduce como mucho un 99 % por pasada.
_MIN_RATIO = 0.011


def reduce_mesh(mesh, target_triangles: int):
    """Decima `mesh` en pasadas hasta tener como mucho `target_triangles` triángulos."""
    current = mesh
    while current.triangle_count > target_triangles:
        ratio = max(target_triangles / current.triangle_count, _MIN_RATIO)
        nxt = meshio.decimate(current, target_ratio=min(ratio, 0.99))
        if nxt.triangle_count == 0 or nxt.triangle_count >= current.triangle_count:
            break  # la decimación ya no reduce más
        current = nxt
        print(f"  pasada: {current.triangle_count} triángulos")
    return current


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Reduce una malla OBJ/PLY por decimación.")
    parser.add_argument("entrada", type=Path)
    parser.add_argument("salida", type=Path)
    parser.add_argument("--triangulos", type=int, default=20000,
                        help="triángulos máximos de la malla reducida (por defecto 20000)")
    args = parser.parse_args(argv)
    if args.triangulos < 4:
        parser.error("--triangulos debe ser al menos 4")
    if args.salida.suffix.lower() != ".obj":
        parser.error("la salida debe ser un archivo .obj")

    t0 = time.perf_counter()
    print(f"Leyendo {args.entrada} ...")
    try:
        mesh = meshio.load_mesh(args.entrada)
    except meshio.MeshLoadError as exc:
        print(f"No se pudo leer la malla: {exc}", file=sys.stderr)
        return 2
    print(f"  {mesh.vertex_count} vértices, {mesh.triangle_count} triángulos "
          f"({time.perf_counter() - t0:.1f} s)")
    try:
        reduced = reduce_mesh(mesh, args.triangulos)
    except meshio.Missing3DDependencyError as exc:
        print(f"Falta una dependencia opcional 3D: {exc}", file=sys.stderr)
        return 5
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    meshio.write_obj(
        reduced, args.salida,
        name=f"{args.salida.stem} - reducido de {args.entrada.name}",
        license_line=f"derivado de {args.entrada.name}; misma licencia que el original",
    )
    size_mb = args.salida.stat().st_size / 2**20
    print(f"Escrito {args.salida}: {reduced.vertex_count} vértices, "
          f"{reduced.triangle_count} triángulos, {size_mb:.1f} MiB "
          f"({time.perf_counter() - t0:.1f} s en total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
