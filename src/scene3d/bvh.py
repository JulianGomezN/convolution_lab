"""Jerarquía de volúmenes envolventes (BVH) sobre las instancias (Fase 10, tareas 45–52).

Árbol binario sobre las N instancias de la escena, construido con la heurística de
área de superficie (SAH) por bins (R33.1). Estructura plana en numpy: cada nodo cubre
el tramo contiguo `order[start:start+count]` de una permutación de las instancias.
Los hijos se crean siempre después que su padre (índice mayor), así que recorrer los
índices al revés calcula cualquier cosa de abajo arriba.

Cada nodo tiene tres volúmenes (esfera, AABB y OBB, `node_volumes`) que contienen los
volúmenes de todas sus instancias (R33.3); la tecla T elige el activo.

Usos (G17): decidir el Nivel_de_LOD y organizar la visualización. **Nunca descarta**:
todo Corte_BVH cubre las N instancias y la suma de instancias por nivel es N (R19).

- `select_levels_exact`: mismo resultado que `scene.select_levels` (fuerza bruta),
  pero asigna un nivel común a nodos enteros cuando las cotas de su tamaño proyectado
  (o distancia) caen en un solo nivel (R34.2).
- `select_levels_groups`: HLOD sencillo; baja mientras el volumen activo del nodo se
  vea mayor que `group_px` y asigna a todo el nodo de corte el nivel de su grupo (R34.3).

Los recorridos son por frentes (un nivel del árbol por iteración) y vectorizados con
numpy; son deterministas con la misma cámara (R34.5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.scene3d import lod, volumes
from src.scene3d.volumes import AABB, OBB, Sphere

KIND_SPHERE, KIND_AABB, KIND_OBB = "esfera", "aabb", "obb"
KINDS = (KIND_SPHERE, KIND_AABB, KIND_OBB)

# Una hoja que la SAH no consigue mejorar solo se acepta hasta este múltiplo del
# tamaño de hoja; por encima se parte igualmente (acota hojas y coste de recorrido).
_MAX_LEAF_FACTOR = 4
# Holgura relativa de las cotas del modo exacto frente al redondeo en coma flotante.
_EPS = 1e-9


@dataclass(frozen=True)
class BVH:
    """BVH plana. Arrays por nodo (M nodos) y la permutación `order` (N)."""

    order: np.ndarray  # (N,) int64: instancias ordenadas por tramos de nodo
    left: np.ndarray  # (M,) int64, -1 en hojas
    right: np.ndarray  # (M,) int64, -1 en hojas
    start: np.ndarray  # (M,) int64
    count: np.ndarray  # (M,) int64
    depth: np.ndarray  # (M,) int64 (raíz = 0)
    bmin: np.ndarray  # (M, 3) AABB del nodo (unión de las AABB de sus instancias)
    bmax: np.ndarray  # (M, 3)
    cmin: np.ndarray  # (M, 3) AABB de los centros de sus instancias (modo exacto)
    cmax: np.ndarray  # (M, 3)
    rmin: np.ndarray  # (M,) radio mínimo de sus instancias
    rmax: np.ndarray  # (M,) radio máximo
    rmean: np.ndarray  # (M,) radio medio (modo por grupos)
    leaf_size: int
    bins: int

    @property
    def n_nodes(self) -> int:
        return int(len(self.start))

    @property
    def n_instances(self) -> int:
        return int(len(self.order))

    @property
    def is_leaf(self) -> np.ndarray:
        return self.left < 0

    @property
    def max_depth(self) -> int:
        return int(self.depth.max())

    def node_instances(self, node: int) -> np.ndarray:
        s = int(self.start[node])
        return self.order[s : s + int(self.count[node])]


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenación de arange(start, start+count) para cada par (vectorizado)."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offs = np.repeat(np.asarray(starts, dtype=np.int64) - np.cumsum(counts) + counts, counts)
    return offs + np.arange(total, dtype=np.int64)


def _best_sah_split(cent: np.ndarray, mins: np.ndarray, maxs: np.ndarray, bins: int):
    """Mejor corte SAH por bins sobre los centros. Devuelve (coste, eje, máscara izq.).

    coste = A(L)·n_L + A(R)·n_R. Desempate estable: eje y corte más bajos (el primer
    mínimo de argmin). Devuelve coste inf si ningún eje tiene extensión.
    """
    lo = cent.min(axis=0)
    ext = cent.max(axis=0) - lo
    best = (math.inf, -1, -1)
    best_bin_idx = None
    for axis in range(3):
        if ext[axis] <= 0.0:
            continue
        b = ((cent[:, axis] - lo[axis]) * (bins / ext[axis])).astype(np.int64)
        np.clip(b, 0, bins - 1, out=b)
        bmin = np.full((bins, 3), np.inf)
        bmax = np.full((bins, 3), -np.inf)
        np.minimum.at(bmin, b, mins)
        np.maximum.at(bmax, b, maxs)
        cnt = np.bincount(b, minlength=bins)
        lmin = np.minimum.accumulate(bmin, axis=0)[:-1]
        lmax = np.maximum.accumulate(bmax, axis=0)[:-1]
        rmin = np.minimum.accumulate(bmin[::-1], axis=0)[::-1][1:]
        rmax = np.maximum.accumulate(bmax[::-1], axis=0)[::-1][1:]
        nl = np.cumsum(cnt)[:-1]
        nr = len(cent) - nl
        valid = (nl > 0) & (nr > 0)
        if not valid.any():
            continue
        with np.errstate(invalid="ignore"):
            al = volumes.surface_area(np.where(valid[:, None], lmin, 0.0), np.where(valid[:, None], lmax, 0.0))
            ar = volumes.surface_area(np.where(valid[:, None], rmin, 0.0), np.where(valid[:, None], rmax, 0.0))
        cost = np.where(valid, al * nl + ar * nr, np.inf)
        k = int(np.argmin(cost))
        if cost[k] < best[0]:
            best = (float(cost[k]), axis, k)
            best_bin_idx = b
    if best[1] < 0:
        return math.inf, -1, None
    return best[0], best[1], best_bin_idx <= best[2]


def build_sah(centers, inst_aabbs, radii=None, leaf_size: int = 8, bins: int = 12) -> BVH:
    """Construye la BVH con SAH por bins sobre los centros de las instancias (R33.1).

    `inst_aabbs` = (mins (N,3), maxs (N,3)) de las instancias en mundo; `radii` (N,)
    son los radios de instancia del LOD (por defecto, la media diagonal de su AABB).
    Hoja si `count <= leaf_size`, si todos los centros coinciden, o si partir no mejora
    el coste SAH y `count <= 4·leaf_size`. Pila explícita, sin recursión. Determinista
    (R33.4).
    """
    cent = np.asarray(centers, dtype=np.float64)
    if cent.ndim != 2 or cent.shape[1] != 3 or len(cent) == 0:
        raise ValueError("centers debe tener forma (N, 3) con N >= 1")
    mins = np.asarray(inst_aabbs[0], dtype=np.float64)
    maxs = np.asarray(inst_aabbs[1], dtype=np.float64)
    n = len(cent)
    if mins.shape != (n, 3) or maxs.shape != (n, 3):
        raise ValueError("inst_aabbs debe ser (mins (N,3), maxs (N,3))")
    if radii is None:
        rad = 0.5 * np.linalg.norm(maxs - mins, axis=1)
    else:
        rad = np.asarray(radii, dtype=np.float64).reshape(-1)
        if len(rad) != n:
            raise ValueError("radii debe tener N elementos")
    if int(leaf_size) < 1 or int(bins) < 2:
        raise ValueError("leaf_size debe ser >= 1 y bins >= 2")
    leaf_size, bins = int(leaf_size), int(bins)

    order = np.arange(n, dtype=np.int64)
    cols = {k: [] for k in ("left", "right", "start", "count", "depth")}
    vecs = {k: [] for k in ("bmin", "bmax", "cmin", "cmax")}
    rads = {k: [] for k in ("rmin", "rmax", "rmean")}

    def new_node(start: int, count: int, depth: int) -> int:
        idx = order[start : start + count]
        cols["left"].append(-1)
        cols["right"].append(-1)
        cols["start"].append(start)
        cols["count"].append(count)
        cols["depth"].append(depth)
        vecs["bmin"].append(mins[idx].min(axis=0))
        vecs["bmax"].append(maxs[idx].max(axis=0))
        vecs["cmin"].append(cent[idx].min(axis=0))
        vecs["cmax"].append(cent[idx].max(axis=0))
        r = rad[idx]
        rads["rmin"].append(float(r.min()))
        rads["rmax"].append(float(r.max()))
        rads["rmean"].append(float(r.mean()))
        return len(cols["start"]) - 1

    stack = [new_node(0, n, 0)]
    while stack:
        node = stack.pop()
        start, count, depth = cols["start"][node], cols["count"][node], cols["depth"][node]
        if count <= leaf_size:
            continue
        idx = order[start : start + count]
        c = cent[idx]
        cost, axis, mask = _best_sah_split(c, mins[idx], maxs[idx], bins)
        if axis < 0:
            continue  # todos los centros coinciden: no se puede partir
        leaf_cost = float(volumes.surface_area(vecs["bmin"][node], vecs["bmax"][node])) * count
        if cost >= leaf_cost and count <= _MAX_LEAF_FACTOR * leaf_size:
            continue  # partir no mejora el coste SAH
        n_left = int(mask.sum())
        if n_left == 0 or n_left == count:  # salvaguarda: mediana del eje más largo
            ext = c.max(axis=0) - c.min(axis=0)
            ax = int(np.argmax(ext))
            srt = np.argsort(c[:, ax], kind="stable")
            mask = np.zeros(count, dtype=bool)
            mask[srt[: count // 2]] = True
            n_left = count // 2
        # Partición estable del tramo: primero los de la izquierda.
        order[start : start + count] = np.concatenate([idx[mask], idx[~mask]])
        lft = new_node(start, n_left, depth + 1)
        rgt = new_node(start + n_left, count - n_left, depth + 1)
        cols["left"][node] = lft
        cols["right"][node] = rgt
        stack.append(rgt)
        stack.append(lft)

    return BVH(
        order=order,
        **{k: np.asarray(v, dtype=np.int64) for k, v in cols.items()},
        **{k: np.asarray(v, dtype=np.float64).reshape(-1, 3) for k, v in vecs.items()},
        **{k: np.asarray(v, dtype=np.float64) for k, v in rads.items()},
        leaf_size=leaf_size,
        bins=bins,
    )


def build_for_instances(instances, base_volumes: dict, leaf_size: int = 8, bins: int = 12):
    """Construye la BVH y los volúmenes de nodo de los tres tipos para una escena.

    `base_volumes` = {kind: Sphere/AABB/OBB de la malla base}. Devuelve
    (bvh, {kind: NodeVolumes}).
    """
    centers, scales = instances.centers, instances.scales
    inst = {
        KIND_SPHERE: volumes.instance_volumes(base_volumes[KIND_SPHERE], centers, scales),
        KIND_AABB: volumes.instance_volumes(base_volumes[KIND_AABB], centers, scales),
        KIND_OBB: volumes.instance_volumes(base_volumes[KIND_OBB], centers, scales),
    }
    tree = build_sah(
        centers, inst[KIND_AABB], radii=instances.radii(), leaf_size=leaf_size, bins=bins
    )
    vols = {kind: node_volumes(tree, inst[kind], kind) for kind in KINDS}
    return tree, vols


# --- volúmenes de nodo (tarea 46; R33.3) --------------------------------


@dataclass(frozen=True)
class NodeVolumes:
    """Volumen de un tipo para cada nodo de la BVH (arrays de M nodos)."""

    kind: str
    centers: np.ndarray  # (M, 3)
    eff_radius: np.ndarray  # (M,) radio efectivo (R26.5) para el tamaño proyectado
    volume: np.ndarray  # (M,)
    radii: np.ndarray | None = None  # esfera: (M,)
    mins: np.ndarray | None = None  # AABB: (M, 3)
    maxs: np.ndarray | None = None
    axes: np.ndarray | None = None  # OBB: (M, 3, 3) filas = ejes
    halves: np.ndarray | None = None  # OBB: (M, 3)

    def get(self, i: int):
        """Volumen del nodo i como Sphere / AABB / OBB."""
        if self.kind == KIND_SPHERE:
            return Sphere(center=self.centers[i].copy(), radius=float(self.radii[i]))
        if self.kind == KIND_AABB:
            return AABB(min=self.mins[i].copy(), max=self.maxs[i].copy())
        return OBB(center=self.centers[i].copy(), axes=self.axes[i].copy(), half_extents=self.halves[i].copy())


def _leaf_of_slot(tree: BVH) -> np.ndarray:
    """Índice de hoja de cada posición de `order` (N,)."""
    leaves = np.nonzero(tree.is_leaf)[0]
    slot = np.empty(tree.n_instances, dtype=np.int64)
    slot[_ranges(tree.start[leaves], tree.count[leaves])] = np.repeat(leaves, tree.count[leaves])
    return slot


def node_volumes(tree: BVH, inst_vols, kind: str) -> NodeVolumes:
    """Volumen `kind` de cada nodo, de abajo arriba (O(N)) (R33.3).

    - AABB: unión de las AABB de sus instancias (= de sus hijos).
    - Esfera: hojas = esfera centrada en el centro de la AABB de los centros de sus
      esferas que contiene todas ellas; internos = `merge_spheres` de sus dos hijas.
    - OBB: hojas = PCA (`volumes.obb`) sobre las 8 esquinas de cada OBB de instancia;
      internos = PCA sobre las 16 esquinas de las dos OBB hijas.
    """
    m = tree.n_nodes
    leaf_mask = tree.is_leaf
    leaves = np.nonzero(leaf_mask)[0]
    if kind == KIND_AABB:
        lo, hi = (np.asarray(a, dtype=np.float64) for a in inst_vols)
        mins = np.empty((m, 3))
        maxs = np.empty((m, 3))
        for i in leaves:
            idx = tree.node_instances(i)
            mins[i] = lo[idx].min(axis=0)
            maxs[i] = hi[idx].max(axis=0)
        for i in range(m - 1, -1, -1):
            if not leaf_mask[i]:
                a, b = tree.left[i], tree.right[i]
                mins[i] = np.minimum(mins[a], mins[b])
                maxs[i] = np.maximum(maxs[a], maxs[b])
        ext = maxs - mins
        return NodeVolumes(
            kind=kind, centers=0.5 * (mins + maxs), eff_radius=0.5 * np.linalg.norm(ext, axis=1),
            volume=np.prod(ext, axis=1), mins=mins, maxs=maxs,
        )
    if kind == KIND_SPHERE:
        sc, sr = np.asarray(inst_vols[0], dtype=np.float64), np.asarray(inst_vols[1], dtype=np.float64)
        centers = np.empty((m, 3))
        radii = np.empty(m)
        for i in leaves:
            idx = tree.node_instances(i)
            c = 0.5 * (sc[idx].min(axis=0) + sc[idx].max(axis=0))
            centers[i] = c
            radii[i] = float(np.max(np.linalg.norm(sc[idx] - c, axis=1) + sr[idx]))
        for i in range(m - 1, -1, -1):
            if not leaf_mask[i]:
                a, b = tree.left[i], tree.right[i]
                s = volumes.merge_spheres(Sphere(centers[a], radii[a]), Sphere(centers[b], radii[b]))
                centers[i] = s.center
                radii[i] = s.radius
        return NodeVolumes(
            kind=kind, centers=centers, eff_radius=radii.copy(),
            volume=4.0 / 3.0 * np.pi * radii**3, radii=radii,
        )
    if kind == KIND_OBB:
        oc, oa, oh = inst_vols
        corners_all = volumes.obb_corners_batch(oc, oa, oh)  # (N, 8, 3)
        centers = np.empty((m, 3))
        axes = np.empty((m, 3, 3))
        halves = np.empty((m, 3))
        for i in leaves:
            box = volumes.obb(corners_all[tree.node_instances(i)].reshape(-1, 3))
            centers[i], axes[i], halves[i] = box.center, box.axes, box.half_extents
        for i in range(m - 1, -1, -1):
            if not leaf_mask[i]:
                a, b = tree.left[i], tree.right[i]
                pts = volumes.obb_corners_batch(centers[[a, b]], axes[[a, b]], halves[[a, b]]).reshape(-1, 3)
                box = volumes.obb(pts)
                centers[i], axes[i], halves[i] = box.center, box.axes, box.half_extents
        return NodeVolumes(
            kind=kind, centers=centers, eff_radius=np.linalg.norm(halves, axis=1),
            volume=np.prod(2.0 * halves, axis=1), axes=axes, halves=halves,
        )
    raise ValueError(f"tipo de volumen desconocido: {kind!r}")


# --- estadísticas (tarea 46; R33.5) -------------------------------------


def sah_cost(tree: BVH) -> float:
    """Coste SAH del árbol: Σ internos A(n)/A(raíz) + Σ hojas A(n)/A(raíz)·count(n)."""
    area = volumes.surface_area(tree.bmin, tree.bmax)
    root = float(area[0]) if area[0] > 0.0 else 1.0
    leaf = tree.is_leaf
    return float(area[~leaf].sum() / root + (area[leaf] * tree.count[leaf]).sum() / root)


def bvh_stats(tree: BVH, vols: dict | None = None) -> dict:
    """Estadísticas de la BVH (R33.5) y solapamiento por tipo de volumen.

    Solapamiento de un tipo = media en los nodos internos de
    (vol(hijo izq.) + vol(hijo der.)) / vol(padre). Para AABB también la fracción
    media de intersección entre hermanos vol(L∩R)/vol(padre).
    """
    leaf = tree.is_leaf
    stats = {
        "nodos": tree.n_nodes,
        "hojas": int(leaf.sum()),
        "internos": int((~leaf).sum()),
        "profundidad_max": tree.max_depth,
        "hoja_media": float(tree.count[leaf].mean()),
        "coste_sah": sah_cost(tree),
    }
    internal = np.nonzero(~leaf)[0]
    for kind, nv in (vols or {}).items():
        if len(internal) == 0:
            stats[f"solapamiento_{kind}"] = 0.0
            continue
        pv = np.maximum(nv.volume[internal], 1e-300)
        ratio = (nv.volume[tree.left[internal]] + nv.volume[tree.right[internal]]) / pv
        stats[f"solapamiento_{kind}"] = float(ratio.mean())
        if kind == KIND_AABB:
            a, b = tree.left[internal], tree.right[internal]
            inter = np.maximum(np.minimum(nv.maxs[a], nv.maxs[b]) - np.maximum(nv.mins[a], nv.mins[b]), 0.0)
            stats["interseccion_hermanos_aabb"] = float((np.prod(inter, axis=1) / pv).mean())
    return stats


def describe(tree: BVH) -> str:
    """Resumen de una línea para `describe()` y la consola (R35.3)."""
    s = bvh_stats(tree)
    return (
        f"BVH (SAH, {tree.bins} bins, hoja <= {tree.leaf_size}): {s['nodos']} nodos, "
        f"{s['hojas']} hojas, profundidad {s['profundidad_max']}, "
        f"hoja media {s['hoja_media']:.1f}, coste SAH {s['coste_sah']:.1f}"
    )


# --- selección de nivel con la BVH (tareas 48–49; R34) ------------------


def _brute_levels(instances, idx, eye, fov_y_deg, fbo_height, thresholds, by_size, prev, band, k):
    """Misma fórmula que `scene.select_levels`, aplicada a las instancias `idx`."""
    d = np.linalg.norm(instances.centers[idx].astype(np.float64) - eye[None, :], axis=1)
    if by_size:
        r = instances.radii()[idx].astype(np.float64) * k
        px = lod.projected_size(r, d, fov_y_deg, fbo_height)
        if band > 0.0 and prev is not None:
            return lod.select_with_hysteresis(px, thresholds, prev[idx], band)
        return lod.select_by_size(px, thresholds)
    return lod.select_by_distance(d, thresholds)


def _box_distance_bounds(eye: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """Distancia mínima y máxima del ojo a cajas (M,3) (0 si el ojo está dentro)."""
    nearest = np.clip(eye[None, :], lo, hi)
    dmin = np.linalg.norm(nearest - eye[None, :], axis=1)
    far = np.maximum(np.abs(lo - eye[None, :]), np.abs(hi - eye[None, :]))
    dmax = np.linalg.norm(far, axis=1)
    return dmin, dmax


def select_levels_exact(
    tree: BVH,
    instances,
    camera,
    fbo_height: int,
    thresholds,
    n_levels: int,
    by_size: bool = True,
    prev_levels: np.ndarray | None = None,
    hysteresis_band: float = 0.0,
    effective_radius_scale: float = 1.0,
):
    """Nivel por instancia idéntico a `scene.select_levels`, recorriendo la BVH (R34.2).

    Para cada nodo, la distancia de sus instancias al ojo está en [dmin, dmax] (cotas
    de la caja de centros) y su radio en [rmin, rmax], así que su tamaño proyectado
    está en [H·rmin·k/(dmax·t), H·rmax·k/(dmin·t)]. La selección es monótona, así que
    si los dos extremos dan el mismo nivel, ese es el de todo el tramo y no se baja
    más. En las hojas se calcula por instancia. Con histéresis el nivel depende del
    nivel previo de cada instancia, por lo que se baja siempre hasta las hojas.

    Devuelve (levels (N,) int64, nodos visitados).
    """
    n = tree.n_instances
    levels = np.zeros(n, dtype=np.int64)
    eye = np.asarray(camera.eye(), dtype=np.float64)
    thr = np.asarray(thresholds, dtype=np.float64)
    hyst = hysteresis_band > 0.0 and prev_levels is not None
    prev = np.asarray(prev_levels, dtype=np.int64) if hyst else None
    k = float(effective_radius_scale)
    t = math.tan(math.radians(camera.fov_y_deg) / 2.0)
    top = n_levels - 1

    frontier = np.zeros(1, dtype=np.int64)
    visited = 0
    leaf_nodes = []
    while len(frontier):
        visited += len(frontier)
        is_leaf = tree.is_leaf[frontier]
        leaf_nodes.append(frontier[is_leaf])
        inner = frontier[~is_leaf]
        if len(inner) == 0:
            break
        if hyst:
            uniform = np.zeros(len(inner), dtype=bool)
        else:
            dmin, dmax = _box_distance_bounds(eye, tree.cmin[inner], tree.cmax[inner])
            dmin = dmin * (1.0 - _EPS)
            dmax = dmax * (1.0 + _EPS)
            if by_size:
                d_lo = np.maximum(dmin, 1e-9)
                px_hi = fbo_height * tree.rmax[inner] * k / (d_lo * t) * (1.0 + _EPS)
                px_lo = fbo_height * tree.rmin[inner] * k / (np.maximum(dmax, 1e-9) * t) * (1.0 - _EPS)
                lv_a = np.minimum(lod.select_by_size(px_hi, thr), top)
                lv_b = np.minimum(lod.select_by_size(px_lo, thr), top)
            else:
                lv_a = np.minimum(lod.select_by_distance(dmin, thr), top)
                lv_b = np.minimum(lod.select_by_distance(dmax, thr), top)
            uniform = lv_a == lv_b
            if uniform.any():
                un = inner[uniform]
                slots = _ranges(tree.start[un], tree.count[un])
                levels[tree.order[slots]] = np.repeat(lv_a[uniform], tree.count[un])
        rest = inner[~uniform]
        frontier = np.concatenate([tree.left[rest], tree.right[rest]])
        frontier.sort()

    leaves = np.concatenate(leaf_nodes) if leaf_nodes else np.zeros(0, dtype=np.int64)
    if len(leaves):
        idx = tree.order[_ranges(tree.start[leaves], tree.count[leaves])]
        lv = _brute_levels(
            instances, idx, eye, camera.fov_y_deg, fbo_height, thr, by_size, prev, hysteresis_band, k
        )
        levels[idx] = lv
    return np.clip(levels, 0, top).astype(np.int64), int(visited)


def select_levels_groups(
    tree: BVH,
    vols: NodeVolumes,
    instances,
    camera,
    fbo_height: int,
    thresholds,
    n_levels: int,
    group_px: float,
    by_size: bool = True,
    prev_levels: np.ndarray | None = None,
    hysteresis_band: float = 0.0,
    effective_radius_scale: float = 1.0,
):
    """HLOD sencillo: nivel común por nodo de corte (R34.3).

    Baja mientras el tamaño proyectado del volumen activo del nodo supere `group_px`
    y no sea hoja. En cada nodo de corte, px_g = H·r̄·k/(d·t) (r̄ radio medio de sus
    instancias, d distancia del ojo al centro del volumen) da el nivel (o d, en modo
    distancia) que reciben todas sus instancias; con histéresis la banda se aplica
    por instancia con ese px_g. El corte cubre las N instancias (G17).

    Devuelve (levels (N,) int64, nodos del corte (C,) int64).
    """
    n = tree.n_instances
    eye = np.asarray(camera.eye(), dtype=np.float64)
    thr = np.asarray(thresholds, dtype=np.float64)
    fov = camera.fov_y_deg
    k = float(effective_radius_scale)

    frontier = np.zeros(1, dtype=np.int64)
    cut_parts = []
    while len(frontier):
        d = np.linalg.norm(vols.centers[frontier] - eye[None, :], axis=1)
        px = lod.projected_size(vols.eff_radius[frontier], d, fov, fbo_height)
        descend = (px > group_px) & ~tree.is_leaf[frontier]
        cut_parts.append(frontier[~descend])
        go = frontier[descend]
        frontier = np.concatenate([tree.left[go], tree.right[go]])
        frontier.sort()
    cut = np.sort(np.concatenate(cut_parts))

    d_node = np.linalg.norm(vols.centers[cut] - eye[None, :], axis=1)
    counts = tree.count[cut]
    slots = _ranges(tree.start[cut], counts)
    idx = tree.order[slots]
    if by_size:
        px_g = lod.projected_size(tree.rmean[cut] * k, d_node, fov, fbo_height)
        px_inst = np.repeat(px_g, counts)
        if hysteresis_band > 0.0 and prev_levels is not None:
            prev = np.asarray(prev_levels, dtype=np.int64)[idx]
            lv = lod.select_with_hysteresis(px_inst, thr, prev, hysteresis_band)
        else:
            lv = lod.select_by_size(px_inst, thr)
    else:
        lv = np.repeat(lod.select_by_distance(d_node, thr), counts)
    levels = np.zeros(n, dtype=np.int64)
    levels[idx] = lv
    return np.clip(levels, 0, n_levels - 1).astype(np.int64), cut


# --- alambre por profundidad (tarea 52; R35.2) --------------------------

WIRE_MAX_NODES = 2048
_SPHERE_TEMPLATE = volumes.sphere_wire(Sphere(center=np.zeros(3), radius=1.0)).astype(np.float64)
_EDGE_IDX = np.asarray(volumes.BOX_EDGES, dtype=np.int64).reshape(-1)


def nodes_at_depth(tree: BVH, depth: int) -> np.ndarray:
    """Nodos de profundidad `depth` más las hojas menos profundas.

    Es el corte del árbol a esa profundidad: sus tramos cubren las N instancias.
    """
    d = int(depth)
    return np.nonzero((tree.depth == d) | (tree.is_leaf & (tree.depth < d)))[0]


def wire_segments_for_nodes(vols: NodeVolumes, nodes) -> np.ndarray:
    """Segmentos (2E·len(nodes), 3) float32 del volumen de cada nodo (para LINES)."""
    nodes = np.asarray(nodes, dtype=np.int64)
    if len(nodes) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if vols.kind == KIND_SPHERE:
        pts = vols.centers[nodes][:, None, :] + vols.radii[nodes][:, None, None] * _SPHERE_TEMPLATE[None]
        return pts.reshape(-1, 3).astype(np.float32)
    if vols.kind == KIND_AABB:
        corners = volumes.aabb_corners_batch(vols.mins[nodes], vols.maxs[nodes])
    else:
        corners = volumes.obb_corners_batch(vols.centers[nodes], vols.axes[nodes], vols.halves[nodes])
    return corners[:, _EDGE_IDX, :].reshape(-1, 3).astype(np.float32)


def wire_segments_at_depth(tree: BVH, vols: NodeVolumes, depth: int, max_nodes: int = WIRE_MAX_NODES):
    """Segmentos del corte a `depth` (submuestra determinista de como mucho `max_nodes`)."""
    nodes = nodes_at_depth(tree, depth)
    if len(nodes) > max_nodes:
        step = int(math.ceil(len(nodes) / max_nodes))
        nodes = nodes[::step]
    return wire_segments_for_nodes(vols, nodes), nodes
