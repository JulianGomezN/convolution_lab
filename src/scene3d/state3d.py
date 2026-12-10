"""Estado 3D puro y teclado de la etapa de geometría (tarea 30).

`handle_key3d(state, key)` es pura: devuelve un estado 3D nuevo (R24). El estado 3D
es ortogonal al AppState 2D; `app.py` lo gestiona solo con la fuente --scene3d
(R24.6) y traduce los códigos de GLFW a estas constantes.

Resolución del conflicto de teclas (G8, R24.1): un Modo_Control_3D con una tecla de
alternancia (K) conmuta el significado de las flechas y RePág/AvPág entre
"etapa/umbral de Canny" (etapa de imagen) y "órbita/zoom de cámara" (etapa 3D).
Cuando el modo cámara está activo, las flechas orbitan y RePág/AvPág hacen dolly;
cuando no, conservan su comportamiento 2D (R24.2, R24.3). Las teclas propias del 3D
(LOD, vista de niveles, volumen, histéresis, selección, wireframe) son letras sin
asignar en la etapa 2D, así que no colisionan (R24.5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from src.scene3d.camera import OrbitCamera

# --- teclas 3D (todas libres en la etapa 2D) ----------------------------
KEY_CAMERA_TOGGLE = "K"  # conmuta flechas/RePág-AvPág entre Canny y cámara
KEY_LOD_TOGGLE = "J"  # LOD on/off
KEY_LEVEL_VIEW = "U"  # vista de niveles coloreada
KEY_SELECTION_TOGGLE = "Y"  # selección por tamaño proyectado / por distancia
KEY_VOLUME_CYCLE = "T"  # esfera -> AABB -> OBB
KEY_HYSTERESIS_TOGGLE = "F"  # histéresis on/off
KEY_WIREFRAME_TOGGLE = "Z"  # volúmenes en alambre on/off
# BVH sobre las instancias (Fase 10, R35.1): letras libres en 2D y 3D.
KEY_LOD_MODE_CYCLE = "I"  # modo de LOD: por instancia -> BVH exacto -> BVH grupos
KEY_BVH_WIRE = "W"  # alambre de la BVH on/off
KEY_BVH_DEPTH_DOWN = "Q"  # profundidad mostrada del árbol - 1
KEY_BVH_DEPTH_UP = "E"  # profundidad mostrada del árbol + 1
# Selector_de_Modelo (spec carga-modelos-obj, M7.1, M7.2): libres en 2D. No cambian
# State3D (ortogonal al modelo), así que handle_key3d las ignora; las gestiona la App
# con SceneController.step_model.
KEY_MODEL_PREV = "A"  # modelo anterior del catálogo
KEY_MODEL_NEXT = "D"  # modelo siguiente del catálogo
MODEL_KEYS = frozenset({KEY_MODEL_PREV, KEY_MODEL_NEXT})
# Occlusion queries (Fase 11, R40.1): ya no quedan letras libres; F2 está libre en 2D
# y 3D y es igual en el teclado español.
KEY_OCCLUSION_CYCLE = "F2"  # oclusión: apagado -> medir -> culling
# Flechas y RePág/AvPág las comparte con la etapa 2D; su significado lo decide el
# Modo_Control_3D (camera_mode). app.py usa las mismas constantes que state.py.
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = "UP", "DOWN", "LEFT", "RIGHT"
KEY_PAGE_UP, KEY_PAGE_DOWN = "PAGE_UP", "PAGE_DOWN"

# Teclas 3D que NO deben colisionar con las de la etapa 2D (R24.5).
KEYS_3D_EXCLUSIVE = frozenset(
    {
        KEY_CAMERA_TOGGLE,
        KEY_LOD_TOGGLE,
        KEY_LEVEL_VIEW,
        KEY_SELECTION_TOGGLE,
        KEY_VOLUME_CYCLE,
        KEY_HYSTERESIS_TOGGLE,
        KEY_WIREFRAME_TOGGLE,
        KEY_LOD_MODE_CYCLE,
        KEY_BVH_WIRE,
        KEY_BVH_DEPTH_DOWN,
        KEY_BVH_DEPTH_UP,
        KEY_MODEL_PREV,
        KEY_MODEL_NEXT,
        KEY_OCCLUSION_CYCLE,
    }
)

# --- Modo_Oclusión (Fase 11, R40.1): mismas cadenas que occlusion.py ------
OCCLUSION_OFF, OCCLUSION_MEASURE, OCCLUSION_CULL = "apagado", "medir", "culling"
OCCLUSION_CYCLE = (OCCLUSION_OFF, OCCLUSION_MEASURE, OCCLUSION_CULL)
OCCLUSION_NAMES = {OCCLUSION_OFF: "apagada", OCCLUSION_MEASURE: "medir", OCCLUSION_CULL: "culling"}

# --- modos de selección de nivel (Fase 10, R34.1) ------------------------
LOD_MODE_INSTANCE, LOD_MODE_BVH_EXACT, LOD_MODE_BVH_GROUPS = "instancia", "bvh_exacto", "bvh_grupos"
LOD_MODE_CYCLE = (LOD_MODE_INSTANCE, LOD_MODE_BVH_EXACT, LOD_MODE_BVH_GROUPS)
LOD_MODE_NAMES = {
    LOD_MODE_INSTANCE: "por instancia",
    LOD_MODE_BVH_EXACT: "BVH exacto",
    LOD_MODE_BVH_GROUPS: "BVH grupos",
}

# --- volúmenes y selección ----------------------------------------------
VOLUME_SPHERE, VOLUME_AABB, VOLUME_OBB = "esfera", "aabb", "obb"
VOLUME_CYCLE = (VOLUME_SPHERE, VOLUME_AABB, VOLUME_OBB)
VOLUME_NAMES = {VOLUME_SPHERE: "esfera", VOLUME_AABB: "AABB", VOLUME_OBB: "OBB"}
SELECTION_SIZE, SELECTION_DISTANCE = "tamaño", "distancia"

# --- pasos de cámara ----------------------------------------------------
ORBIT_STEP = math.radians(5.0)  # yaw/pitch por pulsación de flecha
DOLLY_IN, DOLLY_OUT = 1.0 / 1.1, 1.1  # AvPág acerca, RePág aleja


@dataclass(frozen=True)
class State3D:
    """Estado de la etapa 3D (ortogonal al AppState 2D)."""

    camera: OrbitCamera = OrbitCamera()
    camera_mode: bool = False  # True: flechas=órbita, RePág/AvPág=dolly (R24.1)
    lod_on: bool = True
    level_view: bool = False  # vista de niveles coloreada (R25.5)
    selection: str = SELECTION_SIZE  # tamaño proyectado o distancia (R25.3)
    volume: str = VOLUME_SPHERE  # volumen activo para el tamaño proyectado (R26.5)
    hysteresis_on: bool = False  # histéresis en los umbrales (R27.1)
    wireframe: bool = False  # volúmenes en alambre, toggle manual con Z (R26.6)
    wire_flash: bool = False  # auto-mostrar el alambre tras cambiar de volumen con T (B)
    lod_mode: str = LOD_MODE_INSTANCE  # por instancia / BVH exacto / BVH grupos (R34.1)
    bvh_wire: bool = False  # alambre de los nodos de la BVH (W, R35.2)
    bvh_depth: int = 0  # profundidad del árbol mostrada (Q/E); el controlador la acota
    occlusion_mode: str = OCCLUSION_OFF  # apagado / medir / culling (F2, R40.1); apagado por defecto (R37.2)
    dirty: bool = True  # hay que re-renderizar la escena


def handle_key3d(state: State3D, key) -> State3D:
    """Aplica una tecla 3D y devuelve el estado nuevo (pura, R24).

    Las flechas y RePág/AvPág solo afectan a la cámara WHILE camera_mode está activo
    (R24.2); si no, no tocan el estado 3D (su significado 2D lo gestiona state.py en
    app.py) (R24.3). Las teclas sin asignar devuelven el mismo estado (R16.5).
    """
    # Ciclo de volumen (T): además de avanzar esfera→AABB→OBB, enciende el auto-mostrado
    # del alambre (wire_flash) para que el cambio de volumen se note de inmediato sin
    # tener que pulsar Z (B). El flash es un estado transitorio: cualquier otra tecla 3D
    # que cambie el estado lo apaga (más abajo), así que el alambre auto-mostrado
    # desaparece en la siguiente interacción, mientras que Z (wireframe) sigue siendo un
    # toggle manual e independiente que persiste.
    if key == KEY_VOLUME_CYCLE:
        nxt = VOLUME_CYCLE[(VOLUME_CYCLE.index(state.volume) + 1) % len(VOLUME_CYCLE)]
        return replace(state, volume=nxt, wire_flash=True, dirty=True)

    new = state
    if key == KEY_CAMERA_TOGGLE:
        new = replace(state, camera_mode=not state.camera_mode, dirty=True)
    elif key == KEY_LOD_TOGGLE:
        new = replace(state, lod_on=not state.lod_on, dirty=True)
    elif key == KEY_LEVEL_VIEW:
        new = replace(state, level_view=not state.level_view, dirty=True)
    elif key == KEY_SELECTION_TOGGLE:
        sel = SELECTION_DISTANCE if state.selection == SELECTION_SIZE else SELECTION_SIZE
        new = replace(state, selection=sel, dirty=True)
    elif key == KEY_HYSTERESIS_TOGGLE:
        new = replace(state, hysteresis_on=not state.hysteresis_on, dirty=True)
    elif key == KEY_WIREFRAME_TOGGLE:
        new = replace(state, wireframe=not state.wireframe, dirty=True)
    elif key == KEY_OCCLUSION_CYCLE:
        i = OCCLUSION_CYCLE.index(state.occlusion_mode)
        new = replace(state, occlusion_mode=OCCLUSION_CYCLE[(i + 1) % len(OCCLUSION_CYCLE)], dirty=True)
    elif key == KEY_LOD_MODE_CYCLE:
        mode = LOD_MODE_CYCLE[(LOD_MODE_CYCLE.index(state.lod_mode) + 1) % len(LOD_MODE_CYCLE)]
        new = replace(state, lod_mode=mode, dirty=True)
    elif key == KEY_BVH_WIRE:
        new = replace(state, bvh_wire=not state.bvh_wire, dirty=True)
    elif key == KEY_BVH_DEPTH_UP:
        new = replace(state, bvh_depth=state.bvh_depth + 1, dirty=True)
    elif key == KEY_BVH_DEPTH_DOWN:
        if state.bvh_depth > 0:
            new = replace(state, bvh_depth=state.bvh_depth - 1, dirty=True)
    # Flechas y RePág/AvPág: solo en modo cámara (R24.2).
    elif state.camera_mode:
        if key == KEY_LEFT:
            new = replace(state, camera=state.camera.orbit(-ORBIT_STEP, 0.0), dirty=True)
        elif key == KEY_RIGHT:
            new = replace(state, camera=state.camera.orbit(ORBIT_STEP, 0.0), dirty=True)
        elif key == KEY_UP:
            new = replace(state, camera=state.camera.orbit(0.0, ORBIT_STEP), dirty=True)
        elif key == KEY_DOWN:
            new = replace(state, camera=state.camera.orbit(0.0, -ORBIT_STEP), dirty=True)
        elif key == KEY_PAGE_UP:
            new = replace(state, camera=state.camera.dolly(DOLLY_OUT), dirty=True)
        elif key == KEY_PAGE_DOWN:
            new = replace(state, camera=state.camera.dolly(DOLLY_IN), dirty=True)

    if new is state:
        return state
    # Cualquier otra tecla que cambie el estado apaga el flash del alambre (B).
    if new.wire_flash:
        new = replace(new, wire_flash=False)
    return new


def consumes_shared_key(state: State3D, key) -> bool:
    """True si en modo cámara la tecla compartida (flecha/RePág/AvPág) la usa el 3D.

    app.py la consulta para decidir si una flecha va a la cámara (etapa 3D) o a Canny
    (etapa 2D) (R24.2, R24.3).
    """
    shared = {KEY_LEFT, KEY_RIGHT, KEY_UP, KEY_DOWN, KEY_PAGE_UP, KEY_PAGE_DOWN}
    return state.camera_mode and key in shared


def selection_label(state: State3D) -> str:
    return f"selección: {state.selection}"


def volume_label(state: State3D) -> str:
    return f"volumen: {VOLUME_NAMES[state.volume]}"


def status_label(state: State3D) -> str:
    """Resumen corto del estado 3D para el título y el panel (R25.7)."""
    lod = "LOD on" if state.lod_on else "LOD off"
    cam = "cámara" if state.camera_mode else "Canny"
    hys = "histéresis on" if state.hysteresis_on else "histéresis off"
    mode = LOD_MODE_NAMES[state.lod_mode]
    label = (
        f"{lod} ({mode}) | {VOLUME_NAMES[state.volume]} | {state.selection} | {hys} | "
        f"flechas: {cam}"
    )
    if state.occlusion_mode != OCCLUSION_OFF:
        label += f" | oclusión: {OCCLUSION_NAMES[state.occlusion_mode]}"
    return label


def occlusion_label(state: State3D, stats: dict | None) -> str:
    """Fila del panel de la oclusión (R40.2, R40.3).

    Con el modo apagado solo indica la tecla. En "medir" las instancias ocultas son
    las que "se descartarían"; en "culling", las descartadas de verdad.
    """
    name = OCCLUSION_NAMES[state.occlusion_mode]
    if state.occlusion_mode == OCCLUSION_OFF or not stats or "nodes_queried" not in stats:
        return f"Oclusión: {name} (F2)"
    verb = "se descartarían" if state.occlusion_mode == OCCLUSION_MEASURE else "descartadas"
    return (
        f"Oclusión: {name} | consultados {stats['nodes_queried']} | "
        f"ocultos {stats['nodes_culled']} | {verb} {stats['instances_culled']}"
    )


def bvh_label(state: State3D, max_depth: int | None = None, nodes_visited: int | None = None) -> str:
    """Estado de la BVH para el panel/título (R35.3): modo, profundidad y nodos visitados."""
    depth = f"{state.bvh_depth}" if max_depth is None else f"{state.bvh_depth}/{max_depth}"
    wire = "alambre on" if state.bvh_wire else "alambre off"
    visited = "" if nodes_visited is None else f" | visitados: {nodes_visited}"
    return f"BVH: {LOD_MODE_NAMES[state.lod_mode]} | prof {depth} | {wire}{visited}"


def _shorten(text: str, width: int) -> str:
    """Recorta `text` a `width` caracteres terminando en '…' si no cabe."""
    if width < 1:
        return ""
    return text if len(text) <= width else text[: width - 1] + "…"


def model_label(
    name: str,
    position: tuple[int, int] | None,
    triangles: int,
    max_name: int | None = None,
) -> str:
    """Modelo actual para el panel y el título (M7.7).

    `position` es `(k, n)` 1-based en el Catálogo_de_Modelos; si es None se omite.
    `max_name` recorta nombres largos para que la fila quepa en el panel.
    """
    shown = name if max_name is None else _shorten(name, max_name)
    pos = "" if position is None else f" {position[0]}/{position[1]}"
    return f"modelo: {shown}{pos} · {triangles} tri"


def _fmt_int(n) -> str:
    """Entero con separador de miles español: 9774144 → '9.774.144'."""
    return f"{int(n):,}".replace(",", ".")


# Separador entre datos de una misma fila del panel; el panel parte las filas largas
# por aquí antes que por espacios, así cada dato queda entero en una línea.
PANEL_SEP = " · "


def panel_pairs(
    state: State3D,
    scene_size: tuple[int, int],
    instances: int,
    model: tuple[str, tuple[int, int] | None, int] | None = None,
    stats: dict | None = None,
    bvh_max_depth: int | None = None,
    nodes_visited: int | None = None,
    gpu_ms: float | None = None,
) -> list[tuple[str, str]]:
    """Filas (etiqueta, valor) de la sección ESCENA 3D del panel.

    Una idea por fila y datos cortos separados por `PANEL_SEP`, en lugar de una sola
    cadena con todo separado por "|". El panel ajusta cada valor al ancho disponible
    (`app.fit_text`), así que ninguna fila se corta. `model` es (nombre, (k, n) o
    None, triángulos del nivel 0).
    """
    sep = PANEL_SEP
    w, h = scene_size
    pairs = [("Escena", f"{w}x{h}{sep}{_fmt_int(instances)} inst.")]
    if model is not None:
        name, position, triangles = model
        parts = [name]
        if position is not None:
            parts.append(f"{position[0]}/{position[1]}")
        parts.append(f"{_fmt_int(triangles)} tri")
        pairs.append(("Modelo", sep.join(parts)))
    lod = "on" if state.lod_on else "off"
    pairs.append(("LOD", f"{lod}{sep}{LOD_MODE_NAMES[state.lod_mode]}"))
    pairs.append(("Volumen", f"{VOLUME_NAMES[state.volume]}{sep}por {state.selection}"))
    hys = "on" if state.hysteresis_on else "off"
    cam = "cámara" if state.camera_mode else "Canny"
    pairs.append(("Opciones", f"histéresis {hys}{sep}flechas: {cam}"))

    if not stats:
        pairs.append(("Render", "sin render"))
    else:
        pairs.append((
            "Render",
            f"{_fmt_int(stats.get('triangles', 0))} tri{sep}{stats.get('draw_calls', 0)} draws",
        ))
        drawn = f"{_fmt_int(stats.get('instances_total', 0))} dibujadas"
        if "instances_culled" in stats:
            drawn += f"{sep}{_fmt_int(stats['instances_culled'])} ocultas"
        pairs.append(("Instancias", drawn))
        per = stats.get("instances_per_level", {})
        if per:
            pairs.append(("Niveles", sep.join(f"L{k} {_fmt_int(v)}" for k, v in sorted(per.items()))))

    depth = f"{state.bvh_depth}" if bvh_max_depth is None else f"{state.bvh_depth}/{bvh_max_depth}"
    bvh = [f"prof {depth}", f"alambre {'on' if state.bvh_wire else 'off'}"]
    if nodes_visited is not None:
        bvh.append(f"{_fmt_int(nodes_visited)} nodos")
    pairs.append(("BVH", sep.join(bvh)))

    occ = OCCLUSION_NAMES[state.occlusion_mode]
    if state.occlusion_mode == OCCLUSION_OFF or not stats or "nodes_queried" not in stats:
        pairs.append(("Oclusión", f"{occ} (F2)"))
    else:
        verb = "se descartarían" if state.occlusion_mode == OCCLUSION_MEASURE else "descartadas"
        pairs.append(("Oclusión", sep.join([
            occ,
            f"{_fmt_int(stats['nodes_queried'])} consultados",
            f"{_fmt_int(stats['nodes_culled'])} ocultos",
            f"{_fmt_int(stats['instances_culled'])} {verb}",
        ])))
    if gpu_ms is not None:
        pairs.append(("GPU 2D", f"{gpu_ms:.2f} ms"))
    return pairs


def message_rows(text: str | None, width: int = 46, max_rows: int = 2) -> list[str]:
    """Parte un mensaje en filas cortas para el panel (M7.9, M7.10, M8.2–M8.4).

    Respeta los saltos de línea, ajusta por palabras a `width` caracteres y se queda
    con `max_rows` filas; si sobra texto, la última fila termina en '…'.
    """
    if not text:
        return []
    rows: list[str] = []
    for para in str(text).splitlines():
        line = ""
        for word in para.split():
            word = _shorten(word, width)
            if not line:
                line = word
            elif len(line) + 1 + len(word) <= width:
                line += " " + word
            else:
                rows.append(line)
                line = word
        if line:
            rows.append(line)
    if len(rows) > max_rows:
        rows = rows[:max_rows]
        last = rows[-1]
        rows[-1] = (last if len(last) < width else last[: width - 1]) + "…"
    return rows


HELP_TEXT_3D = """\
Controles 3D (solo con --scene3d):
  K        conmuta flechas y RePág/AvPág entre Canny y cámara
  flechas  (modo cámara) orbitar; (modo Canny) etapa/sigma como siempre
  RePág/AvPág (modo cámara) alejar/acercar (dolly); (modo Canny) umbral/alfa
  J        LOD on/off
  U        vista de niveles coloreada
  Y        selección por tamaño proyectado / por distancia
  T        volumen envolvente: esfera -> AABB -> OBB (muestra su alambre al cambiar)
  F        histéresis on/off
  Z        volúmenes en alambre on/off (toggle manual, independiente de T)
  I        modo de LOD: por instancia -> BVH exacto -> BVH grupos
  W        alambre de la BVH (jerarquía de volúmenes) on/off
  Q / E    bajar / subir la profundidad del árbol mostrada en el alambre de la BVH
  A / D    modelo anterior / siguiente del catálogo (relee assets/models/ e importados/)
  F2       oclusión (occlusion queries): apagada -> medir -> culling

Color del alambre por volumen: esfera = cian, AABB = verde, OBB = magenta.
Al pulsar T el alambre del volumen activo se muestra automáticamente y se oculta
en la siguiente tecla; Z lo deja fijo.
"""
