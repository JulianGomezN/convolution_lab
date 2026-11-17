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
    }
)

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
    return f"{lod} | {VOLUME_NAMES[state.volume]} | {state.selection} | {hys} | flechas: {cam}"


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

Color del alambre por volumen: esfera = cian, AABB = verde, OBB = magenta.
Al pulsar T el alambre del volumen activo se muestra automáticamente y se oculta
en la siguiente tecla; Z lo deja fijo.
"""
