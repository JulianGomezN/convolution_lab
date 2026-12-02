# Informe de implementación: Level of Detail (LOD) en la etapa 3D

Este informe describe cómo se implementó el LOD de geometría en el laboratorio de convolución: qué decide el nivel de cada objeto, con qué datos, cómo se dibuja y cómo se mide el resultado. Las fuentes son el código de `src/scene3d/`, el diseño técnico en `.kiro/specs/escena-3d-lod/design.md` y la configuración de `config/settings.json`.

---

## 1. Objetivo y contexto

La escena 3D es una fuente de entrada más del pipeline de imagen 2D, igual que una imagen o un vídeo. Se abre con:

```powershell
.\.venv\Scripts\python.exe main.py --scene3d
```

La escena contiene miles de instancias de una malla. Cada instancia se dibuja con la versión de la malla (nivel de LOD) adecuada a su tamaño en pantalla: los objetos grandes o cercanos usan muchos triángulos y los pequeños o lejanos usan pocos. La textura de color resultante pasa por los mismos filtros 2D (Sobel, Canny, bloom), y esos filtros también sirven para medir el error visual que introduce el LOD.

La idea es la misma que en los mipmaps de texturas, donde se filtra antes de reducir. En este proyecto la reducción se aplica a la geometría y la etapa de imagen mide su efecto. La referencia metodológica es QSplat (Rusinkiewicz y Levoy, 2000), que usa una jerarquía de esferas envolventes para el detalle dependiente de la vista.

### Restricciones que condicionan el diseño

- **OpenGL 3.3 core como máximo.** No hay compute shaders, así que toda la selección de nivel se hace en CPU con numpy.
- **Sin culling de ningún tipo (R19).** El LOD solo cambia qué malla usa cada instancia y nunca descarta objetos. La suma de instancias por nivel es siempre N.
- **Sin dependencias nuevas obligatorias.** Las mallas procedurales funcionan con moderngl, glfw, Pillow y numpy. La decimación de mallas externas usa librerías opcionales.
- **La etapa 2D no cambia.** Las matrices modelo/vista/proyección solo existen en `shaders/scene3d/`.

---

## 2. Arquitectura

| Módulo | Responsabilidad en el LOD |
|---|---|
| `src/scene3d/meshes.py` | Mallas procedurales y sus niveles de detalle |
| `src/scene3d/meshio.py` | Carga de OBJ/PLY y generación de niveles por decimación |
| `src/scene3d/lod.py` | Tamaño proyectado, selección por tamaño o distancia, histéresis, métrica de popping |
| `src/scene3d/volumes.py` | Esfera, AABB y OBB; radio efectivo de cada volumen |
| `src/scene3d/scene.py` | Instancias con semilla fija, `select_levels`, `group_by_level` |
| `src/scene3d/controller.py` | Conecta estado, cámara, selección y render |
| `src/scene3d/renderer.py` | FBO fuera de pantalla, una llamada instanciada por nivel, alambre |
| `src/scene3d/state3d.py` | Estado 3D puro y mapa de teclas |
| `src/scene3d/metrics.py` | PSNR, SSIM y diferencia de bordes en numpy |
| `src/scene3d/experiments3d.py` | Experimentos E6–E10 |

El flujo de cada fotograma con cambios es el siguiente:

```mermaid
flowchart LR
  cam[Cámara órbita] --> sel[Selección de nivel<br/>lod.py / scene.py]
  vol[Volumen activo<br/>esfera / AABB / OBB] --> sel
  inst[Instancias<br/>centros, escalas] --> sel
  sel --> grp[group_by_level]
  grp --> rend[renderer: 1 draw instanciado por nivel]
  rend --> fbo[FBO 1280×720<br/>color + normales + profundidad]
  fbo --> img[Etapa de imagen 2D]
```

La escena solo se vuelve a dibujar cuando cambia la cámara, el LOD, el volumen activo o la histéresis. Si nada cambia, no se re-renderiza, igual que un vídeo en pausa.

---

## 3. Niveles de detalle

Cada forma tiene 5 niveles. El nivel 0 es el de más detalle, y el número de triángulos decrece estrictamente de un nivel al siguiente (R23.6).

| Nivel | Icosfera (subdivisión) | Triángulos | Nudo toroidal (segmentos × lados) | Triángulos |
|---|---|---|---|---|
| 0 | 4 | 5120 | 256 × 32 | 16384 |
| 1 | 3 | 1280 | 128 × 20 | 5120 |
| 2 | 2 | 320 | 64 × 12 | 1536 |
| 3 | 1 | 80 | 32 × 8 | 512 |
| 4 | 0 | 20 | 16 × 6 | 192 |

- **Icosfera:** cada subdivisión del icosaedro cuadruplica los triángulos.
- **Nudo toroidal:** cada nivel reduce la resolución a lo largo y alrededor del tubo. Es la forma por defecto porque esfera, AABB y OBB difieren claramente sobre ella.
- Las mallas son deterministas: los mismos parámetros generan la misma malla.

**Mallas externas.** `python main.py --scene3d <ruta.obj>` carga un OBJ o PLY. Los niveles se generan por decimación con OpenMesh si está instalado y con `fast-simplification` si no. En Python 3.13 sobre Windows, `openmesh==1.2.1` no tiene wheel e intenta compilar, así que `requirements-3d.txt` lo limita a `python_version < "3.11"` y `fast-simplification` queda como backend por defecto. Si no hay ninguna de las dos librerías, pedir decimación termina con código de salida 5 y un mensaje claro. En `assets/models/` hay cuatro modelos de ejemplo CC0: icosfera, prisma alargado, prisma oblicuo y cruz.

---

## 4. Selección del nivel

### 4.1 Tamaño proyectado

Para cada instancia se estima cuántos píxeles ocupa su volumen envolvente en pantalla (`lod.projected_size`):

```
px ≈ H · r / (d · tan(fov/2))
```

- `H`: alto del FBO (720 px por defecto).
- `r`: radio efectivo del volumen activo, multiplicado por la escala de la instancia.
- `d`: distancia de la cámara al centro de la instancia, acotada por abajo a 1e-9 para no dividir por cero.
- `fov`: campo de visión vertical (45° por defecto).

El cálculo está vectorizado con numpy y procesa las N instancias a la vez.

### 4.2 Mapeo de píxeles a nivel

`lod.select_by_size` usa umbrales decrecientes, por defecto `[64, 32, 16, 8]`:

| Tamaño proyectado | Nivel |
|---|---|
| px ≥ 64 | 0 |
| 32 ≤ px < 64 | 1 |
| 16 ≤ px < 32 | 2 |
| 8 ≤ px < 16 | 3 |
| px < 8 | 4 |

El nivel es el número de umbrales que `px` no alcanza: `np.sum(px[..., None] < thr, axis=-1)`. Con K umbrales hay K+1 niveles. La selección es monótona con la distancia: alejar un objeto nunca le da más detalle (R25.8).

### 4.3 Alternativa por distancia

`lod.select_by_distance` mapea `d` directamente a un nivel con umbrales crecientes. Sirve para comparar con la selección por tamaño, que además tiene en cuenta la escala del objeto. La tecla **Y** alterna entre las dos.

### 4.4 Efecto del volumen envolvente

`volumes.py` calcula tres volúmenes sobre los vértices de la malla base:

- **Esfera:** centro y radio que contienen todos los vértices.
- **AABB:** mínimos y máximos por eje.
- **OBB:** ejes principales por PCA (autovectores de la covarianza de los vértices). En formas rotadas ajusta igual o mejor que la AABB.

Cada volumen expone un **radio efectivo**: el radio en la esfera y la media diagonal en las cajas. `controller.py` toma el radio de la esfera como `base_radius` y guarda para cada volumen el factor `effective_radius / base_radius`. Ese factor entra en `select_levels` como `effective_radius_scale`. Por eso, cambiar de volumen con **T** cambia de verdad el tamaño proyectado y algunos objetos cambian de nivel.

Al principio el radio efectivo estaba fijado a 1.0 para los tres volúmenes, y cambiar de volumen apenas tenía efecto (commit `90e7f1b`). Ahora se calcula a partir de los vértices reales, así que también vale para OBJ del usuario. Como ejemplo, en `prisma_oblicuo_cc0.obj` los tres volúmenes dan 19.1 (esfera), 13.8 (AABB) y 6.0 (OBB).

---

## 5. Histéresis y popping

Cuando el tamaño proyectado de un objeto queda justo sobre un umbral, pequeños movimientos de cámara lo hacen saltar de nivel una y otra vez. Ese salto visible se llama *popping*. `lod.select_with_hysteresis` lo evita con una banda alrededor de cada umbral (`hysteresis_band`, 4.0 px por defecto):

- Un objeto solo gana detalle si `px` supera `umbral + banda/2`.
- Un objeto solo pierde detalle si `px` cae por debajo de `umbral − banda/2`.
- Dentro de la banda conserva su nivel anterior.

La implementación calcula dos niveles, uno con los umbrales desplazados hacia arriba (`finer`) y otro hacia abajo (`coarser`), y recorta el nivel previo a ese intervalo: `np.clip(prev, finer, coarser)`. Con `px` constante el nivel nunca oscila (R27.2). El nivel previo de cada instancia se conserva entre fotogramas.

`lod.popping_count` y `scene.popping_over_trajectory` cuentan los cambios de nivel a lo largo de una trayectoria de cámara determinista. Con histéresis, el número de cambios es menor o igual que sin ella (R27.4). La tecla **F** activa y desactiva la histéresis.

El fundido entre niveles (geomorphing) no está implementado y queda como extensión opcional. QSplat tampoco implementó transiciones suaves.

---

## 6. Render por niveles

`scene.group_by_level` devuelve, para cada nivel, los índices de las instancias que lo usan. La concatenación de los grupos cubre las N instancias sin pérdidas ni duplicados.

`renderer.py` dibuja **una llamada instanciada por nivel** con la malla de ese nivel y las matrices modelo de sus instancias. El número de draw calls es como mucho el número de niveles (5), sea cual sea N. El render va a un FBO fuera de pantalla de tamaño fijo (1280×720) con tres adjuntos:

| Adjunto | Formato | Uso |
|---|---|---|
| Color | RGBA8 | Entrada de la etapa de imagen 2D |
| Normales | punto flotante | Contornos tipo cómic (Sobel sobre normales) |
| Profundidad | depth | z-buffer y Sobel sobre profundidad |

El estado de `GL_CULL_FACE` es fijo y está documentado, para que no se confunda con una variable del experimento de LOD.

**Depuración visual.**
- **U:** tiñe cada instancia según su nivel (0 verde, 1 azul, 2 amarillo, 3 naranja, 4 rojo).
- **Z:** dibuja en alambre el volumen envolvente de cada instancia.
- **T:** cambia el volumen y muestra su alambre un momento. Cada volumen tiene su color: esfera cian, AABB verde y OBB magenta. Las líneas se dibujan sin test de profundidad para que se lean sobre la geometría.

**Estadísticas en panel y título:** triángulos enviados, draw calls, instancias por nivel, tiempo de GPU (`ctx.query(time=True)`) y FPS. Con el LOD desactivado (**J**), todas las instancias usan el nivel 0.

---

## 7. Medición del error visual

`metrics.py` compara el render con LOD contra el render de máxima calidad (todas las instancias en el nivel 0), con la misma cámara:

- **PSNR:** `20·log10(MAX) − 10·log10(MSE)`.
- **SSIM:** medias, varianzas y covarianza locales con ventana, implementado en numpy sin scipy ni scikit-image.
- **Diferencia de bordes:** aplica el Sobel existente de la etapa 2D a los dos renders y compara las magnitudes.

### Experimentos

`--experiments --scene3d` genera `results\experimentos3d_<fecha>\manifest_3d.csv` recorriendo una trayectoria de cámara determinista, con calentamiento y repeticiones:

| Experimento | Qué compara |
|---|---|
| E6 | LOD desactivado frente a activado con 1.000, 10.000 y 50.000 instancias |
| E7 | Barrido del umbral en píxeles frente a error visual y rendimiento |
| E8 | Esfera, AABB y OBB: ajuste y diferencias en el nivel elegido |
| E9 | Histéresis desactivada frente a activada: número de cambios de nivel |
| E10 | Sobel sobre color frente a Sobel sobre profundidad y normales |

Este informe no incluye resultados numéricos. En `results/` no hay ningún `manifest_3d.csv` generado, así que hay que ejecutar los experimentos para obtener las cifras.

---

## 8. Configuración

Bloque `scene3d` de `config/settings.json` (valores actuales):

| Clave | Valor | Significado |
|---|---|---|
| `fbo_size` | `[1280, 720]` | Tamaño del FBO fuera de pantalla |
| `fov_deg` | `45.0` | Campo de visión vertical |
| `instances` | `10000` | Número de instancias N |
| `seed` | `1234` | Semilla de posiciones y escalas |
| `lod_pixel_thresholds` | `[64, 32, 16, 8]` | Umbrales de selección por tamaño |
| `hysteresis_band` | `4.0` | Ancho de la banda de histéresis en px |
| `shapes` | `["nudo_toroidal", "icosfera"]` | Formas procedurales |

Las instancias se generan con centros uniformes en `[-20, 20]³` y escalas uniformes en `[0.3, 1.5]`.

---

## 9. Controles

**K** cambia el significado de las flechas y de RePág/AvPág entre Canny (2D) y cámara (3D), para no chocar con los controles 2D ni con el teclado español. Las teclas 3D solo tienen efecto con `--scene3d`.

| Tecla | Acción |
|---|---|
| K | Flechas y RePág/AvPág: Canny ↔ cámara |
| Flechas | Órbita de cámara (modo cámara) |
| RePág / AvPág | Acercar / alejar (modo cámara) |
| J | LOD on/off |
| U | Vista de niveles coloreada |
| Y | Selección por tamaño ↔ por distancia |
| T | Volumen: esfera → AABB → OBB |
| F | Histéresis on/off |
| Z | Alambre de los volúmenes por instancia |

---

## 10. Verificación

Las pruebas que cubren el LOD son `tests/test_lod3d.py`, `test_popping3d.py`, `test_volumes3d.py`, `test_state3d.py`, `test_meshes3d.py` y `test_scene3d_gpu.py`. Comprueban, entre otras cosas:

- Tamaño proyectado frente a una referencia numpy.
- Selección monótona con la distancia.
- Triángulos estrictamente decrecientes por nivel.
- Histéresis sin oscilación a `px` constante y con popping menor o igual.
- Que cada volumen contiene todos los vértices y que la OBB no ajusta peor que la AABB en formas rotadas.
- Que la suma de instancias por nivel es N y que hay una llamada de dibujo por nivel (GPU).

Las mejoras de los commits `90e7f1b` y `b8b581b` pasaron revisión independiente y la suite completa estaba en verde (925 tests) tras `b8b581b`. Para este informe no se volvieron a ejecutar los tests: el último intento no devolvió salida en la terminal.

---

## 11. Limitaciones y trabajo futuro

- **Sin rotación por instancia.** El alambre de los volúmenes supone que cada instancia solo se traslada y escala. Por eso la rotación de `prisma_oblicuo_cc0.obj` está aplicada directamente en sus vértices.
- **Sin transiciones suaves** entre niveles (geomorphing o fundido).
- **Selección en CPU.** Es una consecuencia de OpenGL 3.3. El coste crece linealmente con N.
- **Decimación de mallas externas** depende de librerías opcionales; sin ellas, código 5.

---

## Referencias

- Rusinkiewicz, S. y Levoy, M. (2000). *QSplat: A Multiresolution Point Rendering System for Large Meshes*. SIGGRAPH 2000.
- Levoy, M. et al. (2000). *The Digital Michelangelo Project: 3D Scanning of Large Statues*. SIGGRAPH 2000.
- Diseño técnico del proyecto: `.kiro/specs/escena-3d-lod/design.md`.
- Resumen previo de la etapa 3D: `docs/etapa-3d-resumen.md`.
