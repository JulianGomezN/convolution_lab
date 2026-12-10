# Etapa 3D: Jerarquía de Volúmenes Envolventes (BVH) y Occlusion Queries

Documento de síntesis de las dos últimas fases de la etapa 3D del proyecto: la **Fase 10**
(jerarquía de volúmenes envolventes sobre las instancias) y la **Fase 11** (occlusion
queries con culling activable). Complementa a `docs/etapa-3d-resumen.md` y está pensado
como fuente para generar una presentación.

---

## 1. Visión general

La etapa 3D dibuja una escena con **10.000 instancias** de una misma malla (por defecto un
nudo toroidal) repartidas al azar en un cubo de 40 unidades de lado, con semilla fija. Cada
instancia elige uno de **5 niveles de detalle** (LOD) según su tamaño en pantalla, y el
resultado pasa a la etapa de imagen 2D (convolución).

Las dos fases nuevas añaden una **estructura espacial** sobre esas instancias y la usan
para dos cosas:

1. **Fase 10 — BVH:** organizar las instancias en un árbol de volúmenes envolventes para
   decidir el LOD por grupos y para visualizar y medir la jerarquía. **No descarta nada.**
2. **Fase 11 — Occlusion queries:** usar los nodos de ese árbol para preguntar a la GPU qué
   grupos están tapados por otros y, si se activa, **no dibujarlos**.

**Restricciones técnicas:** OpenGL 3.3 core como máximo (sin compute shaders), Python con
moderngl y numpy, sin dependencias nuevas, Windows 11, GPU integrada AMD Radeon 680M.

**Regla del enunciado: "solo LOD, nunca culling".** La Fase 10 la respeta. La Fase 11 la
relaja de forma **acotada, activable y apagada por defecto**, igual que antes se relajó la
prohibición de transformaciones geométricas solo para la etapa 3D.

---

## 2. Conceptos clave

- **BVH (Bounding Volume Hierarchy):** árbol binario. Cada hoja es un grupo pequeño de
  objetos cercanos; cada nodo interno envuelve a sus dos hijos con un volumen sencillo
  (esfera o caja). La raíz envuelve toda la escena.
- **SAH (Surface Area Heuristic):** criterio para decidir dónde partir un nodo. La
  probabilidad de que una consulta toque una caja es proporcional a su área, así que se
  busca el corte que minimiza `A(izq)·n_izq + A(der)·n_der`.
- **Corte del árbol:** conjunto de nodos donde se detiene un recorrido. Sus objetos cubren
  la escena entera, sin huecos ni repetidos.
- **HLOD (LOD jerárquico):** todos los objetos de un nodo comparten nivel de detalle.
- **Occlusion query (`GL_SAMPLES_PASSED`):** se dibuja una geometría de prueba y la GPU
  responde cuántos píxeles habrían pasado el test de profundidad contra lo ya dibujado.
- **Ocluidor / candidato:** en un fotograma con oclusión activa, los grupos más cercanos se
  dibujan primero (ocluidores); el resto se consulta contra su profundidad (candidatos).
- **Conservador:** un culling que nunca descarta algo que se vería. La imagen con culling
  es la misma que sin culling.

---

## 3. Fase 10: Jerarquía de volúmenes envolventes

### 3.1 Qué se implementó

| Pieza | Dónde | Qué hace |
|-------|-------|----------|
| Primitivas de volumen | `src/scene3d/volumes.py` | Unión de esferas, unión de AABB, área de superficie, volúmenes de instancia vectorizados, esquinas de OBB en lote |
| Construcción SAH | `src/scene3d/bvh.py` · `build_sah` | Árbol plano en arrays de numpy, 12 bins por eje, pila explícita, determinista |
| Volúmenes de nodo | `bvh.py` · `node_volumes` | Esfera, AABB y OBB por nodo, calculados de abajo arriba |
| LOD exacto | `bvh.py` · `select_levels_exact` | Mismo resultado que la fuerza bruta, asignando niveles a nodos enteros |
| LOD por grupos | `bvh.py` · `select_levels_groups` | HLOD sencillo: un nivel común por nodo de corte |
| Alambre | `bvh.py` · `wire_segments_at_depth` | Segmentos del corte a una profundidad (máx. 2048 nodos) |
| Estadísticas | `bvh.py` · `bvh_stats` | Nodos, hojas, profundidad, coste SAH, solapamiento por volumen |
| Integración | `src/scene3d/controller.py` | Construye la BVH al cargar la escena y elige el selector según el modo |
| Experimento | `src/scene3d/experiments3d.py` · `_run_e11` | E11: BVH frente a fuerza bruta |

### 3.2 Estructura de datos

- Cada nodo guarda `left`, `right`, `start`, `count` y `depth`.
- `order` es una permutación de las instancias; cada nodo cubre el tramo contiguo
  `order[start:start+count]`.
- Los hijos siempre se crean después que su padre, así que recorrer los índices al revés
  calcula cualquier cosa de abajo arriba sin recursión.
- Para el LOD exacto, cada nodo guarda también la caja de los **centros** de sus objetos y
  el rango de radios.

### 3.3 Construcción SAH

1. En cada nodo con más de 8 objetos se reparten sus centros en 12 bins por eje.
2. Se prueban los 11 cortes de cada eje y se elige el de menor coste SAH.
3. Desempate estable (primer eje, primer corte): **la misma escena da siempre el mismo
   árbol**.
4. El nodo queda como hoja si partir no mejora el coste (hasta 32 objetos) o si todos los
   centros coinciden.

### 3.4 Tres volúmenes por nodo

- **AABB:** unión de las cajas de los hijos.
- **Esfera:** esfera mínima que contiene las dos esferas hijas.
- **OBB:** PCA sobre las 16 esquinas de las dos OBB hijas.

Como las instancias solo tienen escala y traslación (sin rotación), el volumen de cada
instancia es exacto. **T** elige qué volumen se usa, igual que en el LOD por instancia.

### 3.5 Tres modos de LOD (tecla I)

| Modo | Cómo elige el nivel | Resultado |
|------|---------------------|-----------|
| Por instancia | Fuerza bruta: tamaño en pantalla de cada objeto con numpy | Referencia |
| BVH exacto | Acota el tamaño proyectado del nodo (distancia mín./máx. a la cámara, radio mín./máx.). Si todo el nodo cae en un nivel, lo asigna entero; si no, baja | **Idéntico** a la fuerza bruta |
| BVH grupos | Baja mientras el nodo se vea mayor de 64 px; los objetos del nodo de corte comparten nivel | Más grueso, menos *popping* |

Ningún modo descarta objetos: el corte siempre cubre las 10.000 instancias.

### 3.6 Visualización

- **W** muestra el alambre de la jerarquía; **Q / E** bajan y suben por los niveles del
  árbol, de la raíz a las hojas.
- El color es el del volumen activo (esfera cian, AABB verde, OBB magenta), atenuado con la
  profundidad.

### 3.7 Resultados (E11, trayectoria de 30 poses)

| | 1.000 inst. | 10.000 inst. | 50.000 inst. |
|---|---|---|---|
| Construcción (SAH + esferas) | 0,06 s | 0,7 s | 3,6 s |
| Profundidad del árbol | 9 | 13 | 15 |
| Nodos | 349 | 3.503 | 17.639 |
| CPU por instancia | 0,11 ms | 0,54 ms | 3,5 ms |
| CPU BVH exacto | 0,75 ms | 1,8 ms | 6,9 ms |
| Cambios de nivel, por instancia | 440 | 4.410 | 21.506 |
| Cambios de nivel, BVH grupos | 56 | 756 | 5.722 |

**Solapamiento entre hermanos** con 10.000 objetos (menor es mejor):
**OBB 0,65 < esfera 0,89 < AABB 1,03**.

**Lecturas:**

- El modo exacto es **correcto pero más lento** que la fuerza bruta: numpy procesa los
  10.000 objetos en una sola operación vectorizada y, con la cámara dentro de la escena, el
  árbol visita ~80 % de sus nodos.
- El modo por grupos **reduce el popping unas 6 veces**, a cambio de algo más de
  triángulos.
- Las OBB dan la jerarquía más ajustada.

---

## 4. Fase 11: Occlusion queries y culling activable

### 4.1 Qué se implementó

| Pieza | Dónde | Qué hace |
|-------|-------|----------|
| Planificación | `src/scene3d/occlusion.py` · `plan_occlusion` | Reparte el corte de la BVH en ocluidores y candidatos |
| Máscara de instancias | `occlusion.py` · `visible_instance_mask` | Qué instancias cubren unos nodos dados |
| Render por fases | `src/scene3d/renderer.py` · `begin_frame`, `draw_groups` | Permite dibujar en varias pasadas sobre el mismo FBO |
| Queries | `renderer.py` · `query_boxes` | Lanza una occlusion query por caja, sin escribir color ni profundidad |
| Integración | `controller.py` · `_render_with_occlusion` | Algoritmo de dos fases y estadísticas |
| Estado y tecla | `src/scene3d/state3d.py` | `occlusion_mode` y tecla F2 |
| Experimento | `experiments3d.py` · `_run_e12` | E12 con escena normal y densa |

### 4.2 Algoritmo de dos fases

1. **Planificar (CPU):** se toman los nodos de la BVH a profundidad 6 (unos 64 grupos) y se
   ordenan por distancia de la cámara a su caja. El 25 % más cercano son los ocluidores.
2. **Dibujar los ocluidores** con normalidad: su z-buffer hace de "muro".
3. **Consultar los candidatos en un solo lote:** para cada uno se dibuja su caja contra ese
   z-buffer dentro de una occlusion query, con las máscaras de color y profundidad
   apagadas. Todas se lanzan antes de leer ninguna, así que hay **una sola espera a la GPU
   por fotograma**.
4. **Dibujar solo los candidatos visibles** (más de 0 píxeles).

**Detalles que evitan errores:**

- Si la cámara está dentro de la caja de un candidato (o a menos de 2 × el plano cercano),
  se da por visible sin query: el recorte del plano cercano haría que la query dijera
  "oculto" en falso.
- Las máscaras de color y profundidad se restauran siempre, aunque haya un error.
- Las queries se reutilizan entre fotogramas, porque moderngl 5.13 no permite liberarlas.
- El LOD se sigue calculando para todas las instancias; el culling solo decide cuáles se
  dibujan.

### 4.3 Por qué no cambia la imagen

La caja de un nodo de la BVH contiene las cajas de todas sus instancias. Si ningún píxel de
la caja pasa el test de profundidad, ninguna instancia de dentro puede verse. Los
ocluidores y los candidatos visibles se dibujan igual que sin culling.

### 4.4 Modos (tecla F2)

| Modo | Qué hace |
|------|----------|
| apagada (por defecto) | Camino de siempre: sin queries, se dibujan todas las instancias |
| medir | Lanza las queries y cuenta lo que se descartaría, pero dibuja todo |
| culling | No dibuja los grupos tapados |

- El panel muestra grupos consultados, grupos ocultos e instancias descartadas.
- Con **W**, las cajas de los grupos ocultos se dibujan **en rojo**.

### 4.5 Relajación formal del spec

- Supuesto **G19** y requisito **R37**: el único culling permitido es este, y solo con el
  modo "culling" activo.
- G7, R19.1, R19.4 y "Fuera de alcance" llevan ahora "salvo R37", sin borrar su contenido.
- `GL_CULL_FACE` sigue fijo y desactivado. Los experimentos E6–E11 se ejecutan siempre con
  la oclusión apagada y dan los mismos resultados que antes.

### 4.6 Parámetros (`config/settings.json`, bloque `scene3d`)

| Clave | Por defecto | Qué controla |
|-------|-------------|--------------|
| `occlusion_bvh_depth` | 6 | Profundidad de la BVH a la que se forman los grupos |
| `occlusion_occluder_frac` | 0,25 | Fracción de grupos cercanos que se dibujan como ocluidores |
| `occlusion_min_samples` | 0 | Píxeles mínimos para considerar visible un grupo |
| `extent` | 20 | Semilado del cubo donde se reparten las instancias |

### 4.7 Experimento E12

- Compara oclusión apagada frente a culling con 1.000, 10.000 y 50.000 instancias.
- Añade una **escena densa** (las mismas 10.000 instancias con `extent` 8) y un barrido de
  la fracción de ocluidores (0,1 / 0,25 / 0,5).
- Mide triángulos, instancias dibujadas, grupos consultados y ocultos, tiempo de GPU, coste
  de las queries en CPU y PSNR/SSIM frente a la imagen sin culling.
- *Números a escala real pendientes de medir con `main.py --experiments --scene3d`.*

**Qué se espera:** en la escena dispersa por defecto se tapa poco y los grupos son grandes
(unas 150 instancias por caja), así que el culling ahorra poco y la espera a la GPU puede
costar más de lo que ahorra. En la escena densa se tapa mucho más. Lo que manda es la
**densidad** de la escena y el **tamaño de los grupos**, más que el número total de
objetos.

---

## 5. Mapa de teclas nuevas

| Tecla | Acción |
|-------|--------|
| I | Modo de LOD: por instancia → BVH exacto → BVH grupos |
| W | Alambre de la BVH on/off (rojo: grupos ocultos por la oclusión) |
| Q / E | Bajar / subir la profundidad del árbol mostrada |
| F2 | Oclusión: apagada → medir → culling |

Siguen disponibles las teclas 3D anteriores: K (cámara), J (LOD on/off), U (vista de
niveles), Y (selección), T (volumen), F (histéresis), Z (alambre por instancia), A/D
(modelo).

---

## 6. Cómo probarlo

```powershell
# Escena 3D por defecto
.\.venv\Scripts\python.exe main.py --scene3d

# Experimentos E6–E12 sin ventana (resultados en results\experimentos3d_<fecha>\)
.\.venv\Scripts\python.exe main.py --experiments --scene3d
```

**Qué observar:**

1. **W** y luego **E** varias veces: el alambre baja de una caja que envuelve toda la escena
   a miles de cajas pequeñas. **T** cambia entre esferas, AABB y OBB.
2. **I** con **U** activo: el modo exacto no cambia la imagen; el modo grupos colorea por
   bloques.
3. **F2** dos veces (culling) con **W** activo: aparecen en rojo los grupos que no se
   dibujan y la imagen no cambia. El panel muestra cuántas instancias se descartan.
4. Para ver más culling, poner `"extent": 8.0` en `config/settings.json` (y dejarlo luego en
   20).

---

## 7. Calidad y verificación

- **Tests automáticos:** la suite pasó de 907 tests antes de la Fase 10 a **1.148** al final.
- **Tests de propiedades (Hypothesis)**, con escenas y cámaras aleatorias:
  - cada instancia está en exactamente una hoja;
  - todo nodo contiene a sus instancias, con los tres tipos de volumen;
  - el padre contiene a sus hijos;
  - el LOD exacto coincide con la fuerza bruta (por tamaño y distancia, con y sin
    histéresis);
  - el corte por grupos cubre todas las instancias;
  - ocluidores y candidatos reparten el corte completo.
- **Tests de GPU:**
  - caja delante de la cámara → visible; detrás de un muro → 0 píxeles; fuera de la vista
    → 0;
  - las queries no modifican ni la imagen ni el z-buffer;
  - escena "muro" (un objeto grande delante de 40 pequeños): se descartan al menos 30 y la
    imagen es **idéntica píxel a píxel**;
  - escena aleatoria con los tres modos de LOD y los tres volúmenes: más del **99,9 %** de
    los píxeles idénticos.
- **No regresión:** con la oclusión apagada, E6–E11 dan los mismos resultados que antes.
- **Sin dependencias nuevas:** `requirements.txt` sigue con moderngl, glfw, Pillow y numpy.

---

## 8. Referencias

- Rusinkiewicz, S. y Levoy, M. (2000). *QSplat: A Multiresolution Point Rendering System for
  Large Meshes.* SIGGRAPH 2000.
- MacDonald, J. D. y Booth, K. S. (1990). *Heuristics for ray tracing using space
  subdivision.* The Visual Computer. (Origen de la SAH.)
- Bittner, J. et al. (2004). *Coherent Hierarchical Culling: Hardware Occlusion Queries Made
  Useful.* Eurographics 2004.
- Especificación de OpenGL 3.3 core: occlusion queries (`GL_SAMPLES_PASSED`).
