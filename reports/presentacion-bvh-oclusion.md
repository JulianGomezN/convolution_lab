# Jerarquía de volúmenes envolventes (BVH) y occlusion queries

Documento fuente para generar una presentación (por ejemplo con NotebookLM). Resume lo implementado en las dos últimas fases de la etapa 3D del proyecto "Laboratorio interactivo de máscaras de convolución" (Computación Gráfica): la **Fase 10**, una BVH sobre los objetos de la escena, y la **Fase 11**, occlusion culling con occlusion queries de OpenGL.

Público: profesor y compañeros del curso. Idioma: español. Duración sugerida: 12–15 diapositivas.

---

## 1. Contexto del proyecto

- El proyecto es un **pipeline gráfico en dos etapas**:
  1. **Etapa de geometría (3D):** dibuja una escena con miles de objetos en un framebuffer fuera de pantalla de 1280×720 y decide con cuánto detalle se dibuja cada uno (**Level of Detail, LOD**).
  2. **Etapa de imagen (2D):** aplica máscaras de convolución (Sobel, Canny, desenfoques) sobre el resultado.
- La escena por defecto tiene **10.000 instancias** de un nudo toroidal repartidas al azar en un cubo de 40 unidades de lado, con semilla fija (reproducible).
- Cada objeto tiene 5 niveles de detalle, de 16.384 a 192 triángulos.
- Fases previas: LOD por tamaño proyectado, tres volúmenes envolventes (esfera, AABB y OBB por PCA), histéresis contra el *popping*, experimentos E6–E10.
- Tecnología: Python, **moderngl** sobre **OpenGL 3.3 core**, numpy para toda la lógica de CPU. Sin compute shaders. GPU integrada AMD Radeon 680M, Windows 11.
- Regla del enunciado: **"solo LOD, sin culling"**. La Fase 10 la respeta; la Fase 11 la relaja de forma acotada y activable.

---

## 2. Fase 10 — Jerarquía de volúmenes envolventes (BVH)

### 2.1 Qué es una BVH

- Un **árbol binario** cuyas hojas son grupos de objetos cercanos y cuyos nodos internos envuelven a sus hijos con un volumen sencillo.
- Es la estructura clásica de los trazadores de rayos y de los motores de juego para acelerar consultas espaciales (colisiones, picking, culling).
- Aquí se construye **sobre las 10.000 instancias** de la escena, no sobre los triángulos de una malla.

### 2.2 Decisiones de diseño

| Decisión | Elección | Motivo |
|---|---|---|
| Usos de la BVH | LOD jerárquico + visualización y estadísticas | Respetar "sin culling" en esta fase |
| Volumen de los nodos | Los tres: esfera, AABB y OBB | Comparar su ajuste; la tecla T elige cuál se usa |
| Construcción | **SAH** (Surface Area Heuristic) por bins | Estándar de la industria; nodos más ajustados que partir por la mediana |
| Estructura | Arrays planos de numpy | Determinista, rápida y sin recursión |
| Escena | Estática: el árbol se construye una vez | No hay objetos en movimiento |

### 2.3 Construcción con SAH

- En cada nodo se reparten los centros de los objetos en **12 bins** por eje y se prueban los 11 cortes de cada eje.
- Se elige el corte que minimiza el **coste SAH**: `A(izq)·n_izq + A(der)·n_der`, donde `A` es el área de la caja de cada lado y `n` el número de objetos.
- Idea: la probabilidad de que un rayo o una consulta toque una caja es proporcional a su área, así que conviene cajas pequeñas con muchos objetos.
- Un nodo es hoja con 8 objetos o menos, o cuando partir no mejora el coste.
- Desempate estable (primer eje, primer corte) → **la construcción es determinista**.
- Se verificó con tests que el coste SAH es **menor o igual** que el de partir por la mediana (10.000 objetos).

### 2.4 Volúmenes de los nodos

Se calculan de abajo arriba, en tiempo lineal:

- **AABB:** unión de las cajas de los hijos.
- **Esfera:** la esfera mínima que contiene las dos esferas hijas.
- **OBB:** PCA (componentes principales) sobre las 16 esquinas de las dos OBB hijas.

Como los objetos no rotan (solo escala y traslación), el volumen de cada objeto es exacto, y se garantiza por tests que **cada nodo contiene a todos sus objetos**.

### 2.5 Dos modos de LOD con la BVH (tecla I)

| Modo | Cómo elige el nivel | Resultado |
|---|---|---|
| Por instancia | Fuerza bruta: calcula el tamaño en pantalla de cada objeto | Referencia |
| **BVH exacto** | Acota el tamaño proyectado de todo un nodo (distancia mínima/máxima a la cámara y radio mínimo/máximo). Si todo el nodo cae en un único nivel, lo asigna entero sin mirar sus objetos; si no, baja por el árbol | **Idéntico** a la fuerza bruta (verificado con tests de propiedades con Hypothesis) |
| **BVH grupos** (HLOD) | Baja mientras el nodo se vea mayor de 64 px; todos los objetos del nodo de corte comparten nivel | Más grueso, por grupos; menos *popping* |

Ningún modo descarta objetos: el corte del árbol siempre cubre las 10.000 instancias.

### 2.6 Visualización (teclas W, Q, E)

- **W** dibuja en alambre las cajas o esferas de la jerarquía.
- **Q / E** bajan y suben por los niveles del árbol (de la raíz a las hojas).
- **T** cambia el volumen mostrado: esfera (cian), AABB (verde), OBB (magenta).
- El panel muestra el modo, la profundidad y los nodos visitados.

### 2.7 Resultados (experimento E11, 30 poses de cámara)

| | 1.000 inst. | 10.000 inst. | 50.000 inst. |
|---|---|---|---|
| Tiempo de construcción (SAH + esferas) | 0,06 s | 0,7 s | 3,6 s |
| Profundidad del árbol | 9 | 13 | 15 |
| Nodos | 349 | 3.503 | 17.639 |
| Selección por instancia (CPU) | 0,11 ms | 0,54 ms | 3,5 ms |
| Selección BVH exacto (CPU) | 0,75 ms | 1,8 ms | 6,9 ms |
| Cambios de nivel por instancia | 440 | 4.410 | 21.506 |
| Cambios de nivel BVH grupos (esfera) | 56 | 756 | 5.722 |

**Solapamiento entre hermanos** (suma de volúmenes de los hijos / volumen del padre; menor es mejor), con 10.000 objetos: **OBB 0,65 < esfera 0,89 < AABB 1,03**.

Conclusiones:

1. **El modo exacto es correcto pero no más rápido.** numpy calcula los 10.000 objetos en una sola operación vectorizada, y con la cámara dentro de la escena el árbol visita ~80 % de los nodos. La ventaja teórica de la BVH (visitar pocos nodos) solo aparece con la cámara lejos. Es un resultado honesto y útil: la estructura de datos "mejor" en teoría depende del hardware y del lenguaje.
2. **El modo por grupos reduce el popping ~6 veces** (4.410 → 756 cambios de nivel) a cambio de enviar algo más de triángulos.
3. **Las OBB dan la jerarquía más ajustada**, coherente con que la OBB por PCA se adapta a la forma.

---

## 3. Fase 11 — Occlusion queries y occlusion culling

### 3.1 El problema

- Con la cámara dentro de una nube de objetos, muchos quedan **tapados** por los de delante, pero la GPU los dibuja igual y luego el z-buffer descarta sus píxeles.
- **Occlusion culling**: no enviar a la GPU lo que no se va a ver.
- OpenGL 3.3 ofrece **occlusion queries** (`GL_SAMPLES_PASSED`): se dibuja una geometría de prueba y la GPU responde cuántos píxeles habrían pasado el test de profundidad.

### 3.2 Relajación acotada de la regla "sin culling"

- El enunciado prohibía todo culling. Igual que antes se relajó otra restricción solo para la etapa 3D, aquí se relaja **solo para este modo**:
  - **apagado por defecto**: con él apagado, la app, los tests y los experimentos anteriores dan exactamente lo mismo que antes;
  - activable con **F2**;
  - documentado formalmente en el spec (supuesto G19, requisito R37).

### 3.3 Algoritmo de dos fases

1. **Planificar (CPU):** se toman los nodos de la BVH a profundidad 6 (≈64 grupos) y se ordenan por distancia a la cámara. El 25 % más cercano son los **ocluidores**; el resto, **candidatos**.
2. **Dibujar los ocluidores** con normalidad. Su z-buffer es el "muro".
3. **Consultar los candidatos en lote:** para cada uno se dibuja su caja AABB contra ese z-buffer, **sin escribir color ni profundidad**, dentro de una occlusion query. Todas se lanzan antes de leer ninguna → **una sola espera a la GPU por fotograma**.
4. **Dibujar solo los candidatos visibles** (con más de 0 píxeles).

Detalles técnicos:

- Un candidato con la cámara dentro de su caja (o casi) se da por visible sin query: el plano cercano recortaría la caja y la query diría "oculto" en falso.
- Las queries se reutilizan entre fotogramas (moderngl 5.13 no permite liberarlas).
- Las máscaras de color y profundidad se restauran siempre, aunque haya un error.

### 3.4 Por qué es conservador

- La caja de un nodo de la BVH contiene las cajas de todos sus objetos (no hay rotación por objeto).
- Si **ningún píxel de la caja** pasa el test de profundidad, ningún objeto de dentro puede verse.
- Por tanto, la imagen con culling es **la misma** que sin culling. Verificado:
  - escena "muro" (un objeto grande delante de 40 pequeños): se descartan al menos 30 de los 40 y la imagen es **idéntica píxel a píxel**;
  - escena aleatoria, en los tres modos de LOD y con los tres volúmenes: más del **99,9 %** de los píxeles idénticos.

### 3.5 Modos (tecla F2)

| Modo | Qué hace |
|---|---|
| apagada | Lo de siempre: sin queries, se dibujan todos los objetos |
| medir | Lanza las queries y cuenta lo que se descartaría, pero dibuja todo |
| culling | No dibuja los grupos tapados |

- El panel muestra grupos consultados, grupos ocultos e instancias descartadas.
- Con **W**, las cajas de los grupos ocultos se dibujan **en rojo**.
- El LOD se sigue calculando para todos los objetos; el culling solo decide cuáles se dibujan.

### 3.6 Experimento E12

- Compara oclusión apagada frente a culling con 1.000, 10.000 y 50.000 objetos.
- Añade una **escena densa** (los mismos 10.000 objetos en un cubo de 16 unidades de lado en lugar de 40) para el caso favorable, y un barrido de la fracción de ocluidores (10 %, 25 %, 50 %).
- Mide: triángulos, instancias dibujadas, grupos ocultos, tiempo de GPU, coste de las queries en CPU, y PSNR/SSIM frente a la imagen sin culling.
- *Los números a escala real están pendientes de ejecutar (`main.py --experiments --scene3d`); insertar aquí la tabla de `manifest_3d.csv` (filas E12).*

### 3.7 Lo que se espera y por qué

- **Escena dispersa (por defecto):** se tapa poco y los grupos son grandes (≈150 objetos por caja); una caja grande casi nunca queda tapada entera. Además, cada fotograma espera a la GPU para leer las queries. Es probable que el culling ahorre poco o incluso cueste más.
- **Escena densa:** muchos objetos detrás de un "muro" de objetos cercanos; es donde el culling muestra su ventaja.
- Factores que mandan: **densidad** de la escena y **tamaño de los grupos** (`occlusion_bvh_depth`), más que el número total de objetos. Grupos más pequeños descartan más pero lanzan más queries.
- El LOD ya abarata los objetos lejanos, así que el culling gana más cuando lo tapado está cerca y se dibuja con mucho detalle.

---

## 4. Cómo se verificó (calidad)

- **Tests automáticos:** la suite del proyecto pasó de 907 tests (antes de la Fase 10) a **1.145** tras la Fase 11.
- **Tests de propiedades (Hypothesis):** miles de escenas y cámaras aleatorias para comprobar que
  - cada objeto está en exactamente una hoja del árbol;
  - todo nodo contiene a sus objetos, con los tres tipos de volumen;
  - el LOD por BVH exacto coincide con la fuerza bruta;
  - ocluidores y candidatos reparten todos los objetos.
- **Tests de GPU:** caja delante → visible; caja tras un muro → 0 píxeles; caja fuera de la vista → 0; las queries no modifican la imagen ni el z-buffer.
- **No regresión:** con la oclusión apagada, los experimentos E6–E11 dan exactamente los mismos resultados.

---

## 5. Controles para la demo

```powershell
.venv\Scripts\python.exe main.py --scene3d
```

| Tecla | Acción |
|---|---|
| K + flechas / RePág-AvPág | Orbitar y acercar/alejar la cámara |
| I | Modo de LOD: por instancia → BVH exacto → BVH grupos |
| U | Colorear cada objeto según su nivel de LOD |
| W | Alambre de la BVH (rojo: grupos ocultos por la oclusión) |
| Q / E | Bajar / subir por los niveles del árbol |
| T | Volumen: esfera → AABB → OBB |
| F2 | Oclusión: apagada → medir → culling |

Guion sugerido de la demo:

1. Pulsar **W** y recorrer el árbol con **E**: de una caja que envuelve toda la escena a miles de cajas pequeñas.
2. Pulsar **T** para ver la diferencia de ajuste entre esferas, AABB y OBB.
3. Pulsar **I** y **U**: el modo exacto no cambia la imagen; el modo grupos colorea por bloques.
4. Pulsar **F2** dos veces (culling) con **W** activo: aparecen en rojo los grupos que no se dibujan, y la imagen no cambia.

---

## 6. Mensajes clave para la presentación

1. **Una misma estructura, dos usos:** la BVH organiza el LOD por grupos y, en la fase siguiente, es la base del occlusion culling.
2. **SAH en lugar de la mediana:** cajas más ajustadas; la OBB da el menor solapamiento.
3. **Correcto no siempre es más rápido:** el LOD exacto con BVH da lo mismo que la fuerza bruta, pero numpy vectorizado ya es muy rápido. Medir antes de suponer.
4. **Culling sin cambiar la imagen:** el algoritmo de dos fases es conservador por construcción, y los tests lo demuestran píxel a píxel.
5. **El culling depende de la escena:** en escenas dispersas apenas ayuda; en escenas densas sí. Por eso el experimento incluye las dos.
6. **Reglas del curso respetadas:** OpenGL 3.3, sin dependencias nuevas, y la relajación de "sin culling" acotada, activable y documentada.

---

## 7. Referencias

- Rusinkiewicz, S. y Levoy, M. (2000). *QSplat: A Multiresolution Point Rendering System for Large Meshes.* SIGGRAPH 2000. (Jerarquía de esferas envolventes para LOD dependiente de la vista.)
- Levoy, M. et al. (2000). *The Digital Michelangelo Project.* SIGGRAPH 2000. (Referencia metodológica; no se usan sus datos.)
- MacDonald, J. D. y Booth, K. S. (1990). *Heuristics for ray tracing using space subdivision.* The Visual Computer. (Origen de la heurística de área de superficie, SAH.)
- Bittner, J. et al. (2004). *Coherent Hierarchical Culling: Hardware Occlusion Queries Made Useful.* Eurographics 2004. (Occlusion queries sobre jerarquías.)
- Especificación de OpenGL 3.3 core: occlusion queries (`GL_SAMPLES_PASSED`).
