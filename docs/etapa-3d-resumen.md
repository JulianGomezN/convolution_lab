# Etapa 3D del Laboratorio de Convolución: LOD y Volúmenes Envolventes

Documento de síntesis del trabajo realizado en la etapa de geometría 3D del proyecto.
Pensado como fuente para generar una presentación.

---

## 1. Visión general del proyecto

El proyecto es un **laboratorio interactivo de máscaras de convolución** que evolucionó
hasta convertirse en un **pipeline gráfico de dos etapas**:

1. **Etapa de geometría (3D, la nueva):** decide con cuánto detalle se dibuja cada objeto
   (Level of Detail, LOD) y renderiza la escena en un framebuffer fuera de pantalla.
2. **Etapa de imagen (2D, la existente):** aplica convolución (kernels, Sobel, Canny, lupa,
   capturas) sobre el resultado de la etapa 3D.

La escena 3D es una **fuente de entrada más** del pipeline 2D, igual que lo fue el vídeo:
la textura de color del render 3D sustituye a la imagen de entrada y pasa por los mismos
filtros 2D sin cambiarlos.

**Hilo conceptual.** El LOD de texturas (mipmaps) se construye *filtrando antes de reducir*
(una convolución pasa-bajos que evita el aliasing). Este proyecto lleva esa idea a la
**geometría**: los niveles de LOD reducen el detalle geométrico, y el **error visual** que
introduce esa reducción se mide con la etapa de imagen (PSNR, SSIM, diferencia de bordes).
La geometría decide el detalle; la imagen lo mide.

**Referencia metodológica.** El diseño se inspira en el proyecto *Digital Michelangelo*
(Levoy et al., 2000) y en el sistema **QSplat** (Rusinkiewicz y Levoy, 2000), que usa una
jerarquía de esferas envolventes para controlar el detalle dependiente de la vista. Solo se
cita como referencia bibliográfica; no se usan sus datos.

**Restricciones técnicas:** OpenGL 3.3 core como máximo (sin compute shaders), Python con
moderngl, Windows 11, GPU integrada (AMD Radeon 680M), textos en español.

---

## 2. Conceptos clave

- **LOD (Level of Detail):** cada objeto tiene 4 o 5 versiones discretas, de más a menos
  triángulos. Se dibuja la versión adecuada al tamaño del objeto en pantalla, ahorrando
  triángulos sin pérdida visible de calidad.
- **Volumen envolvente:** forma simple (esfera, caja) que contiene todos los vértices de una
  malla. Sirve para estimar cuánto ocupa el objeto en pantalla y así elegir su nivel de LOD.
  - **Esfera:** centro + radio.
  - **AABB** (*Axis-Aligned Bounding Box*): caja alineada a los ejes.
  - **OBB** (*Oriented Bounding Box*): caja orientada según la forma del objeto, calculada
    por análisis de componentes principales (PCA) con numpy.
- **Tamaño proyectado:** tamaño en píxeles del volumen envolvente proyectado en pantalla.
  Fórmula: `px ≈ H·r / (d·tan(fov/2))`, donde `r` es el radio efectivo del volumen, `d` la
  distancia a la cámara, `H` el alto de pantalla y `fov` el campo de visión.
- **Histéresis:** banda en los umbrales de cambio de nivel que evita el *popping* (saltos
  bruscos de nivel cuando un objeto queda justo en un umbral).
- **Ajuste (*fit ratio*):** razón entre el volumen del envolvente y el de la malla; cuanto
  más cercano a 1, mejor se ajusta. La OBB nunca ajusta peor que la AABB.

**Principio importante: NO hay culling de ningún tipo** (salvo el occlusion culling
activable de la Fase 11, apagado por defecto). Los volúmenes envolventes solo
sirven para elegir el nivel de detalle, **nunca para descartar objetos**. Todas las N
instancias se dibujan siempre; lo único que cambia es su nivel de LOD. Esto es una
restricción explícita del proyecto (requisito R19).

---

## 3. Funcionalidades de la etapa 3D

Se abre con `python main.py --scene3d` (mutuamente excluyente con `--image` y `--video`).

- **Escena con instancing:** miles de instancias (1.000 / 10.000 / 50.000) generadas con
  semilla fija, dibujadas con una llamada instanciada por nivel de LOD.
- **Mallas procedurales deterministas:** icosferas (subdivisión 0–4) y un nudo toroidal.
- **Cámara órbita:** yaw/pitch con las flechas, dolly (acercar/alejar) con RePág/AvPág.
- **Selección de LOD** por tamaño proyectado o por distancia (alternable en vivo).
- **Tres volúmenes envolventes** (esfera / AABB / OBB) elegibles en vivo.
- **Histéresis** activable para comparar el popping con y sin ella.
- **Efectos de imagen sobre la escena:** contornos estilo cómic (Sobel sobre profundidad y
  normales), bloom, y el pipeline Canny completo.
- **Métricas de error visual del LOD:** PSNR, SSIM y diferencia de bordes (en numpy).
- **Experimentos reproducibles** (E6–E11) sobre una trayectoria de cámara determinista.
- **BVH sobre las instancias** (Fase 10): LOD jerárquico exacto o por grupos y alambre de la
  jerarquía por profundidad, sin culling.

### Mapa de teclas 3D

Una tecla de alternancia (**K**) conmuta las flechas y RePág/AvPág entre "Canny" (2D) y
"cámara" (3D), para no colisionar con los controles 2D ni con el teclado español.

| Tecla | Acción |
|-------|--------|
| K | Conmuta flechas / RePág-AvPág entre Canny (2D) y cámara (3D) |
| J | Activa / desactiva el LOD |
| U | Vista de niveles coloreada (cada objeto según su nivel) |
| Y | Selección por tamaño proyectado / por distancia |
| T | Cambia el volumen envolvente: esfera → AABB → OBB |
| F | Activa / desactiva la histéresis |
| Z | Muestra / oculta los volúmenes en alambre (wireframe) |
| I | Modo de LOD: por instancia → BVH exacto → BVH grupos |
| W | Alambre de la BVH on/off |
| Q / E | Profundidad de la BVH mostrada |
| F2 | Occlusion queries: apagada → medir → culling |
| Flechas | Órbita de cámara (en modo cámara) |
| RePág / AvPág | Dolly: acercar / alejar (en modo cámara) |

---

## 4. Trabajo realizado en esta sesión

Se abordaron dos mejoras, cada una con su propio ciclo de implementación y revisión de
código independiente. Ambas quedaron **aprobadas en revisión** y publicadas en GitHub.

### Mejora 1 — Hacer visible el cambio de volumen envolvente (commit `90e7f1b`)

**Problema detectado al probar la app.** Al pulsar **T** para cambiar de volumen
(esfera → AABB → OBB), casi no se percibía ningún cambio. Causas:

1. El wireframe solo aparecía si además se pulsaba Z; con solo T no se veía nada.
2. El radio efectivo estaba forzado a ser igual (1.0) para los tres volúmenes, así que la
   elección de LOD apenas cambiaba.
3. Los tres volúmenes se dibujaban en el mismo color (amarillo).
4. Las líneas del alambre quedaban medio ocultas entre la geometría.

**Soluciones implementadas (A, B, C, E):**

- **A — Color por tipo de volumen:** esfera = **cian**, AABB = **verde**, OBB = **magenta**.
  El cambio al pulsar T es inmediato y evidente.
- **B — Auto-mostrar al cambiar:** pulsar **T** muestra el alambre automáticamente (un
  "flash" transitorio); la siguiente tecla 3D lo apaga. **Z** sigue como interruptor manual
  independiente.
- **C — Alambre legible:** las líneas se dibujan por encima de la geometría (sin test de
  profundidad), con grosor de línea y color plano brillante, para que se lean bien.
- **E — Efecto real en el LOD:** se eliminó el radio forzado y ahora el **radio efectivo se
  calcula a partir de los vértices reales de cada malla**. Así, cambiar de volumen cambia de
  verdad el tamaño proyectado y se ve a los objetos saltar de nivel. La escena por defecto
  usa el nudo toroidal, donde esfera, AABB y OBB difieren claramente.

**Decisión de diseño con visión de futuro:** el radio efectivo se calcula desde la malla
real (sin asumir que es una icosfera), de modo que la mejora sirva también para mallas OBJ
cargadas por el usuario.

**Garantías mantenidas:** sin culling (todas las instancias se siguen dibujando), selección
monótona con la distancia, triángulos estrictamente decrecientes por nivel, shaders 2D y sus
tests intactos, sin dependencias nuevas.

### Mejora 2 — Cargar mallas OBJ del usuario y modelos de ejemplo (commit `b8b581b`)

**Objetivo.** Permitir al usuario cargar sus propias escenas OBJ por línea de comandos, y
dejar varios modelos de ejemplo listos para probar.

La carga de OBJ por CLI (`python main.py --scene3d <ruta.obj>`) ya existía; el trabajo fue
ampliar los ejemplos y verificar/documentar la ruta de carga.

**Cuatro modelos de ejemplo CC0, deterministas,** generados con `tools/make_model.py`:

| Modelo | Descripción | Para qué sirve |
|--------|-------------|----------------|
| `icosfera_cc0.obj` | Esfera de referencia | Caso base, los tres volúmenes casi coinciden |
| `prisma_alargado_cc0.obj` | Prisma 3:1:1 | La esfera envuelve mucho más que la AABB/OBB |
| `prisma_oblicuo_cc0.obj` | Prisma rotado 45° (horneado en los vértices) | Los tres volúmenes difieren claramente (esfera 19.1 / AABB 13.8 / OBB 6.0); el mejor para ver el efecto de la Mejora 1 |
| `cruz_cc0.obj` | Forma no convexa | Caso difícil para los volúmenes envolventes |

Las caras están teseladas para generar 5 niveles de LOD por decimación sin degenerar.

**Verificación y documentación:**

- Códigos de salida confirmados: ruta inexistente / extensión no admitida / OBJ corrupto →
  **código 2**; decimación sin librería instalada → **código 5**.
- README actualizado: cómo cargar un OBJ propio, tabla de ejemplos, y el requisito de instalar
  `requirements-3d.txt` para la decimación.

**Decisión sobre dependencias:** los modelos de ejemplo **requieren** las librerías opcionales
de decimación (OpenMesh o, como respaldo, fast-simplification) para generar los niveles de LOD.
No funcionan "out of the box" sin ellas; esa fue una decisión consciente.

**Limitación conocida:** el alambre de los volúmenes asume que no hay rotación por instancia.
Por eso la rotación de `prisma_oblicuo_cc0` va "horneada" en los vértices del archivo, no
aplicada por instancia. Cablear rotación por instancia queda como trabajo futuro.

### Fase 10: jerarquía de volúmenes envolventes (BVH) sobre las instancias

**Qué es.** Un árbol binario sobre las N instancias de la escena (`src/scene3d/bvh.py`).
Cada nodo agrupa instancias cercanas y guarda una **esfera, una AABB y una OBB** que las
contienen; **T** elige el volumen activo, como antes.

**Construcción con SAH** (*Surface Area Heuristic*) por bins: en cada nodo se prueban
cortes por eje y se elige el que minimiza `A(izq)·n_izq + A(der)·n_der`. Determinista;
≈1 s para 10k instancias, una sola vez al abrir la escena.

**Dos usos, sin culling** (la BVH nunca descarta; todas las N instancias se dibujan):

1. **LOD jerárquico** (tecla **I**: por instancia → BVH exacto → BVH grupos).
   - *Exacto:* acota el tamaño proyectado de cada nodo; si todo el nodo cae en un nivel,
     lo asigna entero sin calcular sus instancias. Mismo resultado que la fuerza bruta
     (verificado con tests de propiedades).
   - *Grupos (HLOD):* baja mientras el nodo se vea mayor que `bvh_group_px`; todas las
     instancias del nodo de corte comparten nivel. Más grueso, menos cálculos.
2. **Visualización y medida:** **W** muestra el alambre de la jerarquía, **Q/E** suben y
   bajan por los niveles del árbol; el panel muestra modo, profundidad y nodos visitados.

**E11** compara los tres modos (tiempo de CPU, nodos visitados, PSNR/SSIM, popping) y los
tres volúmenes en la jerarquía (tiempo de construcción, profundidad, solapamiento).
Hallazgo esperable: con numpy la fuerza bruta ya es muy rápida, así que la ventaja del modo
exacto se mide en **nodos visitados** más que en milisegundos; las OBB dan el menor
solapamiento entre hermanos.

| Tecla | Acción |
|-------|--------|
| I | Modo de LOD: por instancia → BVH exacto → BVH grupos |
| W | Alambre de la BVH on/off |
| Q / E | Bajar / subir la profundidad del árbol mostrada |

### Fase 11: occlusion queries con culling activable

**Qué es.** Occlusion culling real con *occlusion queries* de OpenGL 3.3 sobre los nodos de
la BVH. Es la única excepción a "sin culling": una relajación acotada del requisito R19,
activable con **F2** y **apagada por defecto** (con ella apagada todo es como antes).

**Algoritmo de dos fases.** Se dibujan primero los nodos más cercanos (ocluidores); después
se consulta, en un solo lote, la caja de cada uno de los demás contra esa profundidad, sin
escribir color ni profundidad; solo se dibujan los que tienen muestras visibles. Es
conservador: la caja de un nodo contiene a todas sus instancias, así que la imagen con
culling es la misma que sin él.

**F2:** apagada → medir (cuenta lo que se descartaría, pero dibuja todo) → culling. Con W,
las cajas de los nodos ocultos se ven en rojo.

**E12** compara culling apagado y activo en la escena normal y en una densa (cubo de
semilado 8, solo en el experimento): instancias dibujadas, nodos ocultos, tiempo de GPU y
CPU, PSNR/SSIM. En la escena dispersa por defecto se tapa poco; la densa muestra el caso
favorable.

| Tecla | Acción |
|-------|--------|
| F2 | Oclusión: apagada → medir → culling |

---

## 5. Cómo probar la etapa 3D

Usar siempre el intérprete del entorno virtual (`python` a secas puede apuntar a otro
Python sin las dependencias):

```powershell
# Escena procedural por defecto
.\.venv\Scripts\python.exe main.py --scene3d

# Cargar un modelo de ejemplo (requiere requirements-3d.txt para la decimación)
.\.venv\Scripts\python.exe main.py --scene3d assets\models\prisma_oblicuo_cc0.obj
.\.venv\Scripts\python.exe main.py --scene3d assets\models\cruz_cc0.obj
.\.venv\Scripts\python.exe main.py --scene3d assets\models\prisma_alargado_cc0.obj
```

**Qué observar:** pulsar **T** varias veces y comprobar que (1) el cambio de volumen es
visible al instante, (2) cada volumen tiene su color (cian / verde / magenta), (3) el alambre
se lee sobre la escena, y (4) algún objeto cambia de nivel de LOD al cambiar de volumen.

---

## 6. Calidad y estado del código

- **Tests automáticos:** la suite completa pasa en verde (925 tests tras la Mejora 2). Cada
  cambio añadió tests propios: color del wireframe por tipo, auto-flash al pulsar T, radio
  efectivo real, carga de cada modelo de ejemplo y determinismo del generador.
- **Revisión de código:** ambas mejoras pasaron una revisión semántica independiente con
  veredicto **APPROVED**.
- **Sin regresión** de la etapa de imagen 2D ni de sus restricciones.
- **Publicado en GitHub:** rama `main` del repositorio `convolution_lab`, commits `90e7f1b`
  y `b8b581b`.

---

## 7. Mensajes clave para la presentación

1. **Un pipeline de dos etapas:** la geometría 3D decide el detalle (LOD); la imagen 2D mide
   el error que ese detalle introduce. La convolución conecta ambas.
2. **LOD sin culling:** se ahorran triángulos reduciendo detalle, nunca descartando objetos.
   Es una decisión de diseño explícita y verificada.
3. **Tres volúmenes envolventes comparables:** esfera, AABB y OBB, cada uno con distinto
   ajuste, y ahora **visualmente diferenciados** (color + alambre legible + efecto real en
   el LOD).
4. **Extensible por el usuario:** se pueden cargar modelos OBJ propios por CLI, con cuatro
   ejemplos CC0 incluidos que ilustran cómo la forma del objeto afecta a los volúmenes.
5. **Inspirado en QSplat / Digital Michelangelo:** LOD dependiente de la vista mediante
   volúmenes envolventes, llevado del dominio de texturas (mipmaps) al de la geometría.
6. **Trabajo con calidad asegurada:** implementación + revisión independiente + tests en
   verde, publicado en GitHub.
