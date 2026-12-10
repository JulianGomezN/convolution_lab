# Laboratorio interactivo de máscaras de convolución

Aplicación de escritorio para Computación Gráfica. Carga una imagen, la sube a la GPU como textura y le aplica máscaras de convolución en fragment shaders de OpenGL 3.3 core (moderngl + GLFW). Se cambia de filtro, modo de borde, etapa del pipeline Canny y método de desenfoque en tiempo real con el teclado.

- La imagen se procesa y se dibuja a su resolución original; la ventana tiene un
  ancho mínimo de 1280 px para que el título muestre completo el estado actual.
- Solo se dibuja un quad de 4 vértices en coordenadas de recorte (±1). No hay matrices, cámara ni transformaciones geométricas.
- Toda la convolución ocurre en los shaders GLSL. La CPU solo calcula los pesos y fija los uniforms.

## Instalación

Requiere **Python 3.11 a 3.14** y un driver de GPU con OpenGL 3.3. El código es portable entre Windows y Linux; solo cambian los comandos del entorno virtual.

El rango de intérpretes lo marca numpy: desde la versión 2.3 numpy ya no admite Python 3.10, y las ruedas (wheels) precompiladas para Python 3.14 solo aparecen a partir de numpy 2.4. Por eso `requirements.txt` fija `numpy==2.4.1`, que ofrece ruedas para 3.11–3.14 en Windows y Linux. Con pins más antiguos (p. ej. `numpy==2.2.6`) en Python 3.14 no hay rueda y pip intenta compilar numpy desde el código fuente, lo que suele terminar en `metadata-generation-failed`.

Dependencias de ejecución (versiones exactas en `requirements.txt`): moderngl, glfw, Pillow y numpy.

### Windows 11 (PowerShell)

Funciona en Windows nativo, sin WSL.

```powershell
cd ruta\al\proyecto
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Para ejecutar los tests:
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

En Windows el ejecutable del entorno es `.venv\Scripts\python.exe`; es el que se usa en todos los ejemplos de este README.

### Linux (bash)

Probado en Arch Linux con Python 3.14. glfw necesita las bibliotecas del sistema de OpenGL y del servidor gráfico (X11 o Wayland); en una instalación de escritorio ya suelen estar. Si falta alguna, instálala con el gestor de paquetes de tu distribución (en Arch, por ejemplo, `sudo pacman -S --needed mesa libglvnd libx11`).

```bash
cd /ruta/al/proyecto
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
# Para ejecutar los tests:
.venv/bin/python -m pip install -r requirements-dev.txt
```

En Linux el ejecutable del entorno es `.venv/bin/python`. Donde los ejemplos de abajo usen `.venv\Scripts\python.exe`, sustitúyelo por `.venv/bin/python` y cambia las barras `\` de las rutas por `/`.

### Errores de OpenGL al arrancar

Si al arrancar aparece "Error de OpenGL" (código 3): en Windows lo habitual es que falte el driver del fabricante, que la sesión sea de Escritorio Remoto o que Windows esté usando el "Adaptador de pantalla básico de Microsoft"; en Linux suele deberse a una sesión remota o sin aceleración, a drivers Mesa/propietarios incompletos o a ejecutar sin un servidor gráfico (X11/Wayland) activo.

## Ejecución

```powershell
# Genera las imágenes sintéticas de prueba en assets\images\ (orientacion, escalon, tablero, circulo, ruido)
.venv\Scripts\python.exe tools\make_test_images.py

# Modo interactivo (sin --image usa default_image de config\settings.json)
.venv\Scripts\python.exe main.py --image assets\images\orientacion.png

# Benchmark sin ventana: tabla en consola y results\benchmark_<fecha>.csv
.venv\Scripts\python.exe main.py --benchmark

# Todos los experimentos del informe: results\experimentos_<fecha>\ con manifest.csv
.venv\Scripts\python.exe main.py --experiments --image assets\images\orientacion.png
```

`--quick` (con `--benchmark` o `--experiments`) reduce el benchmark a 1 ejecución de calentamiento y 5 medidas por caso, para pruebas rápidas.

Al arrancar, la consola muestra GL_VERSION, GL_RENDERER, GL_VENDOR y `imagen WxH | ventana WxH`.

Códigos de salida: 0 normal, 1 error inesperado, 2 error de imagen, de vídeo o de apertura de la escena/malla 3D (no existe, no es válida o supera GL_MAX_TEXTURE_SIZE), 3 error de OpenGL/GLFW, 4 error de shader, 5 falta una dependencia opcional 3D (OpenMesh / fast-simplification) para decimar una malla externa, 130 Ctrl+C.

## Controles

| Tecla | Acción |
|---|---|
| 1–8 | Kernel: 1 identidad, 2 box, 3 gaussiano, 4 sharpen, 5 Sobel Gx, 6 Sobel Gy, 7 Laplaciano, 8 emboss |
| 0 | Kernel personalizado (`custom_kernel` de `config\settings.json`) |
| B | Modo de borde: zero → replicate → reflect → wrap |
| N | Normalización on/off (dividir por la suma si no es 0) |
| V | Mapeo de visualización en modo Kernel: recorte → \|v\| → offset 0.5 + 0.5·v |
| M | Modo: Kernel → Desenfoque → Unsharp |
| X | Perfil del modo Desenfoque: gaussiano / box de varianza equivalente |
| Arriba / Abajo | σ del desenfoque (0.5 a 10, paso 0.5); en Canny, σ del gaussiano de Canny |
| S | Desenfoque 2D directo / separable (Desenfoque, Unsharp y Canny) |
| RePág / AvPág | α de Unsharp (0 a 5, paso 0.25) o umbral alto de Canny (paso 0.05) |
| C | Pipeline Canny on/off (al salir vuelve al modo anterior) |
| Izquierda / Derecha | Etapa de Canny: Original, Gris, Blur H, Blur, Gx, Gy, Magnitud, Dirección, NMS, Clasificación, Bordes |
| L | Modo Lupa |
| G | Guardar captura del resultado visible en `results\` |
| P | Benchmark 2D frente a separable con el borde activo (CSV en `results\`) |
| R | Recargar `config\settings.json` |
| H | Mostrar los controles en consola |
| Esc | Salir |

El título de la ventana muestra siempre el estado: modo, kernel o etapa, borde, normalización, mapeo, σ, α, umbrales, 2D/separable y el tiempo de GPU del último procesado. Las flechas y RePág/AvPág responden a la autorrepetición. Se usa RePág/AvPág en lugar de +/- porque en el teclado español esas teclas no están donde GLFW las espera.

La imagen se dibuja centrada en la ventana. Las franjas restantes son intencionales y sirven
para que el título de estado tenga espacio sin deformar la imagen.

### Ideas para mejorar las franjas

- Usar un fondo gris azulado oscuro en lugar de negro puro, para que el contraste sea menos agresivo.
- Aplicar una versión ampliada y desenfocada de la propia imagen como fondo, manteniendo la imagen
  principal nítida al centro.
- Mostrar una cuadrícula o un patrón sutil en las franjas para que parezcan parte del visor.
- Mantener el fondo negro cuando se analizan bordes, ya que ofrece una referencia neutra y no altera
  la lectura de los resultados.

Actualmente las franjas laterales incluyen un HUD discreto con el nombre, la resolución y el modo
activo. El HUD solo pertenece a la ventana interactiva; las capturas siguen teniendo exactamente
el tamaño de la imagen y no incluyen esa información.

El marco de la imagen también cambia de color según el borde activo: rojo para `zero`, verde para
`replicate`, azul para `reflect` y violeta para `wrap`. Esto permite comparar visualmente las
opciones de borde sin confundirlas con el fondo.

### Kernel personalizado

Edita `config\settings.json` (matriz 3x3, fila superior primero) y pulsa 0. Con el kernel personalizado activo, al guardar el archivo se recarga solo en menos de 1 s. Si el JSON tiene un error, la consola indica la línea y la columna y se conserva la configuración anterior. Las demás claves (`sigma`, `canny_sigma`, `alpha`, `canny_high`, `canny_low_ratio`) fijan los valores iniciales.

### Capturas

G guarda un PNG del tamaño de la imagen con el mapeo aplicado, con nombres del tipo `results\20250307-090502_kernel_k5-sobel-gx_wrap_norm-si_vista-abs.png` (fecha_modo_kernel o etapa_borde_parámetros). La carpeta se crea si falta y la ruta se imprime en consola. La captura se dibuja con el mismo `display.frag` que la pantalla, así que es idéntica a lo que se ve.

## Vídeo

Además de imágenes fijas, la app acepta animaciones y vídeos con `--video RUTA`. El vídeo es solo otra fuente de entrada: cada frame se sube con un único `texture.write` a la misma textura de entrada W×H y pasa por los mismos shaders, el panel, la lupa y las capturas. La CPU solo decodifica; no filtra, no reescala ni opera entre píxeles vecinos. Se ignora el audio.

### Instalación opcional

Los GIF, APNG y WebP animados se leen con Pillow y no necesitan nada más. Para MP4, AVI, MKV, MOV y WebM hay que instalar `requirements-video.txt` después de `requirements.txt`. El modo imagen no lo necesita.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Solo para vídeo real (MP4, AVI, MKV, MOV, WebM):
.venv\Scripts\python.exe -m pip install -r requirements-video.txt
```

Versiones fijadas en `requirements-video.txt`: imageio==2.38.1 e imageio-ffmpeg==0.6.0. Las ruedas de imageio-ffmpeg incluyen el ejecutable de ffmpeg tanto para Windows como para Linux, así que no hace falta instalarlo aparte. hypothesis, que usan los tests de propiedades, está en `requirements-dev.txt`.

En Linux usa `.venv/bin/python` en lugar de `.venv\Scripts\python.exe` para instalar `requirements-video.txt`.

| Backend | Extensiones | Requiere `requirements-video.txt` |
|---|---|---|
| Pillow | .gif .png .apng .webp | No |
| imageio-ffmpeg | .mp4 .avi .mkv .mov .webm | Sí |

Las extensiones se comparan sin distinguir mayúsculas. Un PNG estático abierto con `--video` se trata como un vídeo de 1 frame.

### Ejecución

```powershell
# Genera la animación de prueba assets\videos\demo.gif (320x240, 60 frames de 50 ms)
.venv\Scripts\python.exe tools\make_test_video.py

# Reproduce la animación (solo Pillow, sin requirements-video.txt)
.venv\Scripts\python.exe main.py --video assets\videos\demo.gif

# Benchmark y experimentos sobre el frame 0 del vídeo
.venv\Scripts\python.exe main.py --benchmark --video assets\videos\demo.gif
.venv\Scripts\python.exe main.py --experiments --video assets\videos\demo.gif
```

El generador es determinista: dos ejecuciones dan los mismos frames y el mismo contenido de píxeles. La animación dura 3 s (20 fps) e incluye la "F" de `orientacion.png` desplazándose, una barra que gira, un marcador rojo fijo y un contador binario en la fila inferior que identifica el frame.

`--video` y `--image` son excluyentes. `--image` no cambia: con un GIF animado carga el primer frame como imagen fija, y con un `.mp4` termina con código 2 y pide usar `--video RUTA`.

Al abrir el vídeo, la consola muestra una línea como `Vídeo: demo.gif | 320x240 | 60 frames | 20.00 fps | backend Pillow`. El vídeo arranca reproduciéndose y con el bucle activado, a su velocidad real: si la GPU o el decodificado van por detrás, se saltan frames en lugar de ralentizar.

| Tecla | Acción |
|---|---|
| Espacio | Pausa / reproducir (en pausa en el último frame sin bucle, vuelve al frame 0) |
| . (punto) | Pausa y avanza un frame |
| , (coma) | Pausa y retrocede un frame |
| Inicio | Vuelve al frame 0 sin cambiar la pausa ni el bucle |
| O | Bucle on/off |

Las demás teclas funcionan igual que con una imagen, y los cambios de filtro se ven en vivo. Con una imagen fija estas cinco teclas no hacen nada. Punto y coma están en la misma posición en los teclados español y estadounidense.

El panel añade una sección "Vídeo" con el frame actual (`frame 12/240`, base 0, o `frame 12/?` si el total es desconocido), el instante de inicio del frame (`0.40 s`), los FPS nominales y efectivos (el efectivo muestra "—" en pausa o durante el primer segundo), "Reproduciendo" o "En pausa" y "bucle: sí/no". El título añade el frame y "pausa" o "reproduciendo". Con una imagen fija el panel y el título no cambian.

Las capturas (G) de un vídeo llevan el índice del frame con 5 dígitos, por ejemplo `results\20250307-090502_kernel_k5-sobel-gx_wrap_norm-si_vista-abs_f00012.png`. Guardar no pausa la reproducción.

`--benchmark` y `--experiments` aceptan `--video`, decodifican solo el frame 0 y lo usan como imagen de entrada. Los PNG de los experimentos son los mismos que con `--image`; `benchmark_<fecha>.csv` y `manifest.csv` añaden las columnas `video` (ruta) y `frame` (0).

### Sin el backend de vídeo

Si se abre un `.mp4`, `.avi`, `.mkv`, `.mov` o `.webm` sin haber instalado `requirements-video.txt`, la app no crea la ventana y termina con código 2. La consola muestra algo así:

```text
Error de vídeo: No se pudo abrir el vídeo.
Ruta: assets\videos\clip.mp4
Motivo: falta(n) imageio, imageio-ffmpeg; instálalo(s) con pip install -r requirements-video.txt (.venv\Scripts\python.exe -m pip install -r requirements-video.txt)
```

Se resuelve con:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-video.txt
```

Los demás errores de apertura (ruta inexistente o que no es un archivo, extensión no admitida, primer frame ilegible o tamaño mayor que GL_MAX_TEXTURE_SIZE) también empiezan por "Error de vídeo:" y terminan con código 2. Las imágenes y las animaciones GIF, APNG y WebP siguen funcionando sin imageio, que no se importa al arrancar.

### Dependencia opcional y licencias

El requisito R1.4 del spec original (solo moderngl, glfw, Pillow y numpy) se relaja únicamente para esta dependencia opcional. Sin `requirements-video.txt`, el proyecto cumple R1.4 tal cual y `requirements.txt` sigue teniendo esas cuatro dependencias.

- imageio: licencia BSD-2-Clause.
- imageio-ffmpeg: licencia BSD-2-Clause; el binario de ffmpeg que incluye se distribuye con licencia LGPL/GPL.

### Supuestos

- V1. Pillow siempre y el backend de vídeo como opción, con imageio e imageio-ffmpeg fijados en `requirements-video.txt`, separado de `requirements.txt`. R1.4 se relaja solo para esta dependencia.
- V2. El vídeo se abre con `--video RUTA`, excluyente con `--image`. `--image` no cambia: con un GIF animado carga el primer frame como imagen fija.
- V3. Se ignora el audio.
- V4. El tamaño W×H es el del primer frame y es constante. Pillow compone cada frame de la animación sobre el lienzo completo.
- V5. Si el archivo no declara FPS válidos (≤ 0, no finitos o > 240), se usan 25 fps. En animaciones se usa la duración de cada frame; las duraciones ≤ 0 ms cuentan como 100 ms, igual que en los navegadores.
- V6. La reproducción sigue el reloj de pared: si va por detrás, se saltan frames en vez de ralentizar. Los frames saltados se decodifican pero no se suben a la GPU.
- V7. Mientras se reproduce, se redibuja cada vez que cambia el frame actual. En pausa se vuelve al render bajo demanda.
- V8. Teclas nuevas: Espacio, punto, coma, Inicio y O. No chocan con las existentes y punto y coma están en el mismo sitio en los teclados ES y US.
- V9. El vídeo arranca reproduciéndose con el bucle activado. No hay control de velocidad.
- V10. `--benchmark` y `--experiments` aceptan `--video` y usan el frame 0 como imagen de entrada.
- V11. No se garantiza tiempo real por encima de 1920×1080 a 30 fps. El límite duro sigue siendo GL_MAX_TEXTURE_SIZE; el FPS efectivo del panel deja ver el coste de cada modo.
- V12. Retroceder un frame con el backend de vídeo puede requerir reabrir el archivo y avanzar hasta el índice pedido, sin latencia máxima fijada, porque ffmpeg no ofrece acceso aleatorio exacto por frame en todos los contenedores.

## Escena 3D (LOD y volúmenes envolventes)

📄 **Informe de la implementación del LOD:** [reports/informe-lod.md](reports/informe-lod.md)

📄 **Presentación de la BVH y las occlusion queries:** [reports/presentacion-bvh-oclusion.md](reports/presentacion-bvh-oclusion.md)

Además de imágenes y vídeos, la app puede usar una **escena 3D con Level of Detail (LOD)** como fuente de entrada, con `--scene3d`. El proyecto pasa a ser un pipeline en dos etapas: una **etapa de geometría** (nueva) dibuja la escena en un framebuffer fuera de pantalla de tamaño fijo, y la **etapa de imagen** (la de siempre) aplica convolución sobre el resultado. La textura de color del render 3D sustituye a la textura de entrada, igual que un frame de vídeo, así que kernels, bordes, Canny, lupa, panel y capturas funcionan sobre ella sin cambios en los shaders 2D.

El LOD de geometría es el análogo del LOD de texturas (mipmaps): se reduce el detalle donde no se nota en pantalla, y el **error visual** de esa reducción se mide con las herramientas de la etapa de imagen (PSNR, SSIM y diferencia de bordes con el Sobel existente). Referencia metodológica: el proyecto *Digital Michelangelo* de Stanford (Levoy et al. 2000) y el sistema **QSplat** (Rusinkiewicz y Levoy 2000), que usa una jerarquía de esferas envolventes para el LOD dependiente de la vista. No se usan ni se descargan datos de ese proyecto; se citan solo como referencia.

**Relajación acotada.** La restricción "sin transformaciones geométricas" (R2) se levanta **solo** para la etapa 3D: sus shaders de `shaders\scene3d\` usan matrices modelo/vista/proyección, construidas con numpy. La etapa de imagen 2D (quad fijo en ±1, `fullscreen.vert` sin uniforms, solo `texelFetch`) no cambia y sus tests siguen protegiéndola. **Sin culling de ningún tipo:** solo LOD. Los volúmenes envolventes miden el tamaño en pantalla, nunca descartan objetos.

Las mallas procedurales (icosferas con subdivisión 0–4 y un nudo toroidal) no necesitan dependencias nuevas: `requirements.txt` sigue con moderngl, glfw, Pillow y numpy. Las matrices de vista y proyección se construyen con numpy. OpenGL 3.3 core como máximo.

### Ejecución

```powershell
# Escena 3D procedural como fuente de entrada
.venv\Scripts\python.exe main.py --scene3d

# Con una malla externa (.obj u .ply) de assets\models\ (requiere requirements-3d.txt para el LOD por decimación)
.venv\Scripts\python.exe main.py --scene3d assets\models\prisma_oblicuo_cc0.obj

# Tu propia malla: pasa la ruta a tu .obj (o .ply ASCII); instala antes requirements-3d.txt
.venv\Scripts\python.exe main.py --scene3d ruta\a\tu_malla.obj

# Experimentos 3D E6-E12 sin ventana: results\experimentos3d_<fecha>\manifest_3d.csv
.venv\Scripts\python.exe main.py --experiments --scene3d

# Catálogo de modelos e importación (sin ventana)
.venv\Scripts\python.exe main.py --list-models
.venv\Scripts\python.exe main.py --import-model ruta\a\tu_malla.obj
```

`--scene3d` es excluyente con `--image` y `--video`. Al abrir, la consola muestra una línea como `Escena 3D: 1280x720 | 10000 instancias | semilla 1234 | formas: nudo_toroidal, icosfera | BVH SAH: hoja <= 8, 12 bins, grupos 64 px`. El tamaño del framebuffer, el número de instancias, la semilla, los umbrales de LOD y la banda de histéresis se configuran en el bloque `scene3d` de `config\settings.json`.

**Ver un solo modelo, sin réplicas.** Con `--instancias 1` la escena tiene una única instancia en el centro (escala 1, donde mira la cámara), en lugar de las miles de copias de `settings.json`. Sirve para inspeccionar un modelo cargado; el LOD se ve al alejar la cámara (K y RePág) y A/D siguen cambiando de modelo:

```powershell
.venv\Scripts\python.exe main.py --scene3d assets\models\SP2_Pocketwatch_20k.obj --instancias 1
```

`--instancias N` sustituye a `scene3d.instances` solo en esa ejecución; solo se admite con `--scene3d` (no con `--experiments`) y entre 1 y 1.000.000.

### Controles 3D

Las flechas y RePág/AvPág las comparten la etapa de imagen (Canny) y la cámara 3D. Una tecla de alternancia (**K**) decide a cuál van: así no hacen falta teclas nuevas que choquen con las existentes ni con el teclado español. Las teclas 3D solo tienen efecto con `--scene3d`.

| Tecla | Acción |
|---|---|
| K | Conmuta flechas y RePág/AvPág entre Canny (etapa de imagen) y cámara (etapa 3D) |
| Flechas (modo cámara) | Orbitar la cámara (yaw/pitch) alrededor del centro de la escena |
| RePág / AvPág (modo cámara) | Alejar / acercar la cámara (dolly) |
| J | LOD on/off |
| U | Vista de niveles coloreada (verde = más detalle, rojo = menos) |
| Y | Selección de nivel por tamaño proyectado / por distancia |
| T | Volumen envolvente para el tamaño proyectado: esfera → AABB → OBB (muestra su alambre al cambiar) |
| F | Histéresis on/off (reduce el popping al cambiar de nivel) |
| Z | Volúmenes envolventes en alambre on/off (toggle manual, independiente de T) |
| I | Modo de LOD: por instancia → BVH exacto → BVH grupos (ver "Jerarquía de volúmenes envolventes") |
| W | Alambre de la BVH on/off |
| Q / E | Bajar / subir la profundidad de la BVH mostrada en el alambre |
| F2 | Occlusion queries: apagada → medir → culling (ver "Occlusion queries") |
| A | Modelo anterior del catálogo (ver "Catálogo de modelos e importación") |
| D | Modelo siguiente del catálogo |

Las teclas de la etapa de imagen (1–8, 0, B, N, V, M, X, S, C, L, G, P, R, H) siguen funcionando sobre el render 3D. El panel añade una sección "Escena 3D" con el estado del LOD y las estadísticas (triángulos enviados, llamadas de dibujo, instancias por nivel); el título las resume. El LOD se selecciona por instancia en la CPU con numpy, según el tamaño proyectado del volumen envolvente en píxeles (px ≈ H·r / (d·tan(fov/2))), y las instancias se agrupan por nivel con una llamada de dibujo instanciada por nivel.

**Visibilidad del cambio de volumen.** El radio efectivo de cada volumen se calcula de los vértices reales de la malla cargada (no se asume una icosfera, pensando en la carga futura de mallas OBJ), así que esfera, AABB y OBB dan tamaños proyectados distintos y algunas instancias saltan de nivel de LOD al pulsar **T**. Para notar el cambio sin tener que recordar **Z**, al pulsar **T** se muestra automáticamente el alambre del volumen activo durante la vista actual y se oculta en la siguiente tecla; **Z** lo deja fijo como toggle manual independiente. Cada volumen tiene su color de alambre: **esfera = cian, AABB = verde, OBB = magenta**. El alambre se dibuja como superposición de depuración (sin test de profundidad y con línea más gruesa) para que sea legible sobre la geometría. La escena por defecto usa el nudo toroidal, una forma alargada donde los tres volúmenes difieren con claridad.

### Convolución sobre la escena

- **Contornos estilo cómic:** Sobel sobre el buffer de profundidad y/o de normales del G-buffer (texturas de punto flotante del render 3D).
- **Bloom:** umbral, desenfoque gaussiano separable (el mismo `blur_1d.frag` de la etapa de imagen) y suma.
- **Canny** completo sobre el render 3D, igual que sobre una imagen.
- **Error visual del LOD:** se compara el render con LOD contra el render de máxima calidad con PSNR, SSIM y diferencia de bordes (en numpy, sobre las capturas).

### Mallas externas y OpenMesh (opcional)

La escena procedural funciona sin dependencias extra. Para cargar una **malla externa** (`.ply` u `.obj` de `assets\models\`) y generar sus niveles de LOD por **decimación** hace falta una dependencia opcional, fijada en `requirements-3d.txt`:

```powershell
# Solo para decimar mallas externas:
.venv\Scripts\python.exe -m pip install -r requirements-3d.txt
```

`requirements-3d.txt` instala **fast-simplification** (decimación por métrica cuádrica, con ruedas para Python 3.11+), que es el backend por defecto. **OpenMesh** se intenta solo en Python ≤ 3.10 (marcador `python_version < "3.11"`): sus ruedas de pip no cubren Python 3.11+ y pip intentaría compilar desde el código fuente (requiere CMake y un compilador C++), así que en 3.11+ se omite automáticamente y `pip install -r requirements-3d.txt` no falla por eso. Si necesitas OpenMesh en 3.11+, instálalo con conda-forge (`openmesh-python`) o con CMake disponible. El código elige automáticamente el backend disponible (OpenMesh si está, si no fast-simplification). Evaluación de OpenMesh: aporta estructura de half-edges, lectura de PLY/OBJ, normales y un framework de decimación. Si no hay **ningún** backend instalado y se pide decimar una malla externa, la app termina con **código 5** y un mensaje claro, sin traza:

```text
Falta una dependencia opcional 3D: la decimación de mallas externas necesita OpenMesh o fast-simplification; instala con: .venv\Scripts\python.exe -m pip install -r requirements-3d.txt
```

El modo 3D procedural (sin `--scene3d ruta`) no necesita nada de esto.

**Cargar tu propio OBJ.** Pasa la ruta a `--scene3d`: `.venv\Scripts\python.exe main.py --scene3d ruta\a\tu_malla.obj`. Se admiten `.obj` y `.ply` ASCII (solo posiciones y caras; se triangulan quads y n-gonos). La malla se valida y se normaliza (ver "Normalización") y la app calcula los volúmenes envolventes (esfera / AABB / OBB) a partir de sus vértices reales y genera hasta 5 niveles de LOD por **decimación** (se descarta un nivel que no reduce triángulos), para lo que necesitas instalar `requirements-3d.txt` (OpenMesh o, como respaldo, fast-simplification); sin ningún backend, la app termina con **código 5**. Si la ruta no existe, no es un archivo, la extensión no se admite, el archivo está corrupto o no supera el validador, termina con **código 2** y un mensaje en español que lista por separado los modelos incluidos de `assets\models\` y los importados de `assets\models\importados\`.

**OBJ de ejemplo incluidos (CC0).** `assets\models\` trae varias mallas propias de dominio público, generadas de forma determinista con `tools\make_model.py` (no usan datos de terceros ni del proyecto Digital Michelangelo). Están pensadas para que al pulsar **T** se note la diferencia entre los volúmenes envolventes:

| Archivo | Forma | Para qué sirve |
|---|---|---|
| `icosfera_cc0.obj` | icosfera (subdiv 2) | casi esférica: esfera, AABB y OBB casi coinciden (referencia) |
| `prisma_alargado_cc0.obj` | caja alargada 3:1:1 alineada a ejes | la esfera envolvente es mucho mayor que la AABB/OBB; AABB y OBB coinciden |
| `prisma_oblicuo_cc0.obj` | la misma caja rotada 45° (rotación horneada en los vértices) | los **tres** volúmenes difieren: la OBB (por PCA) ajusta mucho mejor que la AABB |
| `cruz_cc0.obj` | cruz 3D de tres cajas ortogonales (no convexa) | forma hueca donde los volúmenes desperdician espacio de forma distinta |
| `toro_cc0.obj` | toro con agujero central (R = 1, r = 0.35) | aplanado: la esfera sobra en un eje; AABB y OBB ajustan mejor |
| `capsula_oblicua_cc0.obj` | cápsula alargada rotada en X, Y y Z (rotación horneada) | caso más claro de volumen OBB < AABB < esfera |
| `helice_cc0.obj` | tubo helicoidal de 3 vueltas con tapas (no convexo) | mucho espacio vacío dentro de cualquier volumen; LOD de una forma fina |
| `terreno_cc0.obj` | campo de alturas 40×40 con ruido de semilla fija | casi plano: la esfera desperdicia mucho; prueba de decimación de una superficie abierta |
| `cubo_formatos_cc0.obj` | cubo escrito a mano (8 vértices, 12 triángulos) | prueba del lector OBJ: quads, `v/vt/vn`, `v//vn`, `v/vt`, índices negativos, `o`, `g`, `s`, `usemtl` y comentarios |

Para regenerarlas (son reproducibles bit a bit): `.venv\Scripts\python.exe tools\make_model.py`. El generador escribe con el mismo escritor OBJ de la app (`src\scene3d\meshio.py`: 9 cifras significativas por coordenada `float32`, saltos `\n`); los 4 OBJ originales se regeneraron una vez con él, así que sus bytes cambiaron pero su geometría no. `.gitattributes` marca `*.obj` como `-text` para que git no convierta los saltos de línea y los tests byte a byte sigan pasando con `core.autocrlf`. Las rotaciones de `prisma_oblicuo_cc0` y `capsula_oblicua_cc0` van horneadas en las posiciones de los vértices, no son rotaciones por instancia, así que el alambre de volúmenes (que asume que no hay rotación por instancia) sigue alineado.

### Catálogo de modelos e importación

**Catálogo.** La escena 3D recorre una lista de modelos en este orden: la forma procedural primero, después los modelos incluidos de `assets\models\` y luego los importados de `assets\models\importados\`, cada grupo en orden alfabético (solo `.obj`/`.ply`, sin distinguir mayúsculas). `--list-models` lo imprime sin abrir ventana, con origen, licencia y número de vértices y triángulos de cada entrada, o el motivo si un archivo no supera el validador. Si abres un archivo de fuera de esas carpetas con `--scene3d RUTA`, se añade al catálogo justo después de la procedural, con origen "(línea de comandos)".

**Cambiar de modelo (A / D).** Con `--scene3d`, **A** carga el modelo anterior y **D** el siguiente, de forma circular. Cada pulsación vuelve a leer las carpetas, así que un archivo copiado a mano aparece sin reiniciar. Se conserva el estado 3D (cámara, LOD, volumen, histéresis, modo BVH; la profundidad mostrada de la BVH se acota a la del modelo nuevo) y se mantiene el número de instancias. El panel y el título muestran el nombre del modelo, su posición `k/n` y los triángulos del nivel 0. Si un modelo no es válido, se mantiene el anterior, el índice avanza a la entrada rechazada (la siguiente pulsación sigue desde ahí) y el motivo aparece en consola y panel.

**Importar (`--import-model RUTA`).** Valida el `.obj` o `.ply` y copia sus bytes originales a `assets\models\importados\` (la carpeta se crea si falta), sin abrir ventana. El nombre se sanea: minúsculas, sin tildes, caracteres fuera de `a-z 0-9 _ -` cambiados por `_`, como mucho 64 caracteres, y sufijo `_obj` para nombres reservados de Windows (`CON`, `NUL`, `COM1`…). Si ya existe un archivo con el mismo nombre y el mismo contenido, no se copia nada y se informa de que "ya estaba importado"; si el contenido es distinto, se usa el primer sufijo libre (`_2`, `_3`, …). Termina con código 0 si se importa o ya existía y con código 2 si se rechaza; un rechazo no deja cambios en `importados\`. Avisa si el OBJ usa `mtllib`/`usemtl` (los `.mtl` y texturas no se copian) y si falta el backend de decimación.

**Arrastrar a la ventana.** Con `--scene3d`, suelta un archivo desde el explorador sobre la ventana: se importa igual que con `--import-model` y se carga al momento. Si sueltas varios, solo se procesa el **primer** `.obj`/`.ply` y la consola dice cuántos se ignoran; si ninguno es admitido, se muestran las extensiones admitidas y se mantiene el modelo actual. Con `--image` o `--video` el arrastre no hace nada (la consola indica que solo funciona con `--scene3d`).

**Sin backend de decimación.** Al arrancar, `--scene3d RUTA` con una malla externa y sin OpenMesh ni fast-simplification termina con **código 5**, como antes. En ejecución (A/D o arrastre) la app no se cierra: mantiene el modelo actual y muestra en consola y panel qué falta y la orden `pip install -r requirements-3d.txt`. La forma procedural sigue disponible sin backend. `--import-model` sí copia el archivo sin backend, con un aviso.

**Límites (bloque `scene3d` de `config\settings.json`).** El validador rechaza, con un mensaje en español, los modelos que superan estos límites; los tres son enteros positivos y opcionales:

| Clave | Por defecto | Qué limita |
|---|---|---|
| `model_max_bytes` | 52428800 (50 MiB) | tamaño del archivo; se comprueba antes de leerlo |
| `model_max_vertices` | 500000 | vértices tras la limpieza |
| `model_max_triangles` | 500000 | triángulos tras la limpieza |

Además rechaza coordenadas NaN o infinitas (indicando el vértice) y mallas degeneradas (sin triángulos o de radio 0). Antes de comprobar los límites limpia la malla: quita triángulos con índices repetidos o de área cero y vértices sin usar, conservando el orden.

**Normalización.** Todo modelo cargado de archivo (incluidos, importados o de línea de comandos) se centra (centro del AABB en el origen) y se escala de forma uniforme a radio 1 de su esfera envolvente antes de generar el LOD, así que todos se ven a un tamaño parecido con la misma cámara. Por eso los modelos incluidos se ven algo distintos que antes de esta ampliación. El archivo en disco no se modifica. La escena procedural no se normaliza, para que los experimentos E6–E11 den los mismos resultados.

**Formato OBJ admitido.**

- `v x y z` (se usan los tres primeros valores; se ignoran `w` y colores extra) y `f` con las formas `v`, `v/vt`, `v/vt/vn` y `v//vn`; solo se usa el índice de vértice.
- Índices negativos (relativos al último vértice leído); quads y n-gonos se triangulan en abanico (correcto en polígonos convexos).
- Comentarios `#` en línea propia o al final de línea; continuación de línea con `\` final.
- Texto UTF-8 (con o sin BOM) o, si no lo es, Latin-1.
- Se ignoran `vt`, `vn`, `vp`, `o`, `g`, `s`, `l`, `p`, `usemtl`, `mtllib` y sentencias desconocidas: no hay materiales, texturas, UV ni normales del archivo (las normales se recalculan). El `.mtl` no se lee.
- Un índice 0 o fuera de rango, o una línea `v` con menos de tres números, se rechaza indicando el número de línea.

**Licencias.** `assets\models\importados\` está en `.gitignore`: los modelos importados se quedan en tu equipo y no se suben al repositorio. Su licencia es responsabilidad de quien los aporta; `--list-models` los marca como "aportado por el usuario". Los modelos incluidos son CC0.

### Experimentos 3D (E6–E12)

`main.py --experiments --scene3d` recorre una trayectoria de cámara determinista (mismos fotogramas en cada ejecución) y genera `results\experimentos3d_<fecha>\manifest_3d.csv` con columnas nuevas (instancias, lod_on, volumen, umbral_px, histeresis_on, triángulos, draw_calls, gpu_ms_media, fps, psnr, ssim, dif_bordes, cambios_nivel). Cada experimento mide con calentamiento y repeticiones, como el benchmark 2D.

| Exp. | Qué compara |
|---|---|
| E6 | LOD desactivado frente a activado con 1k, 10k y 50k instancias (triángulos, draw calls, tiempo de GPU, FPS) |
| E7 | Barrido del umbral de tamaño en píxeles frente a error visual (PSNR, SSIM, diferencia de bordes) y rendimiento |
| E8 | Esfera, AABB y OBB: ajuste y diferencias en la elección de nivel |
| E9 | Histéresis desactivada frente a activada: número de cambios de nivel (popping) |
| E10 | Sobel sobre color frente a Sobel sobre profundidad/normales |
| E11 | BVH: modos de LOD por instancia, BVH exacto y BVH grupos (CPU, nodos visitados, error, popping) y construcción por volumen (tiempo, profundidad, solapamiento) |
| E12 | Occlusion culling apagado frente a activo, en la escena normal y en una densa (instancias dibujadas, nodos ocultos, GPU/CPU ms, PSNR/SSIM) |

### Jerarquía de volúmenes envolventes (BVH) sobre las instancias (Fase 10)

`src\scene3d\bvh.py` construye, al abrir la escena, una **BVH** (árbol binario) sobre las N instancias. Cada nodo cubre un grupo de instancias y guarda tres volúmenes que las contienen: **esfera, AABB y OBB**. **T** elige cuál se usa, igual que para el LOD por instancia. La BVH **solo decide el nivel de detalle y se visualiza; nunca descarta objetos** (no hay frustum ni occlusion culling): todas las N instancias se dibujan siempre.

**Construcción (SAH).** Partición recursiva con la *heurística de área de superficie* por bins: en cada nodo se prueban `bvh_sah_bins` cortes por eje sobre los centros de las instancias y se elige el que minimiza `A(izq)·n_izq + A(der)·n_der`, con A el área de la AABB de cada lado. Un nodo es hoja con `bvh_leaf_size` instancias o menos, o cuando partir no mejora el coste (hasta 4·`bvh_leaf_size`). La construcción es determinista. Los volúmenes de los nodos se calculan de abajo arriba: unión de AABB, esfera mínima que contiene las dos esferas hijas, y OBB por PCA sobre las esquinas de las OBB hijas. Como las instancias no rotan, el volumen de cada instancia es exacto (escala uniforme + traslación de la malla base).

**Modos de LOD (tecla I).**

| Modo | Cómo elige el nivel |
|---|---|
| por instancia | Fuerza bruta (lo de siempre): px de cada instancia con numpy |
| BVH exacto | Recorre el árbol. Si las cotas del tamaño proyectado de un nodo (distancia mínima/máxima a la caja de centros y radio mínimo/máximo) caen en un solo nivel, asigna ese nivel a todo el nodo sin calcular sus instancias. Da **exactamente** el mismo resultado que por instancia. Con histéresis baja siempre hasta las hojas |
| BVH grupos | HLOD sencillo: baja mientras el volumen activo del nodo se vea mayor que `bvh_group_px` píxeles; todas las instancias del nodo de corte reciben el nivel del grupo (radio medio del grupo a la distancia de su centro). Más grueso, por grupos |

**Teclas.**

| Tecla | Acción |
|---|---|
| I | Modo de LOD: por instancia → BVH exacto → BVH grupos |
| W | Alambre de la BVH on/off (nodos de la profundidad elegida, con el volumen activo y su color, atenuado con la profundidad) |
| Q / E | Bajar / subir la profundidad del árbol mostrada (0 = raíz; acotada a la profundidad máxima) |

**Z** sigue siendo el alambre por instancia. El alambre de la BVH dibuja el corte del árbol a esa profundidad (los nodos de esa profundidad y las hojas menos profundas, como mucho 2048). El panel muestra una fila `BVH: modo | prof d/max | alambre | visitados: n` y el título añade los nodos visitados por la selección. Parámetros en `config\settings.json` (bloque `scene3d`): `bvh_leaf_size` (8), `bvh_sah_bins` (12) y `bvh_group_px` (64).

**Limitaciones.** Sin rotación por instancia: si se añadiera, los volúmenes de instancia (y el alambre) tendrían que usar la matriz modelo completa. La escena es estática, así que la BVH se construye una sola vez (≈1 s con 10k instancias). Sin culling: la BVH no reduce las instancias dibujadas, solo cómo se decide su nivel.

**E11.** `--experiments --scene3d` añade las filas `E11` a `manifest_3d.csv`, con las columnas nuevas `lod_modo`, `cpu_ms_seleccion`, `nodos_visitados`, `bvh_build_ms`, `bvh_profundidad`, `bvh_nodos` y `bvh_solapamiento`:

- Filas `lod_modo = construccion` (una por volumen): tiempo de construcción (SAH + volúmenes de ese tipo), profundidad, nodos y **solapamiento** = media de (volumen hijo izq. + volumen hijo der.) / volumen del padre. Cuanto menor, más ajustada la jerarquía; las OBB suelen dar el menor.
- Filas `instancia`, `bvh_exacto` y `bvh_grupos` (este último con esfera, AABB y OBB): tiempo medio de CPU de la selección y nodos visitados en la trayectoria, triángulos, PSNR/SSIM frente al máximo detalle y cambios de nivel. En `bvh_exacto`, triángulos, PSNR, SSIM y cambios de nivel coinciden con `instancia` (comprobación de exactitud); lo que cambia es el coste. `bvh_grupos` muestra cuánto error y popping introduce agrupar.

Con numpy, la fuerza bruta ya es muy rápida (una sola operación vectorizada sobre N), así que el modo exacto no siempre gana en tiempo de CPU; su ventaja se ve en los **nodos visitados** frente a N cuando la cámara está lejos. Esa comparación es uno de los resultados de E11.

### Occlusion queries y occlusion culling activable (Fase 11)

La escena puede descartar grupos de objetos tapados por otros usando **occlusion queries** de OpenGL 3.3 (`GL_SAMPLES_PASSED`, `ctx.query(samples=True)` en moderngl). Es la única excepción a la regla "sin culling" del proyecto: una **relajación acotada** (G19/R37 en el spec), activable con **F2** y **apagada por defecto**. Con la oclusión apagada, la app, los tests y los experimentos E6–E11 se comportan exactamente como antes y dibujan las N instancias. `GL_CULL_FACE` sigue fijo y desactivado.

**Algoritmo de dos fases**, sobre los nodos de la BVH de la Fase 10:

1. Se toma el corte de la BVH a la profundidad `occlusion_bvh_depth` y se ordenan sus nodos por distancia del ojo a su caja. La fracción `occlusion_occluder_frac` más cercana son los **ocluidores**: sus instancias se dibujan primero, normalmente.
2. Para cada uno de los demás nodos (**candidatos**) se dibuja su AABB contra ese z-buffer, sin escribir color ni profundidad, dentro de una occlusion query. Todas las queries se lanzan en un lote y se leen en el mismo fotograma (una sola espera a la GPU).
3. Se dibujan los candidatos con más de `occlusion_min_samples` muestras visibles. Un candidato con el ojo dentro de su caja (o casi) se da por visible sin query, para evitar el falso "oculto" que produce el recorte del plano cercano.

Es **conservador**: como las instancias no rotan, la caja de un nodo contiene las de todas sus instancias, así que si ninguna muestra de la caja pasa el test de profundidad, ninguna instancia del nodo se vería. La imagen con culling es la misma que sin él salvo, como mucho, algún píxel de borde.

| F2 | Qué hace |
|---|---|
| apagada | Camino de siempre: sin queries, se dibujan las N instancias |
| medir | Lanza las queries y cuenta lo que se descartaría, pero dibuja todo (para comparar) |
| culling | No dibuja los nodos ocultos |

El panel muestra `Oclusión: modo | consultados n | ocultos m | descartadas k` y el título añade las instancias ocultas. Con **W** activo y la oclusión en medir o culling, las cajas de los nodos ocultos se dibujan en rojo sobre el alambre de la BVH. Los niveles de LOD (y la histéresis) se siguen calculando para las N instancias; el culling solo decide cuáles se dibujan.

Parámetros en `config\settings.json` (bloque `scene3d`): `occlusion_bvh_depth` (6), `occlusion_occluder_frac` (0,25) y `occlusion_min_samples` (0). `extent` (20) es el semilado del cubo donde se reparten las instancias.

**E12.** `--experiments --scene3d` añade filas `E12` a `manifest_3d.csv`, con las columnas `oclusion_modo`, `escena`, `instancias_dibujadas`, `nodos_consultados`, `nodos_ocultos`, `ocluidores_frac` y `cpu_ms_oclusion`. Para cada cantidad de instancias hay una fila `apagado` (referencia) y otra `culling`; con 10.000 instancias se repite con una **escena densa** (`escena = densa`, mismos objetos en un cubo de semilado 8 en lugar de 20, solo en el experimento) y se barre `ocluidores_frac` (0,1 / 0,25 / 0,5). La PSNR/SSIM de `culling` se mide frente a `apagado`; `inf` significa imagen idéntica.

**Limitaciones.** La lectura en el mismo fotograma espera a la GPU una vez por fotograma. En la escena por defecto (objetos pequeños dispersos) se tapan pocas cosas, así que el culling ahorra poco o incluso cuesta más de lo que ahorra; la escena densa de E12 muestra el caso favorable.

### Extensión opcional: jerarquía de esferas al estilo QSplat

`src\scene3d\qsplat.py` construye una jerarquía de esferas envolventes sobre una malla procedural grande y la recorre dependiente de la vista: baja por el árbol hasta que el tamaño proyectado de una esfera es suficientemente pequeño. El árbol solo decide el nivel de detalle; nunca descarta objetos (sin culling). QSplat no implementó transiciones suaves entre niveles; el fundido/geomorphing queda como mejora posible.

### Supuestos (escena 3D)

- El renderer 3D posee su framebuffer W×H de tamaño fijo (de `settings.json`); su textura de color es la entrada de la etapa de imagen. Es un componente con recursos GL, no un lector pasivo de píxeles como el vídeo.
- La relajación de R2 se aplica solo a `src\scene3d\` y `shaders\scene3d\`, de forma acotada y verificable, igual que R1.4 se relajó solo para el vídeo.
- Sin culling de ningún tipo, salvo el occlusion culling de la Fase 11 (F2, apagado por defecto); el estado de caras traseras queda fijo (desactivado) y documentado, no es una variable de experimento.
- OpenMesh y fast-simplification son opcionales (`requirements-3d.txt`); sin ellas el modo 3D procedural funciona íntegro y pedir decimación externa termina con código 5.
- Las métricas PSNR/SSIM se implementan en numpy (sin scipy ni skimage), para no añadir dependencias.

## Reproducción de los experimentos

`main.py --experiments` genera todo en una carpeta nueva `results\experimentos_<fecha>\`. `manifest.csv` recoge los parámetros de cada archivo: experimento, modo, kernel o etapa, borde, σ, perfil, α, umbrales y método. E2, E3 y E5 usan el borde replicate, que no oscurece el marco; E1 recorre los 4. El resto de parámetros son los valores por defecto (normalización activa, σ de Canny 1.4, umbral alto 0.3 y bajo 0.12, separable).

| Exp. | Archivos | A mano en la app |
|---|---|---|
| E1. 4 modos de borde con el mismo filtro | `E1_*`: gaussiano σ = 8, Laplaciano y Sobel Gx × 4 bordes (12 PNG) | M (Desenfoque) con σ = 8 o tecla 7/5, y B para recorrer los bordes. Fíjate en el marco de la imagen. |
| E2. Box frente a gaussiano | `E2_*`: gaussiano y box de varianza equivalente con σ = 1, 2, 4, 8 (8 PNG) | M (Desenfoque), Arriba/Abajo para σ y X para el perfil. |
| E3. Sharpen frente a unsharp masking | `E3_*`: preset sharpen y unsharp con α = 0.5, 1, 2 y σ = 1, 2 (7 PNG) | Tecla 4; después M dos veces (Unsharp), RePág/AvPág para α y Arriba/Abajo para σ. |
| E4. Gaussiano 2D directo frente a separable | `E4_benchmark.csv` | Tecla P, o `main.py --benchmark`. S cambia el método en vivo y el título muestra el tiempo de GPU. |
| E5. Sobel solo frente a Canny completo | `E5_*`: Sobel Gx y Gy sin suavizado y las 11 etapas de Canny (13 PNG) | Teclas 5 y 6; después C y Izquierda/Derecha. |

### Notas del benchmark

- Se miden en la GPU, con `ctx.query(time=True)`, solo las pasadas de desenfoque: 1 de `blur_2d.frag` con (2r+1)² lecturas por píxel, o 2 de `blur_1d.frag` con 2·(2r+1).
- Para cada σ ∈ {1, 2, 3, 5, 8, 10} y cada método: 5 ejecuciones de calentamiento y 50 medidas. El CSV tiene las columnas fecha, gpu, W, H, borde, sigma, r, metodo, lecturas_px, media_ms, mediana_ms, desv_ms, min_ms y aceleracion (media 2D / media separable).
- La aceleración medida suele ser menor que la teórica, (2r+1)/2, porque la caché de texturas favorece al 2D. En una AMD Radeon 680M a 640x480, con σ = 10 (r = 30), se midió unas 28 veces, frente a 30.5 teóricas.
- Para resultados estables, mide con el portátil enchufado, el perfil de energía de alto rendimiento y sin otras aplicaciones usando la GPU. Mide siempre la misma imagen.
- Si el driver no admite consultas de tiempo, se avisa y se continúa sin tiempos; en ese caso no se guarda CSV.

## Tests

```powershell
# Windows
.venv\Scripts\python.exe -m pytest
```

```bash
# Linux
.venv/bin/python -m pytest
```

Los tests comparan cada shader con una referencia en numpy (error ≤ 1e-4) y comprueban las restricciones del curso sobre el código: sin `mat2/3/4`, sin `texture(`, un único vertex shader sin uniforms y un quad de 4 vértices en ±1. Esas comprobaciones de restricciones se aplican a los shaders 2D de `shaders\`; los shaders 3D de `shaders\scene3d\` tienen sus propias reglas (OpenGL 3.3 core, sin funciones posteriores), ya que usan matrices legítimamente. Los tests de GPU usan un contexto OpenGL 3.3 sin ventana; si no hay ninguno disponible, se saltan e indican el motivo. Los tests que dependen de OpenMesh o fast-simplification se saltan si esas librerías no están instaladas. La relación entre requisitos y tests está en `.kiro\specs\laboratorio-convolucion\tasks.md` y, para la etapa 3D, en `.kiro\specs\escena-3d-lod\tasks.md` (matrices de trazabilidad).

## Limitaciones conocidas

- **Umbral de Canny dependiente de σ.** Los umbrales son absolutos sobre |G|/4, la fracción de un escalón negro→blanco ideal sin suavizar. El gaussiano previo atenúa el pico de |G|: un escalón ideal da |G|/4 máx. ≈ 0.89 con σ = 0.5, 0.64 con σ = 1, 0.51 con σ = 1.4 y 0.38 con σ = 2. En `orientacion.png` (contraste 0.81), el máximo con σ = 1.4 es 0.41. Por eso el umbral alto por defecto es 0.3 (bajo 0.12). Al subir σ conviene bajar el umbral con AvPág, o la etapa Bordes se queda negra.
- **Canny sin histéresis iterativa.** Un píxel débil solo se acepta si alguno de sus 8 vecinos es fuerte; no se propagan cadenas largas de débiles (fuera de alcance).
- **Sin orientación EXIF.** Las fotos de móvil pueden verse giradas, porque rotar sería una transformación geométrica. Prepara la imagen girada de antemano.
- **Escalado de DPI de Windows.** La ventana se crea con el tamaño solicitado en píxeles físicos. Con escalado del 125 % o más, el framebuffer puede no coincidir; la consola avisa y la imagen se sigue dibujando a su resolución original.
- **Imágenes mayores que el monitor.** Se avisa y se continúa; parte de la ventana puede quedar fuera de la pantalla. Las capturas y los experimentos salen siempre a resolución completa. Si la imagen supera GL_MAX_TEXTURE_SIZE, termina con código 2.
- **Valores sRGB sin linealizar** y gris Rec.601 (como OpenCV). El alfa de entrada se ignora y la salida siempre es opaca.
- **Consola.** Con la salida redirigida a un archivo, Windows usa la codificación cp1252. Por eso la consola escribe "sigma" en lugar de σ; el título de la ventana sí usa σ y α. En Linux la consola suele ser UTF-8 y no tiene esta limitación.
- **Escena 3D sin culling.** La etapa 3D solo implementa LOD, nunca culling (ni frustum, ni occlusion, ni descarte por volúmenes). Se dibujan todas las instancias en cada fotograma; lo único que varía los triángulos enviados es el nivel de LOD. El estado de caras traseras queda fijo (desactivado) y documentado, no es una variable de experimento. El tiempo real por encima de decenas de miles de instancias depende de la GPU; el FPS del panel deja ver el coste.
- **Decimación de mallas externas opcional.** Cargar una malla externa con LOD por decimación necesita un backend de `requirements-3d.txt`; sin ninguno, la app termina con código 5 y el modo 3D procedural sigue funcionando. fast-simplification se instala en Python 3.11+ y es el backend por defecto; OpenMesh solo se intenta en Python ≤ 3.10 (sus ruedas no cubren 3.11+ y requerirían compilar con CMake). Por eso `pip install -r requirements-3d.txt` no falla en Python 3.11+: simplemente omite OpenMesh.
