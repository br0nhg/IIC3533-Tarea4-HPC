# CLAUDE.md

Tarea 4 de IIC3533 (Computación de Alto Rendimiento, 2026-2): fractal de Newton de f(z) = z³ − 1 en GPU,
con tres versiones (CuPy vectorizado, CuPy RawKernel, JAX `while_loop` + `vmap` + `jit`), medidas en una
Tesla T4 de Colab y comparadas con NumPy y JAX en CPU (Apple M5). Plazo: jueves 3 de diciembre de 2026, 23:59.
Se entrega en Canvas el PDF del informe y `entrega/tarea04_completo.ipynb` ejecutado completo.

Todo el proyecto (código, comentarios, informe y commits) está en español.

## Estructura

- `enunciado/`: enunciado (`tarea04.pdf`) y template original del curso. No modificar.
- `entrega/tarea04_completo.ipynb`: notebook completo, **ya ejecutado en Colab (GPU T4)**. Sus salidas son la
  fuente de todos los datos GPU. No editar sus celdas ni salidas: cualquier cambio exige reejecutarlo
  entero en Colab y volver a bajar `resultados_tarea04.zip`.
- `scripts/`:
  - `benchmark_cpu.py`: tiempos de NumPy y JAX en CPU (pregunta d). Define `grid`, `newton_numpy`, `pixel` y
    `newton_jax`, idénticos a los del notebook; los otros scripts los importan desde aquí.
  - `analisis.py`: tablas y figuras CPU vs GPU, y `iteraciones_jax.csv` (máximo global de iteraciones de JAX).
  - `figuras_informe.py`: figuras del informe en `informe/figuras/`, a 6,4 in de ancho y con fuente de 8–9 pt.
    Las de W = 1024 se recalculan con NumPy.
  - `experimento_vmap.py`: StableHLO de `jit(vmap(vmap(pixel)))` y experimento de "un pixel lento" (pregunta e).
- `resultados/datos/`: CSV y `.json` de hardware. `tiempos_gpu.csv`, `estadisticas_iteraciones.csv` e
  `info_colab.json` vienen de Colab; `tiempos_cpu.csv` e `info_cpu.json` vienen del Apple M5.
- `resultados/figuras/`, `resultados/tablas/`: salidas originales de Colab y de `analisis.py`. Las figuras miden
  15–17 in de ancho, así que su fuente queda ilegible en el PDF; el informe usa `informe/figuras/`.
- `informe/informe.tex`: informe en LaTeX (preguntas a–e). `informe/NOTAS_INFORME.md`: notas de análisis previas.

## Datos que no se pueden regenerar aquí

- Este computador (WSL2, Intel i7-14650HX) **no tiene GPU CUDA para JAX/CuPy**. Los datos GPU solo se obtienen en
  Colab.
- **No ejecutar `scripts/benchmark_cpu.py` aquí**: sobrescribe `tiempos_cpu.csv` e `info_cpu.json`, que son
  las mediciones del Apple M5 que cita el informe.
- **No ejecutar `scripts/analisis.py` sin `--sin-recalcular`**: recalcula `iteraciones_jax.csv` en esta CPU.
  El máximo global de iteraciones depende de la plataforma (clásica, W = 1024: 54 en el M5, 51 aquí), y cambiaría
  los números del informe.
- `figuras_informe.py` y `experimento_vmap.py` sí se pueden ejecutar aquí; el informe ya declara que se
  ejecutaron en este tercer computador.

## Entorno local

```bash
python3 -m venv .venv
.venv/bin/pip install numpy pandas matplotlib "jax==0.11.1"   # 0.11.1 = versión de Colab
.venv/bin/python scripts/figuras_informe.py
.venv/bin/python scripts/experimento_vmap.py
cd informe && latexmk -pdf informe.tex
```

`.venv/` está en `.gitignore`. Sin GPU, JAX avisa "CUDA-enabled jaxlib is not installed": es esperable.
LaTeX usa los paquetes de TeX Live del sistema más `~/texmf`; **no hay `siunitx`**.

## Convenciones del informe

- Español de Chile, con coma decimal en el texto, las tablas y los ejes de las figuras (`icomma` en modo
  matemático). Se escribe "pixel/pixeles", como en el enunciado.
- Términos en inglés en cursiva con `\en{...}` (warp, thread, kernel, loop, grid, notebook, speedup). Código con
  `\code{...}`, escapando `_` como `\_`.
- Las tablas del `.tex` están escritas a mano a partir de los CSV de `resultados/datos/`. Si cambian los datos,
  hay que actualizarlas. Para no transcribir a mano, conviene generar las filas con pandas.
- Figuras: paleta categórica validada (versiones en los slots 1–5: `#257de0 #f47230 #00b894 #f2a600 #ee7fac`;
  regiones en los slots 6–8: `#008a17 #6a4ce2 #ec4647`). Las versiones en CPU van con línea segmentada.
- Pendientes que debe completar el equipo (marcados con `% TODO` en `informe.tex`): los nombres de los tres
  integrantes y ajustar la declaración de uso de IA a cómo se usó realmente.
- El enunciado permite usar IA siempre que se declare en el informe; esa sección no se debe eliminar.

## Hechos técnicos que conviene recordar

- `MAX_ITER = 100`, `TOL = 1e-6`, precisión simple. En CuPy, RawKernel y JAX, z³ se calcula como z²·z: el `**`
  complejo de CuPy usa exp/log y se aleja de NumPy.
- La verificación es `mismatch_fraction(root_idx)`: es normal que dé entre 2·10⁻⁵ y 8·10⁻⁵ (redondeo float32 sobre la
  frontera). `count` difiere en ~10⁻³.
- Limitación conocida del RawKernel: su división compleja "ingenua" desborda float32 en pixeles cuya órbita pasa muy
  cerca de z = 0 (4 pixeles en la frontera central con W = 8192). Quedan con `root_idx = -1` y `count = 100`.
  No se corrigió para no invalidar las mediciones.
- Un warp del RawKernel son 32 pixeles consecutivos de una fila (bloques 1D de 256 threads sobre la grid aplanada).
- `vmap` de un `while_loop` produce un único `stablehlo.while` con la condición `reduce or` sobre toda la grid y
  `select` en el cuerpo. Por eso cada pixel ejecuta el máximo global de iteraciones.
