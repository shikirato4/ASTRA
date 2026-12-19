# Changelog

Todos los cambios notables en **ASTRA** se documentan en este archivo.

El formato está basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y este proyecto sigue [Versionado Semántico](https://semver.org/lang/es/).

## [0.2.1] - 2026-12-19 (Color Avanzado, Histograma RGB en vivo, Deshacer/Rehacer, Presets `.json` y CI/CD)

### Añadido
- **Controles deterministas de color estilo Lightroom (`astra_core/planetary/develop.py`):**
  - Añadidos a `DevelopParams` y `develop_planetary_image` (neutros en `0.0` por defecto, rango `[-100.0, +100.0]`, 100% vectorizados en `float32` sin dependencias nuevas):
    - **`temperature` y `tint`:** ajuste multiplicativo suave preservando luminancia Rec.709 y manteniendo el cielo negro en `0.0`.
    - **`vibrance`:** intensidad inteligente inversamente proporcional a la saturación existente en cada píxel, modulada por la máscara anti-cielo adaptativa.
    - **Saturación selectiva por banda (preservando matiz/hue):** `sat_red_ochre` (centro `15°`), `sat_yellow` (centro `55°`) y `sat_blue_cyan` (centro `210°`) mediante ventanas angulares suaves coseno² con protección de cielo negro.
  - Orden determinista de 8 etapas: RGB Align → Neutralización de color → Niveles (`black_point`/`white_point`) → Temperatura & Matiz → Wavelets → Gamma & Altas luces → Luna Mineral → Intensidad (*Vibrance*) y Saturación selectiva por banda.
  - Registro completo en `DevelopResult.parameters` y `.provenance.json`, incluyendo `selective_color_applied: bool`.
- **Histograma RGB y serialización de presets de usuario (`astra_core/planetary/develop.py`):**
  - `compute_rgb_histogram(image, bins=256)`: cálculo vectorizado con `np.bincount` devolviendo canales `r`, `g`, `b`, luminancia `l` y porcentajes de recorte `clipped_low_pct` / `clipped_high_pct` (`>= 0.995`).
  - `develop_params_to_preset_dict` y `develop_params_from_preset_dict` (`schema: "astra_develop_preset_v1"`): serialización/validación segura con defaults, ignorado de campos desconocidos, acotado con `clip` a rangos científicos y `ValueError` descriptivo ante JSON inválido.
- **Sección desplegable `Color avanzado`, Histograma RGB en vivo, Undo/Redo y Presets `.json` (`astra_ui/viewer.py`):**
  - Nuevo widget compacto `_RgbHistogramWidget` (`74 px`, `QPainter`, sin `matplotlib`) con compresión logarítmica `log1p`, curvas suaves semitransparentes R/G/B (o gris en monocromo), líneas verticales de `P. negro`/`P. blanco`, aviso `Clip X.X%` cuando `clipped_high_pct > 0.1%` y cálculo en hilo secundario sin bloquear la UI.
  - Historial determinista **Deshacer / Rehacer** (`undo_stack` / `redo_stack`, máx. 50 estados) con coalescencia en `sliderReleased`, botones compactos `↶` / `↷` y atajos `Ctrl+Z` / `Ctrl+Y`.
  - Botones **`Guardar preset...`** y **`Cargar preset...`** (`.json`) con validación segura y aviso `QMessageBox.warning` ante archivos inválidos.
  - Nueva sección colapsable **`▸ Color avanzado (Temp / Matiz / Intensidad / Selectivo)`** debajo de `Altas luces` (colapsada por defecto) con los 6 deslizadores (`-100` a `+100`) y botón **`Restablecer color`** (resetea solo los 6 controles sin tocar Wavelets ni Niveles).
  - Desmarcado automático del preset activo al mover cualquier deslizador, resumen compacto en la línea de estado (`Temp`, `Matiz`, `Vib`, `Rojo`, `Amar`, `Azul`) solo cuando algún control es distinto de `0`, y cero recortes en `960×640`, `1280×800` y `1920×1080`.
- **CI/CD automatizado en GitHub Actions (`.github/workflows/ci-release.yml`):**
  - Workflow en `windows-latest`: ejecuta `pytest -W error -v` (offscreen) en cada `push`/`pull_request` a `main`, y en tags `v*.*.*` compila `ASTRA-<version>-win64.exe` con PyInstaller, ejecuta `--self-check`, genera `SHA256SUMS.txt` y publica/actualiza automáticamente el Release en GitHub.
- **Pruebas unitarias y UI (`tests/test_develop.py`, `tests/test_ui_smoke.py`):**
  - Cobertura de neutralidad bit a bit en `0.0`, dirección y cielo negro en `temperature`/`tint`, comportamiento inverso de `vibrance`, aislamiento de banda `sat_blue_cyan` + `.provenance.json`, `compute_rgb_histogram`, round-trip/clamping/errores de presets `.json`, histograma en vivo, `Undo`/`Redo` con coalescencia y cero recortes UI en `960×640`, `1280×800` y `1920×1080`.

### Cambiado
- Versión promovida oficialmente a **`0.2.1`** en `pyproject.toml`, `astra_core/__init__.py`, `astra_ui/__init__.py` y empaquetado Windows (`packaging/astra.spec` → `ASTRA-0.2.1-win64.exe`).
- `README.md` actualizado con sección **`Instalación rápida (Windows)`** (descarga directa, guía de Windows SmartScreen, verificación `SHA256SUMS.txt`, primer uso en 3 pasos y reporte de incidencias con `.provenance.json`).

### Resultados medidos (`v0.2.1`)
- **Suite automatizada (`pytest -W error`, `QT_QPA_PLATFORM=offscreen`):** `69 passed`, cero advertencias.

## [0.2.0] - 2026-11-29 (Superresolución Drizzle, Mapas de Confianza y Revelado Científico Avanzado)

### Añadido
- **Motor Drizzle multiframe subpíxel (`astra_core/planetary/drizzle.py`):**
  - Implementación determinista y vectorizada en NumPy del algoritmo clásico de Fruchter & Hook (2002) (`DrizzleAccumulator` y `drizzle_accumulate`), con factores `scale` de `1.0×`, `1.5×` y `2.0×` y `pixfrac` configurable en `(0.0, 1.0]` (por defecto `0.75`).
  - Acumulación en streaming por franjas de filas de salida (`512` filas) en `float64` (`signal_sum`, `weight_map` y varianza temporal ponderada por algoritmo de Welford), compatible con parches locales/APs y estimador de memoria en vivo (`estimate_drizzle_memory_bytes`).
  - Protección estricta contra huecos (`weight == 0`): marca los huecos con `0.0` en `weight_map` y `confidence_map` sin inventar señal; relleno opcional de vecindad 3×3 únicamente con `fill_holes=True` y constancia explícita en `.provenance.json`.
- **Mapas de confianza y cobertura píxel a píxel (`compute_confidence_map`, `export_confidence_map`):**
  - Mapa normalizado `[0.0, 1.0]` en `float32` derivado de cobertura efectiva respecto a la mediana y consistencia temporal robusta (`mediana + 2·MAD`).
  - Exportación opcional a TIFF 16-bit escala de grises o PNG (16-bit escala de grises o mapa de calor científico 8-bit RGB en NumPy puro).
- **Estimador de desplazamiento subpíxel FFT (`astra_core/planetary/align.py`):**
  - Extensión compatible hacia atrás (`subpixel=False` por defecto) y `estimate_subpixel_phase_shift` con ventana Tukey + sustracción de mediana de bordes, correlación de fase y refinamiento DFT local (Guizar-Sicairos et al., 2008) (`< 0.02 px` de error en escenas con ruido).
- **Integración opcional en el pipeline planetario (`astra_core/planetary/stack.py` y `astra_core/planetary/pipeline.py`):**
  - Parámetros opcionales con valores seguros (`drizzle_scale=1.0`, `drizzle_pixfrac=0.75`, `drizzle_fill_holes=False`, `export_confidence_path=None`, `confidence_colormap="grayscale"`), preservando 100% la compatibilidad de `v0.1.0` y registrando métricas de Drizzle/confianza en `.provenance.json`.
- **Apertura directa de apilados existentes (`astra_core/io/load.py` y `astra_ui/main_window.py`):**
  - `load_stacked_image(path)` en modo estrictamente solo lectura para TIFF 8/16/32-bit y FITS 2D/3D preservando rango dinámico en `uint16`/`float32` con SHA-256 en streaming.
  - Botón **`Abrir apilado (TIFF/FITS)...`** en Guided y Laboratory (con redirección automática si el usuario elige un `.ser`) para revelar y exportar directamente con nuevo `.provenance.json` trazado al SHA-256 del archivo fuente.
- **Neutralización física de color por canal, Niveles completos y Auto-revelado determinista (`astra_core/planetary/develop.py`):**
  - **Neutralización de color (`auto_neutralize_color`, `estimate_color_neutralization`, `apply_neutralize_color_inplace`):** detecta tanto cielo oscuro clásico como cielos con pedestal alto y meseta plana (`dark_mad < 0.08 * (p99 - p15)`, típico de RAW/PIPP), excluye bordes en `0`, resta el pedestal por canal anclando el cielo a `0.0`, calcula ganancias neutras `[0.10, 10.0]` con máscara escalonada y escalado anti-recorte (`p99 <= 0.98`).
  - **Niveles científicos completos (`DevelopParams`):** añadidos `black_point` (`[0.0, 0.25]`), `white_point` (`[0.10, 1.00]`, valor neutro `1.00`, reescalado lineal `(img_norm - black_point) / max(white_point - black_point, 1e-4)` aplicado antes de Wavelets y `Luna Mineral`) y `gamma` (`[0.50, 2.00]`), todos registrados en `.provenance.json`.
  - **`Luna Mineral` con máscara anti-cielo adaptativa (`_compute_mineral_sky_protection_mask`):** transición *smoothstep* relativa a la señal útil entre `max(3·σ_cielo, 0.04·ref_peak)` y `max(8·σ_cielo, 0.16·ref_peak)` tras `black_point`/`white_point`, preservando saturación mineral completa en mares lunares comprimidos mientras el cielo negro permanece 100% protegido.
  - **`Auto-revelado` determinista (`suggest_develop_params`):** calibra wavelets según ruido MAD y SNR estructural, detecta dispersión RGB subpíxel (`> 0.25 px`), sugiere `black_point`, `white_point` conservador (`clip(p995_eff / 0.88, 0.12, 1.0)` cuando la señal post-neutralización queda bajo `0.70`), `gamma`, protección de altas luces y ganancias neutras RGB.
- **Interfaz PySide6 60 FPS (`astra_ui/`):**
  - Controles de **Superresolución (Drizzle)** en **ASTRA Guided** (`1.0× / 1.5× / 2.0×`) y **ASTRA Laboratory** (`pixfrac` `0.40–1.00` + `Rellenar huecos sin cobertura (3×3)`), con estimador y aviso ámbar de RAM en vivo (`> 2.0 GiB`).
  - Nueva pestaña **`Mapa de confianza`** (`ConfidenceMapViewer`) con vista previa `≤1400 px` (mapa de calor científico o escala de grises), barra `0.0 → 1.0`, resumen de métricas y exportación en segundo plano a TIFF 16-bit o PNG.
  - Visor **`Antes / Después`** con zoom por rueda, paneo sincronizado normalizado (`1.0×` ↔ `1.5×`/`2.0×`), alternancia `100% / Encajar`, modo **`Cortina (Antes ↔ Después)`** (*Swipe*) arrastrable a 60 FPS, casilla **`Balance de color neutro (quitar tinte)`**, deslizadores **Punto negro**, **Punto blanco** (`P. blanco:`), **Gamma**, diagnóstico en vivo (`BG · WB · mask · WP`) y **5 presets marcables** (`Crudo`, `Equilibrado`, `Máximo detalle`, `Luna Mineral`, `Auto-revelado`) que se desmarcan automáticamente ante cualquier ajuste manual.
- **Pruebas científicas y benchmark (`tests/test_drizzle.py`, `tests/test_develop.py`, `tests/test_ui_smoke.py`, `benchmarks/benchmark_drizzle.py`):**
  - 61 pruebas automatizadas cubriendo Drizzle `1.0×/1.5×/2.0×`, conservación fotométrica, mapas de confianza, neutralización de tintes RAW/PIPP y cielos de pedestal alto, `white_point`, máscara adaptativa de `Luna Mineral`, `suggest_develop_params`, carga round-trip TIFF/FITS, presets marcables, modo Cortina y cero recortes UI en `960×640`, `1280×800`, `1366×768` y `1920×1080`.

### Cambiado
- Versión promovida oficialmente a **`0.2.0`** en `pyproject.toml`, `astra_core/__init__.py`, `astra_ui/__init__.py` y `packaging/astra.spec` (incluyendo `astra_core.io.load`, `astra_core.planetary.drizzle` y `astra_core.planetary.pipeline` en `HIDDEN_IMPORTS`).
- `tests/test_ui_smoke.py` valida `--version` dinámicamente contra `astra_core.__version__`.

### Resultados medidos (`v0.2.0`)
- **Suite automatizada (`pytest -W error`, `QT_QPA_PLATFORM=offscreen`):** `61 passed`, cero advertencias.
- **Benchmark sintético de recuperación subpíxel (`128×128 → 256×256`, 16 frames 16-bit, `pixfrac=0.65`, ROI interior):**
  - **Clásico `1.0×` + Bilineal `2.0×`:** PSNR `35.787 dB` | RMSE `1064.50 ADU` | MAE `667.26 ADU`.
  - **Clásico `1.0×` + Bicúbico `2.0×`:** PSNR `36.251 dB` | RMSE `1009.12 ADU` | MAE `636.14 ADU`.
  - **ASTRA `v0.2.0` Drizzle `2.0×` (streaming + FFT subpíxel):** PSNR **`39.540 dB`** (**`+3.289 dB`** vs bicúbico, **`+3.753 dB`** vs bilineal) | RMSE **`690.96 ADU`** (**`-31.5%`** vs bicúbico) | MAE **`446.46 ADU`** | Tiempo total `0.1056 s` (`0.0925 s` align+stack) | Pico RAM `11.37 MiB`.

## [0.1.0] - 2026-11-28 (First Public Release)

### Añadido
- **Motor científico puro (`astra_core/`, desacoplado de `PySide6` y `astra_ui`):**
  - **Lector `.SER` en streaming (`astra_core/io/ser.py`):** cabecera estándar v3 de 178 bytes (8/16-bit MONO, Bayer RGGB/GRBG/GBRG/BGGR, RGB y BGR, timestamps opcionales), estrictamente en modo solo lectura (`"rb"`), con detección y corrección automática trazable del bug histórico de bandera `LittleEndian` invertida de PIPP/FireCapture (`endian_mode="auto" | "header" | "little" | "big"`) y normalización `BGR → RGB`.
  - **Evaluación clásica de calidad en streaming (`astra_core/planetary/quality.py`):** métricas `sobel_gradient_energy` y `laplacian_variance` optimizadas en `float32` con reducción `float64` y paralelización CPU acotada (`ThreadPoolExecutor`, presupuesto de memoria en vuelo `512 MiB`, orden determinista `0..N-1`).
  - **Alineación Global y Multipunto por APs (`align.py`, `multipoint.py`):** correlación de fase FFT 2D (`rfft2`/`irfft2`) en `float32`/`complex64` con ventana Hann separable 1D in-place; modo multipunto en dos etapas con rejilla automática de APs (`generate_ap_grid`, `recommend_ap_size`), lotes FFT `complex64`, límite `max_local_shift` y fusión sin costuras `sin²` en `float64` (`MultipointStreamingStacker`).
  - **Apilado en streaming (`astra_core/planetary/stack.py`):** acumulador `float64` por bloques de filas con mapa de cobertura `uint32`, progreso y cancelación limpia (`PipelineCancelledError`).
  - **Balance de canales RGB opcional (`astra_core/planetary/color.py`):** modos `none` (por defecto), `auto_neutral` con neutralización de pedestal de fondo `(img - bg_c) * gain_c + bg_ref` (corrige tintes magenta sin teñir el cielo oscuro) y `manual`.
  - **Revelado no destructivo post-apilado (`astra_core/planetary/develop.py`):** **RGB Align automático** (corrección de dispersión atmosférica), **Wavelets *À Trous* 2D** en 3 escalas B3-spline sobre luminancia con umbral suave MAD, **Luna Mineral** (crominancia suavizada preservando luminancia) y **protección de altas luces** (`tanh` sobre hombro), operando en `float32` vectorizado in-place.
  - **Exportación científica y para compartir (`astra_core/io/export.py`):** TIFF 16/32-bit sin pérdida (`tifffile`), PNG 8/16-bit (solo stdlib `zlib`/`struct` + NumPy) y FITS opcional (`astropy`), bloqueando siempre cualquier sobrescritura del `.SER` original.
  - **Motor de procedencia científica (`astra_core/provenance/record.py`):** hash SHA-256 en streaming por bloques y exportación determinista a `.provenance.json` con todos los parámetros, advertencias, métricas y entorno de ejecución.
  - **CLI multiplataforma (`astra_core/cli.py`):** comandos `astra inspect` y `astra stack` usando únicamente `argparse` de la biblioteca estándar.
- **Interfaz de escritorio PySide6 (`astra_ui/`, Windows y Linux):**
  - Ventana principal oscura y completamente responsiva (`QSplitter` horizontal y vertical no colapsables, `QScrollArea` sin desborde horizontal, reescalado automático `FastTransformation` + pase final `SmoothTransformation`).
  - Dos modos sobre el mismo motor científico: **ASTRA Guided** (3 pasos con presets documentados, tamaño de AP sugerido y balance neutro opcional) y **ASTRA Laboratory** (control completo, inspección de cabecera `.SER`, tabla de calidad/desplazamientos y visor estructurado de procedencia JSON).
  - Ejecución asíncrona en `QThread` con progreso, tiempo transcurrido y botón **Cancelar** funcional.
  - Visor Antes/Después con panel de **Revelado post-apilado en tiempo real** (vista previa ligera `≤1400 px` en `QThreadPool` con coalescing y caché de `RGB Align`, `auto-stretch` `asinh` seguro para altas luces, botones **Abrir carpeta** y **Exportar imagen...** a resolución completa en segundo plano).
  - Soporte de flags `--version` y `--self-check` en `astra_ui/app.py` para verificación automatizada del binario empaquetado.
- **Empaquetado Windows y Documentación Pública:**
  - `packaging/astra.spec` y `packaging/build_windows.ps1` para generar `ASTRA-0.1.0-win64.exe` (con ícono multi-resolución `docs/assets/astra_icon.ico` incrustado, `AppUserModelID` en Windows para barra de tareas y recurso empaquetado en `sys._MEIPASS`) y `SHA256SUMS.txt` de forma reproducible.
  - `LICENSE` (MIT), `README.md` (con banner oficial `docs/assets/astra_banner.jpeg` y capturas reales), `docs/COMPETITIVE_ANALYSIS.md`, `docs/ASTRA_MASTER_PLAN.md` y laboratorio de benchmarks reproducible (`benchmarks/benchmark_planetary.py`) con métricas justas por **ROI interior**.

### Resultados medidos (`v0.1.0`)
- **Suite automatizada (`pytest`, modo offscreen):** 34 pruebas en verde (separación motor–interfaz, integridad SHA-256, distorsión no rígida multipunto, neutralización de pedestal, Wavelets/RGB Align/PNG y geometría responsiva anti-recorte).
- **Benchmark sintético (200 frames, 640×480, 16-bit mono, 117.19 MiB, `keep=25%`):** `2.281 s` (`87.66 fps`), pico RAM `27.73 MiB` (`0.24×` archivo), PSNR `35.05 dB → 51.97 dB` (`+16.92 dB`), reducción de ruido `7.07×` (`MAE = 0.000 px`).
- **Benchmark real vs. AutoStakkert! 4.0.13 (`aqui (2)_pipp.ser`, 6096×4051 px, 24.7 MP, 16-bit BGR, 989.14 MiB, `keep=40%`, ROI interior `3645×5486×3`):**
  - **ASTRA `0.1.0` global:** `9.104 s` | `1,604.23 MiB` RAM | Sobel ROI `5.542e-05` | Laplaciano ROI `6.889e-06` | `0.000%` clipping negro.
  - **ASTRA `0.1.0` multipunto `AP=512`:** `16.626 s` | `2,665.90 MiB` RAM | `173/345` APs activos (`0` rechazos) | Sobel ROI `5.291e-05` | Laplaciano ROI `6.220e-06` (+13.3% vs AutoStakkert! 4.0.13 `5.488e-06`).
  - **AutoStakkert! 4.0.13 (32 hilos, 1 AP):** `~10.1 s` | Sobel ROI `5.479e-05` | Laplaciano ROI `5.488e-06` | `0.074%` clipping negro global (`expand=True`).
