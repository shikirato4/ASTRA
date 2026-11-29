# Changelog

Todos los cambios notables en **ASTRA** se documentan en este archivo.

El formato está basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y este proyecto sigue [Versionado Semántico](https://semver.org/lang/es/).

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
