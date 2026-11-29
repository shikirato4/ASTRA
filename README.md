<p align="center">
  <img src="docs/assets/astra_banner.jpeg" alt="ASTRA — Astrophotography Engine" width="820" />
</p>

# ASTRA

**ASTRA** (*Astronomical Scientific Tracking, Registration & Analysis* — nombre provisional) es una plataforma astronómica de escritorio open source para **Windows y Linux**, diseñada para el procesamiento científico verificable de datos observacionales.

> **Versión actual:** `0.1.0` *(First Public Release — Planetaria/Lunar completo: `.SER` streaming, Multipunto APs, Wavelets/RGB Align/Luna Mineral y procedencia SHA-256)*  
> **Repositorio:** [https://github.com/shikirato4/ASTRA](https://github.com/shikirato4/ASTRA) · **Licencia:** MIT ([LICENSE](LICENSE))

![ASTRA — Apilado Multipunto + Revelado Luna Mineral](docs/assets/astra_v01_develop.png)

![ASTRA — Comparación Antes / Después (Wavelets Máximo detalle)](docs/assets/astra_v01_preview.png)

---

## Descarga (Windows 64-bit)

Ejecutable independiente listo para usar en Windows 64-bit (sin instalar Python):

- **Descarga directa (`.exe`):** [ASTRA-0.1.0-win64.exe](https://github.com/shikirato4/ASTRA/releases/download/v0.1.0/ASTRA-0.1.0-win64.exe)
- **Checksums SHA-256:** [SHA256SUMS.txt](https://github.com/shikirato4/ASTRA/releases/download/v0.1.0/SHA256SUMS.txt)
- **Todos los releases:** [GitHub Releases (`latest`)](https://github.com/shikirato4/ASTRA/releases/latest)

Verifica la integridad en PowerShell antes de abrirlo:
```powershell
Get-FileHash .\ASTRA-0.1.0-win64.exe -Algorithm SHA256
Get-Content .\SHA256SUMS.txt
```

Para compilar el ejecutable localmente desde el código fuente en Windows:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\packaging\build_windows.ps1
```

---

## Principios científicos de ASTRA

- **Inmutabilidad de datos originales:** ASTRA abre siempre tus capturas `.SER` en modo estrictamente solo lectura (`"rb"`) y bloquea cualquier intento de sobrescritura. Toda salida es un archivo derivado.
- **Memoria acotada por streaming:** diseñado para hardware estándar (**16 GB RAM / 8 GB VRAM**). Nunca carga archivos `.SER` completos en memoria; opera frame a frame y por bloques de filas.
- **Trazabilidad científica obligatoria (`.provenance.json`):** cada ejecución exporta un archivo JSON determinista junto a la imagen derivada con el **SHA-256** del `.SER` original, metadatos completos de cabecera, parámetros exactos de cada algoritmo, frames seleccionados/descartados, diagnósticos multipunto, ganancias de color, parámetros de revelado, advertencias y entorno de ejecución.
- **Dos niveles de experiencia sobre un mismo motor (`astra_core`):**
  - **ASTRA Guided:** flujo guiado en 3 pasos con presets documentados, tamaño de AP sugerido por resolución y balance de color neutro opcional.
  - **ASTRA Laboratory:** control completo de parámetros, inspección de cabecera `.SER`, tabla de calidad/desplazamientos y visor estructurado de procedencia JSON.
- **Rigor frente a la IA:** no se utilizan redes neuronales donde un método matemático clásico es más preciso, rápido o interpretable.

---

## Estado actual (`v0.1.0`) vs. Roadmap

| Área | Implementado en `v0.1.0` | Roadmap (`v0.2.0+`) |
|---|---|---|
| **Entrada `.SER`** | Lector streaming v3 (8/16-bit MONO, Bayer, RGB, BGR, timestamps), detección automática del bug de `LittleEndian` invertido (PIPP/FireCapture) con advertencia explícita y normalización `BGR → RGB` | Lectura nativa de RAW DSLR (`.CR2`/`.NEF`/`.ARW`) y recuperación de archivos dañados |
| **Calidad de frames** | Métricas clásicas `sobel_gradient_energy` y `laplacian_variance` en `float32` con paralelización CPU acotada (`ThreadPoolExecutor`) y orden determinista | Estimación de *seeing* por región y mapas de calidad local |
| **Alineación y apilado** | Correlación de fase FFT `float32`/`complex64` (**Global** y **Multipunto por APs** con fusión `sin²` sin costuras y `recommend_ap_size`), acumulador `float64` por bloques con mapa de cobertura | **`v0.2.0`:** Superresolución multiframe / **Drizzle subpíxel** + **Mapas de confianza / incertidumbre** |
| **Revelado y exportación** | Balance lineal RGB opcional (`none` por defecto, `auto_neutral` con neutralización de pedestal de fondo, `manual`), **revelado no destructivo post-apilado** (**Wavelets *À Trous* 2D**, **RGB Align**, **Luna Mineral**, protección de altas luces) y exportación directa a **TIFF 16/32-bit**, **PNG** y **FITS** | Deconvolución PSF avanzada y comparación multi-algoritmo |
| **Interfaces y validación** | CLI `astra`, app de escritorio PySide6 `astra-ui` responsiva (Guided + Laboratory) con vista previa 60 FPS en hilo secundario, botones **Abrir carpeta** / **Exportar imagen...**, cancelación limpia, empaquetado Windows `.exe` y suite de benchmarks reproducible | **`v0.3.0+`:** Restauración neuronal auditable (GPU local + mapa de residuales `AI Scientific Auditor`), Deep Sky, Solar y control de equipo (ASCOM/Alpaca/INDI) |

---

## Benchmarks reales medidos (`v0.1.0`)

Medidos en Windows 11, AMD Ryzen 9 8940HX, 16 GB RAM, Python 3.14.7, NumPy 2.5.3.

### 1. Benchmark sintético reproducible (200 frames, 640×480, 16-bit mono, `117.19 MiB`, `keep=25%`)

| Métrica | Resultado medido |
|---|---:|
| Tiempo total del pipeline | **2.281 s** (**87.66 fps**) |
| Pico de memoria Python (`tracemalloc`) | **27.73 MiB** (**0.24×** el tamaño del `.SER`) |
| PSNR frente a *ground truth* | `35.05 dB` (mejor frame) → **`51.97 dB`** (**+16.92 dB**) |
| Reducción de ruido de fondo (std ADU) | `1150.65` → **`162.79`** (**7.07×**, `+16.99 dB SNR`, límite teórico $\sqrt{50}$) |
| Error de recuperación `(dy, dx)` | **MAE = 0.000 px \| Máx = 0.000 px** |

### 2. Benchmark real vs. AutoStakkert! 4.0.13 (`aqui (2)_pipp.ser`, 6096×4051 px, 24.7 MP, 16-bit BGR, `989.14 MiB`, `keep=40%`)

Evaluación justa sobre **ROI interior común** (`3645×5486×3`, 5% de margen excluido para eliminar el sesgo de las 5 filas negras añadidas por `expand=True` en AutoStakkert!). Detalle completo en [docs/COMPETITIVE_ANALYSIS.md](docs/COMPETITIVE_ANALYSIS.md).

| Métrica | ASTRA `0.1.0` (global) | ASTRA `0.1.0` (multipoint `AP=512`) | AutoStakkert! 4.0.13 (32 hilos, 1 AP) |
|---|---:|---:|---:|
| **Tiempo total** | **9.104 s** | **16.626 s** | ~10.1 s |
| **Pico RAM Python (`tracemalloc`)** | **1,604.23 MiB** | **2,665.90 MiB** | N/D |
| APs activos / rechazos | — | **173 / 345** (`0` rechazos) | 1 AP (`72 px`) |
| Nitidez Sobel (ROI interior, norm.) | **5.542e-05** | **5.291e-05** | 5.479e-05 |
| Nitidez Laplaciano (ROI interior, norm.) | **6.889e-06** | **6.220e-06** | 5.488e-06 |
| Ruido fondo MAD (ROI interior, norm.) | **1.561e-04** | **1.565e-04** | 1.531e-04 |
| Clipping negro (lienzo completo) | **0.000%** | **0.000%** | 0.074% (`expand=True`) |

---

## Instalación desde código fuente (Windows y Linux)

Requiere **Python 3.10+**.

```bash
git clone https://github.com/shikirato4/ASTRA.git
cd ASTRA
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"      # o ".[all]" para incluir soporte FITS (astropy)
```

### Linux (bash / zsh)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"      # o ".[all]" para incluir soporte FITS (astropy)
```

---

## Uso rápido

### Interfaz de escritorio (Guided + Laboratory)
```bash
astra-ui
# o sin instalar scripts:
python -m astra_ui.app
```

### Línea de comandos (CLI)
```bash
# Inspeccionar cabecera .SER y calcular SHA-256 en streaming (solo lectura)
astra inspect captura.ser --hash

# Apilado global rápido (TIFF 16-bit + .provenance.json)
astra stack captura.ser -o salida_stack.tiff --keep 25

# Apilado multipunto por APs + balance de color neutro opcional
astra stack captura.ser -o salida_mp.tiff --keep 40 --align multipoint --ap-size 128 --color-balance auto_neutral
```

### Benchmarks y pruebas
```bash
# Ejecutar toda la suite de pruebas (modo headless multiplataforma)
QT_QPA_PLATFORM=offscreen pytest -v    # Linux/macOS
# En Windows PowerShell:
# $env:QT_QPA_PLATFORM="offscreen"; pytest -v

# Benchmark sintético reproducible (200 frames 640x480)
python benchmarks/benchmark_planetary.py --synthetic --frames 200 --width 640 --height 480

# Benchmark real con comparación contra AutoStakkert! (ROI interior)
python benchmarks/benchmark_planetary.py --input captura.ser --baseline salida_autostakkert.tif --keep 40 --align multipoint --ap-size 512
```

---

## Documentación del proyecto

- [docs/ASTRA_MASTER_PLAN.md](docs/ASTRA_MASTER_PLAN.md) — Visión, decisiones y hoja de ruta viva (`v0.7`).
- [docs/COMPETITIVE_ANALYSIS.md](docs/COMPETITIVE_ANALYSIS.md) — Auditoría competitiva con evidencia real (`PIPP`, `AutoStakkert!`).
- [docs/CHANGELOG.md](docs/CHANGELOG.md) — Historial cronológico de versiones y mejoras medibles.
- [AGENTS.md](AGENTS.md) — Reglas obligatorias de arquitectura, integridad científica y alcance activo.
