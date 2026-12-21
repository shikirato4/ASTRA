<p align="center">
  <img src="docs/assets/astra_banner.jpeg" alt="ASTRA — Astrophotography Engine" width="820" />
</p>

# ASTRA

**ASTRA** (*Astronomical Scientific Tracking, Registration & Analysis* — nombre provisional) es una plataforma astronómica de escritorio open source para **Windows y Linux**, diseñada para el procesamiento científico verificable de datos observacionales.

> **Versión actual:** `0.2.1` *(Superresolución multiframe Drizzle `1.5×/2.0×`, Mapas de Confianza píxel a píxel, apertura directa de apilados TIFF/FITS, neutralización física de color RAW/PIPP, niveles Punto negro/Punto blanco/Gamma, **Color avanzado** tipo Lightroom, **Histograma RGB en vivo**, **Deshacer/Rehacer**, **Presets `.json`**, Auto-revelado determinista, visor 60 FPS con modo Cortina y CI/CD en GitHub Actions)*  
> **Repositorio:** [https://github.com/shikirato4/ASTRA](https://github.com/shikirato4/ASTRA) · **Licencia:** MIT ([LICENSE](LICENSE))

## Quick Start (English)

Free, open-source (MIT) deterministic lunar & planetary `.SER` stacker and real-time processor for Windows (and Linux from source) — pure classical math, no generative AI.

- **Download (`v0.2.1`):** [Release v0.2.1](https://github.com/shikirato4/ASTRA/releases/tag/v0.2.1) · [ASTRA-0.2.1-win64.exe](https://github.com/shikirato4/ASTRA/releases/download/v0.2.1/ASTRA-0.2.1-win64.exe) · [SHA256SUMS.txt](https://github.com/shikirato4/ASTRA/releases/download/v0.2.1/SHA256SUMS.txt) (`SHA-256`: `0a71c007c5b97f9d94ea3f4210fbe4178fb39222b634cd4ac8aae65832fcce55`)
- **Windows SmartScreen:** the standalone `.exe` is unsigned (no commercial certificate), so click **`More info`** → **`Run anyway`** on first launch.
- **Bug reports & feedback:** [open a GitHub Issue](https://github.com/shikirato4/ASTRA/issues/new/choose) and attach a screenshot plus the generated `.provenance.json` file.

---

![ASTRA — Apilado Multipunto + Revelado Luna Mineral](docs/assets/astra_v01_develop.png)

![ASTRA — Comparación Antes / Después (Wavelets Máximo detalle)](docs/assets/astra_v01_preview.png)

---

## Instalación rápida (Windows)

Ejecutable independiente listo para usar en **Windows 64-bit** — **no requiere instalar Python ni ninguna dependencia adicional**.

1. **Descarga el ejecutable desde Releases (`v0.2.1`):**
   - **Descarga directa (`.exe`):** [ASTRA-0.2.1-win64.exe](https://github.com/shikirato4/ASTRA/releases/download/v0.2.1/ASTRA-0.2.1-win64.exe)
   - **Checksums SHA-256:** [SHA256SUMS.txt](https://github.com/shikirato4/ASTRA/releases/download/v0.2.1/SHA256SUMS.txt)
   - **Página del release:** [GitHub Releases (`v0.2.1`)](https://github.com/shikirato4/ASTRA/releases/tag/v0.2.1)

2. **Aviso de Windows SmartScreen:**
   - Al ser software libre de código abierto sin un certificado comercial de pago, Windows puede mostrar la ventana azul *"Windows protegió su PC"* al abrirlo por primera vez.
   - Haz clic en **`Más información`** → **`Ejecutar de todas formas`**.
   - *(Opcional)* Si deseas verificar que el archivo descargado es idéntico al publicado, ejecuta en PowerShell y compara el código con `SHA256SUMS.txt`:
     ```powershell
     Get-FileHash .\ASTRA-0.2.1-win64.exe -Algorithm SHA256
     Get-Content .\SHA256SUMS.txt
     ```

3. **Primer uso en 3 pasos:**
   1. **Abre tu captura:** selecciona un video planetario/lunar **`.SER`** (en modo *Guided* o *Laboratory*), o carga directamente una imagen ya apilada con **`Abrir apilado (TIFF/FITS)...`**.
   2. **Procesa y revela:** ejecuta el apilado (Global, Multipunto o Drizzle `1.5×/2.0×`) y ajusta el revelado en vivo usando los presets, Wavelets, Niveles, **Color avanzado**, **Histograma RGB en vivo**, **Deshacer/Rehacer (`Ctrl+Z` / `Ctrl+Y`)** o tus propios **Presets `.json`**.
   3. **Exporta:** guarda el resultado en **TIFF 16/32-bit**, **PNG** o **FITS**; ASTRA generará automáticamente el archivo de trazabilidad **`.provenance.json`** junto a tu imagen sin tocar nunca tus datos originales.

4. **Cómo reportar fallas o sugerencias:**
   - Si encuentras algún error, comportamiento inesperado o tienes una idea de mejora, basta con enviar una **captura de pantalla** junto con el archivo **`.provenance.json`** generado (o abrir un [Issue en GitHub](https://github.com/shikirato4/ASTRA/issues)).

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

## Estado actual (`v0.2.1`) vs. Roadmap

| Área | Implementado en `v0.2.1` | Roadmap (`v0.3.0+`) |
|---|---|---|
| **Entrada `.SER` y apilados** | Lector streaming `.SER` v3 (8/16-bit MONO, Bayer, RGB, BGR, timestamps), detección automática de `LittleEndian` invertido (PIPP/FireCapture) y `BGR → RGB`; **apertura directa de apilados TIFF/FITS** en solo lectura con SHA-256 en streaming | Lectura nativa de RAW DSLR (`.CR2`/`.NEF`/`.ARW`) y recuperación de archivos dañados |
| **Calidad de frames** | Métricas clásicas `sobel_gradient_energy` y `laplacian_variance` en `float32` con paralelización CPU acotada (`ThreadPoolExecutor`) y orden determinista | Estimación de *seeing* por región y mapas de calidad local |
| **Alineación, apilado y Drizzle** | Correlación de fase FFT `float32`/`complex64` con refinamiento subpíxel (**Global** y **Multipunto por APs** con fusión `sin²`), acumulador `float64` por bloques, **Superresolución Drizzle `1.5×`/`2.0×` en streaming** (Fruchter & Hook, 2002) con `pixfrac` y **Mapas de Confianza / cobertura** píxel a píxel | Deconvolución PSF avanzada y comparación multi-algoritmo |
| **Revelado y exportación** | **Neutralización física de color por canal** (cielos de pedestal alto y tintes RAW/PIPP), niveles completos (**Punto negro**, **Punto blanco**, **Gamma**), **Wavelets *À Trous* 2D**, **RGB Align**, **`Luna Mineral` con máscara anti-cielo adaptativa**, **Color avanzado** (Temperatura, Matiz, Intensidad y saturación selectiva por banda), **`Auto-revelado` determinista** (`suggest_develop_params`), protección de altas luces y exportación a **TIFF 16/32-bit**, **PNG** y **FITS** + `.provenance.json` | Calibración espectrofotométrica y perfiles por planeta |
| **Interfaces y validación** | CLI `astra`, app de escritorio PySide6 `astra-ui` responsiva (Guided + Laboratory) con visor 60 FPS, modo **Cortina (Swipe)**, paneo sincronizado, **Histograma RGB en vivo**, **Deshacer/Rehacer (`Ctrl+Z`/`Ctrl+Y`)**, **Presets `.json`** guardables/cargables, pestaña **Mapa de confianza**, 5 presets marcables, estimador de RAM Drizzle en vivo, empaquetado Windows `.exe`, CI/CD en GitHub Actions y **69 pruebas automatizadas** | **`v0.3.0+`:** Restauración neuronal auditable (GPU local + mapa de residuales `AI Scientific Auditor`), Deep Sky, Solar y control de equipo (ASCOM/Alpaca/INDI) |

---

## Benchmarks reales medidos (`v0.1.0` – `v0.2.0`)

Medidos en Windows 11, AMD Ryzen 9 8940HX, 16 GB RAM, Python 3.14.7, NumPy 2.5.3.

### 1. Benchmark sintético de Superresolución Drizzle `2.0×` (`v0.2.0`: `128×128 → 256×256`, 16 frames 16-bit, `pixfrac=0.65`, ROI interior)

| Método | PSNR (ROI) | RMSE (ADU) | MAE (ADU) | Mejora vs. Bicúbico |
|---|---:|---:|---:|---:|
| Clásico `1.0×` + Bilineal `2.0×` | `35.787 dB` | `1064.50` | `667.26` | `-0.464 dB` |
| Clásico `1.0×` + Bicúbico `2.0×` | `36.251 dB` | `1009.12` | `636.14` | base |
| **ASTRA `v0.2.0` Drizzle `2.0×` (streaming + FFT subpíxel)** | **`39.540 dB`** | **`690.96`** | **`446.46`** | **`+3.289 dB` / `-31.5% RMSE`** |

### 2. Benchmark sintético reproducible (200 frames, 640×480, 16-bit mono, `117.19 MiB`, `keep=25%`)

| Métrica | Resultado medido |
|---|---:|
| Tiempo total del pipeline | **2.281 s** (**87.66 fps**) |
| Pico de memoria Python (`tracemalloc`) | **27.73 MiB** (**0.24×** el tamaño del `.SER`) |
| PSNR frente a *ground truth* | `35.05 dB` (mejor frame) → **`51.97 dB`** (**+16.92 dB**) |
| Reducción de ruido de fondo (std ADU) | `1150.65` → **`162.79`** (**7.07×**, `+16.99 dB SNR`, límite teórico $\sqrt{50}$) |
| Error de recuperación `(dy, dx)` | **MAE = 0.000 px \| Máx = 0.000 px** |

### 3. Benchmark real vs. AutoStakkert! 4.0.13 (`aqui (2)_pipp.ser`, 6096×4051 px, 24.7 MP, 16-bit BGR, `989.14 MiB`, `keep=40%`)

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
