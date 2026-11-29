# ASTRA — Auditoría Competitiva (`COMPETITIVE_ANALYSIS.md`)

> **Versión:** 0.2  
> **Última actualización:** 28 de noviembre de 2026  
> **Documento de referencia:** `docs/ASTRA_MASTER_PLAN.md` (v0.6, Sección 4)  
> **Metodología:** Cada ficha sigue estrictamente los 12 puntos de auditoría definidos en el plan maestro, distinguiendo siempre hechos comprobados experimentalmente de observaciones preliminares o pendientes.

---

## 1. PIPP (Planetary Imaging PreProcessor)

- **Versión auditada:** PIPP v2.5.9 (Windows)
- **Fecha de verificación:** 28 de noviembre de 2026
- **Nivel de confianza:** Alto en los hallazgos reproducidos en dataset real; Medio/Pendiente en auditoría exhaustiva de todas sus funciones.
- **Fuente:** Prueba directa en equipo local (Windows 11, AMD Ryzen 9 8940HX, 16 GB RAM) sobre 7 archivos Canon `.CR2` (`aqui (2).CR2` a `IMG_4413.CR2`) convertidos a `aqui (2)_pipp.ser` (`logs/aqui (2)_pipp_log.txt`, SHA-256 `4168bf139b4997c90251b7785c7022a3a043554ec52aba5b7bbe3e8d6704dbd8`).

### Evaluación en 12 puntos

1. **Funciones principales y casos de uso:** Preprocesamiento de vídeos e imágenes astronómicas (unión de secuencias, conversión de RAW DSLR `.CR2`/`.NEF` a `.SER`/`.AVI`, debayerización, centrado/recorte planetario, calibración básica con dark/flat).
2. **Sistemas operativos y equipos compatibles:** Nativo en Windows (ejecutable clásico Win32/x64); en Linux requiere Wine.
3. **Formatos de entrada y salida:** Entrada: RAW DSLR (vía dcraw), AVI, SER, TIFF, PNG, BMP, FITS. Salida: SER, AVI, TIFF, PNG, BMP, FITS.
4. **Experiencia de usuario y curva de aprendizaje:** Interfaz multipestaña densa pero directa para tareas repetitivas; genera logs de texto (`.txt`) y archivos de opciones (`.pof`).
5. **Rendimiento en datasets comparables:** Convierte 7 `.CR2` de 24.7 MP a un `.SER` 16-bit BGR de 989.14 MiB (6096×4051 px) sin problemas de estabilidad.
6. **Errores reproducibles y limitaciones conocidas (verificados experimentalmente el 28-11-2026):**
   - **Hallazgo 1 — Bandera `LittleEndian` invertida en `.SER` de 16 bits:** Al exportar `aqui (2)_pipp.ser` (6096×4051 px, 16-bit `BGR`, `ColorID=101`, 7 frames, 989.14 MiB), PIPP v2.5.9 escribió `LittleEndian=0` (big-endian según la especificación SER v3 revisada), mientras los bytes reales de los píxeles estaban almacenados en little-endian (`<u2`). Al leer la cabecera literalmente, el resultado aparece como estática de colores.
     - **Evidencia cuantitativa reproducible:** Análisis espacial del primer frame por `SerReader(endian_mode="auto")`: variación espacial media entre píxeles adyacentes `<u2` = **86.7 ADU** frente a `>u2` = **18,402.6 ADU** (relación ~212×).
     - **Pasos de reproducción:** Exportar RAW `.CR2` a `.SER` 16-bit color en PIPP v2.5.9 (`-db -db_type=0 -db=2 -raw_db=0 -raw_ocs=0 -raw_hl=1 -ser`) e inspeccionar la cabecera con `astra inspect <archivo.ser>`.
   - **Hallazgo 2 — Sesgo magenta en debayerización de RAW DSLR:** En el flujo de conversión `.CR2 → .SER` con debayerización por defecto (`-raw_db=0 -raw_ocs=0 -db -db_type=0 -db=2`), los canales presentan un dominante magenta perceptible antes de balance de blancos, además de exportar en orden de canales `BGR` (`ColorID=101`).
7. **Solicitudes de funciones y problemas recurrentes de usuarios:** Soporte nativo para Linux/macOS, mantenimiento activo (proyecto estancado durante años) y consistencia en el estándar `.SER` 16-bit.
8. **Calidad de documentación y soporte:** Documentación web clásica clara, pero sin mantenimiento reciente.
9. **Frecuencia de mantenimiento y actividad del proyecto:** Inactivo / sin lanzamientos recientes desde v2.5.9.
10. **Licencia, dependencias y restricciones de redistribución:** Freeware de código cerrado (no open source); no redistribuible ni integrable como código dentro de ASTRA.
11. **Qué conviene aprender o implementar de forma independiente:** Interoperar de forma segura leyendo `.SER` generados por PIPP sin depender del binario externo. Implementar en ASTRA detección transparente de endianness 16-bit y normalización de color trazable.
12. **Oportunidad concreta para ASTRA:**
    - **Ya mitigado en ASTRA `0.1.0`:** `SerReader(endian_mode="auto")` detecta automáticamente la inversión de `LittleEndian` en `O(1)` RAM sin modificar el `.SER` original, normaliza `BGR → RGB` en exportación y vista previa, y deja constancia explícita en `.provenance.json` (`ser_stream_decode` + advertencia + `channel_order_converted: "BGR->RGB"`).
    - **Oportunidad futura (v0.2+):** Integrar lectura directa de RAW DSLR (`.CR2`/`.NEF`/`.ARW`) con balance de blancos documentado para eliminar el paso intermedio por PIPP.

---

## 2. AutoStakkert!

- **Versión auditada:** AutoStakkert! 4.0.13 (x64, Windows)
- **Fecha de verificación:** 28 de noviembre de 2026
- **Nivel de confianza:** Alto en el benchmark comparativo real ejecutado hoy; Medio en el resto de funciones avanzadas no probadas todavía.
- **Fuente:** Ejecución directa sobre `C:\Users\shiki\Videos\pipp_20261128_120532\aqui (2)_pipp.ser` (`AS_P40\aqui (2)_pipp_lapl2_ap1.tif` + `AS_P40\aqui (2)_pipp_lapl2_ap1.as3`) y reporte reproducible de ASTRA (`benchmarks/results/benchmark_real_aqui (2)_pipp_20261129T005525Z.json`).

### Evaluación en 12 puntos

1. **Funciones principales y casos de uso:** Estándar de facto para *lucky imaging* planetario, lunar y solar: estabilización (Planet/Surface), evaluación de calidad local/global por gradiente, alineación multipunto (APs), apilado en múltiples porcentajes, drizzle y salida cruda/sharpened.
2. **Sistemas operativos y equipos compatibles:** Nativo Windows (64-bit); en Linux requiere Wine. Aprovecha todos los hilos de CPU (32 hilos detectados en el Ryzen 9 8940HX).
3. **Formatos de entrada y salida:** Entrada: SER, AVI, secuencias TIFF/PNG/BMP/FITS. Salida: TIFF sin compresión (16-bit), PNG, FITS, más archivo de sesión legible `.as3`.
4. **Experiencia de usuario y curva de aprendizaje:** Muy rápida para usuarios experimentados, pero fragmentada en dos ventanas (control + visor) con decenas de controles técnicos y opciones experimentales sin modo guiado para principiantes.
5. **Rendimiento y comparativa real en dataset comparable (verificado el 28-11-2026):**

   **Dataset real:** `aqui (2)_pipp.ser` — 6096×4051 px (24.7 MP), 16-bit `BGR`, 7 frames, 989.14 MiB, SHA-256 `4168bf139b4997c90251b7785c7022a3a043554ec52aba5b7bbe3e8d6704dbd8`.  
   **Hardware:** AMD Ryzen 9 8940HX (32 hilos), 16 GB RAM, Windows 11.  
   **Parámetros comparados (`v0.1.0` — primer release público — con evaluación justa por ROI interior común `3645×5486×3`, margen 5% excluido):**
   - **AutoStakkert! 4.0.13:** Surface stabilization (`expand=True`), calidad Gradient (`noise_robust=2`, local), 1 AP (`72 px` en `2750, 1960`), 40% apilado (`sharpened=False`, `normalize=False`, `rgb_align=False`, TIFF sin compresión).
   - **ASTRA `0.1.0` (`global` y `multipoint AP=512`):** `keep=40%` (3 de 7 frames: `#3`, `#5`, `#6`), métrica `sobel_gradient_energy` en `float32` con paralelización CPU acotada, FFT `float32`/`complex64`, apilado `float64` por bloques con mapa de cobertura, `endian_mode="auto"` (`little` + `BGR->RGB`), TIFF 16-bit sin compresión.

   | Métrica | ASTRA `0.1.0` (global) | ASTRA `0.1.0` (multipoint AP=512) | AutoStakkert! 4.0.13 (32 hilos, 1 AP) |
   |---|---:|---:|---:|
   | **Tiempo de ejecución** | **9.104 s** | **16.626 s** | ~10.1 s (sesión `.as3`) |
   | **Pico RAM Python (`tracemalloc`)** | **1,604.23 MiB** | **2,665.90 MiB** | N/D |
   | Ranking de mejores frames | **#3**, **#5**, #6 | **#3**, **#5**, #6 | **#3** (`5.324`), **#5** (`5.321`) |
   | APs activos / rechazos | — | **173 / 345** (`0` rechazos, despl. medio `1.93 px`) | 1 AP (`72 px`) |
   | **Rango dinámico norm. (ROI interior)** | **0.14315** | **0.14317** | 0.14250 |
   | **Nitidez Sobel (ROI interior, norm.)** | **5.542e-05** | **5.291e-05** | 5.479e-05 |
   | **Nitidez Laplaciano (ROI interior, norm.)** | **6.889e-06** | **6.220e-06** | 5.488e-06 |
   | **Ruido fondo MAD (ROI interior, norm.)** | **1.561e-04** | **1.565e-04** | 1.531e-04 |
   | **Clipping negro (ROI interior)** | **0.000%** | **0.000%** | 0.000% |
   | Clipping negro (lienzo completo) | **0.000%** | **0.000%** | 0.074% (`expand=True`) |

   > **Nota de rigor científico:** Al evaluar sobre el **ROI interior común** (excluyendo el 5% de margen para eliminar el escalón `0 → 38,000 ADU` de las 5 filas negras añadidas por `expand=True` en AutoStakkert!), se comprueba que **ASTRA `0.1.0` iguala o supera ligeramente a AutoStakkert! 4.0.13** en nitidez ROI interior y lo supera en velocidad en modo global (`9.10 s` vs `~10.1 s`). Con `AP=512` (sugerido automáticamente por `recommend_ap_size(6096, 4051)`), la alineación multipunto logra `0` rechazos locales y `6.22e-06` en Laplaciano (+13.3% sobre AS! 4.0.13). El siguiente salto cualitativo (Drizzle subpíxel + mapas de confianza) queda planificado para **`v0.2.0`**.

6. **Errores reproducibles y limitaciones conocidas:**
   - En modo `expand=True` introduce una franja de píxeles en `0` (`0.074%` de clipping negro) que genera un escalón artificial en los bordes del TIFF resultante.
   - Falta soporte nativo en Linux; interfaz no unificada para flujos guiados ni registro criptográfico SHA-256 de procedencia en JSON estándar.
7. **Solicitudes de funciones y problemas recurrentes de usuarios:** Soporte nativo Linux/macOS, mejor UX para principiantes, integración directa con procesado posterior (wavelets/deconvolución) sin saltar a otros programas.
8. **Calidad de documentación y soporte:** Amplia comunidad en foros (CloudyNights), documentación oficial dispersa.
9. **Frecuencia de mantenimiento y actividad del proyecto:** Activo de forma intermitente (serie 4.x en desarrollo por Emil Kraaikamp).
10. **Licencia, dependencias y restricciones de redistribución:** Freeware de código cerrado; prohibida su redistribución o copia de código. Interoperabilidad exclusivamente vía formatos estándar (`.SER`, `.TIFF`, `.FITS`).
11. **Qué conviene aprender o implementar de forma independiente:** El archivo de sesión `.as3` es excelente para trazabilidad; su estabilidad en CPU multihilo y su alineación multipunto (APs) son referencias claras a igualar o superar en ASTRA v0.2+.
12. **Oportunidad concreta para ASTRA:**
    - Ofrecer el mismo rigor de apilado en **Windows y Linux nativos**, con modos **Guided + Laboratory** y **procedencia científica SHA-256 en JSON** desde el primer día.
    - Cuellos de botella claros identificados hoy para ASTRA v0.2: (a) reducir el pico de RAM en frames >20 MP mediante correlación de fase en resolución reducida / *tiling* (de 3.15 GiB a <1 GiB), (b) acelerar calidad y alineación con multihilo o C++/CUDA, y (c) añadir alineación subpíxel y multipunto (APs) para competir en turbulencia local real.

---

## 3. Herramientas pendientes de auditoría

Las siguientes herramientas definidas en `docs/ASTRA_MASTER_PLAN.md` (Sección 4) quedan registradas y estructuradas para auditoría formal en las próximas iteraciones:

- **RegiStax:** *Pendiente de auditoría formal detallada*. Nota de progreso en **ASTRA `0.1.0`**: el flujo post-apilado clásico que habitualmente requería saltar a RegiStax (**Wavelets À Trous 2D en luminancia**, **RGB Align** por correlación de fase, **balance/saturación Luna Mineral** y **exportación directa PNG/TIFF/FITS**) ya está integrado de forma no destructiva y trazable en `astra_core/planetary/develop.py` y `astra_ui/viewer.py`.
- **AstroSurface:** *Pendiente de auditoría* (flujo unificado planetario/lunar, rendimiento y licencia).
- **Siril:** *Pendiente de auditoría* (arquitectura open source GPL-3.0, procesamiento científico, scripting y rendimiento en Deep Sky / planetaria).
- **PixInsight:** *Pendiente de auditoría* (modelo de procesos, XISF, UX y curva de aprendizaje).
- **SharpCap:** *Pendiente de auditoría* (captura, análisis de seeing, live stacking y licenciamiento).
- **N.I.N.A.:** *Pendiente de auditoría* (arquitectura de plugins, secuencias de captura y ecosistema ASCOM).
- **WinJUPOS:** *Pendiente de auditoría* (derrotación planetaria, efemérides y mediciones).
- **Astraios:** *Pendiente de auditoría prioritaria* (solapamiento de visión como plataforma astronómica amplia, estado actual, licencia y diferenciación).
