# AGENTS.md — Reglas obligatorias del proyecto ASTRA

> **Versión:** 0.2  
> **Última actualización:** 28 de noviembre de 2026  
> **Documento de referencia:** `docs/ASTRA_MASTER_PLAN.md` (v0.5)

Este archivo define las reglas estrictas que debe seguir cualquier agente de código (como Antigravity) al generar, modificar o revisar código y documentación en el repositorio de **ASTRA**.

---

## 1. Alcance activo: Siguiente etapa `v0.2.0` (Superresolución Multiframe / Drizzle + Mapas de Confianza)

El primer release público **`v0.1.0`** (Planetaria/Lunar de principio a fin: lector `.SER` streaming con detección PIPP, calidad `float32` paralela, alineación Global y Multipunto por APs, apilado `float64`, balance de color con neutralización de pedestal, revelado Wavelets/RGB Align/Luna Mineral, exportación TIFF/PNG/FITS, `.provenance.json`, CLI, UI PySide6 responsiva y empaquetado Windows `.exe`) quedó cerrado y validado.

Trabajar **únicamente** en el alcance oficial de **`v0.2.0`**:

1. **Superresolución multiframe / Drizzle subpíxel** sobre el baseline multipunto validado en `astra_core`.
2. **Mapas de confianza / cobertura / incertidumbre** píxel a píxel derivados de datos físicos reales.
3. **Benchmarks comparativos** en `benchmarks/` validando ganancias reales de `v0.2.0` frente al baseline clásico `v0.1.0`.

### Fuera de alcance en `v0.2.0` (NO implementar todavía)
- Restauración neuronal experimental + AI Scientific Auditor (planificados para `v0.3.0+`).
- Módulos de Deep Sky, Solar o control de hardware (ASCOM/Alpaca/INDI).
- Servidores remotos, cuentas de usuario o dependencias de APIs externas obligatorias.

---

## 2. Arquitectura y stack tecnológico (v0.1)

- **Stack provisional:** Python + PySide6 (Qt), con diseño modular listo para migrar cuellos de botella críticos a C++/CUDA en fases posteriores.
- **Separación estricta motor–interfaz:**
  - `astra_core/` es motor científico puro. **Prohibido** importar `PySide6` o cualquier módulo de `astra_ui/` dentro de `astra_core/`.
  - `astra_ui/` solo consume funciones de `astra_core/`. Tanto **ASTRA Guided** como **ASTRA Laboratory** deben ejecutar exactamente el mismo motor.
- **Multiplataforma (Windows y Linux):**
  - Usar siempre `pathlib.Path` para rutas.
  - Evitar comandos de terminal, rutas o dependencias exclusivas de un solo sistema operativo.
- **Licencias:** No añadir librerías externas ni código de terceros sin verificar y mencionar su licencia (compatibilidad open source).

---

## 3. Integridad científica y rendimiento

- **Inmutabilidad de datos originales:** Jamás modificar, sobrescribir ni eliminar archivos `.SER`, `.FITS` o capturas originales del usuario. Toda salida es un archivo derivado.
- **Streaming y memoria:** El hardware objetivo principal tiene **16 GB de RAM y 8 GB de VRAM**. Todo procesamiento de vídeo o imagen grande debe operar por streaming o bloques (*tiling*), nunca cargando archivos `.SER` completos en memoria.
- **Trazabilidad obligatoria (*Scientific Provenance*):** Cada ejecución del pipeline debe poder exportar un JSON con:
  - Ruta/nombre y hash **SHA-256** del archivo original.
  - Nombre del algoritmo, versión de ASTRA y parámetros exactos utilizados.
  - Frames seleccionados/descartados y métricas básicas.
  - Marca de tiempo y entorno de ejecución.
- **Criterio de IA:** No proponer redes neuronales para tareas donde un método matemático clásico sea más preciso, rápido o interpretable.

---

## 4. Documentación obligatoria de versiones y mejoras

**Regla crítica:** Ninguna tarea se considera terminada si no está documentada.

- **Cada versión, cambio de versión, mejora o corrección** debe registrarse en `docs/CHANGELOG.md` indicando:
  - Fecha y número de versión (ej. `0.1.0-alpha.1`).
  - Qué cambió (añadido, mejorado, corregido).
  - Por qué se hizo.
  - Impacto medible en rendimiento o calidad (cuando aplique).
- **Cambios de arquitectura o decisiones de alcance:** Si una tarea implica una decisión nueva o cambia una anterior, debe proponerse la actualización correspondiente en `docs/DECISION_LOG.md` y `docs/ASTRA_MASTER_PLAN.md`.

---

## 5. Pruebas y flujo de trabajo del agente

- Trabajar en cambios pequeños, limpios y verificables.
- Toda función nueva en `astra_core/` debe incluir pruebas unitarias en `tests/` que verifiquen:
  - Reproducibilidad del resultado.
  - Integridad (confirmar que el archivo original permanece intacto).
- Antes de instalar dependencias pesadas o cambiar la estructura de carpetas, pedir confirmación explícita al usuario.