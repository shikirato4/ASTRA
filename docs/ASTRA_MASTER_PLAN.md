# ASTRA — Documento maestro del proyecto

> **Estado:** Documento vivo — versión 0.7  
> **Última actualización:** 28 de noviembre de 2026  
> **Propósito:** Conservar en un solo lugar la visión, acuerdos, decisiones preliminares, ideas, riesgos y líneas de investigación del proyecto ASTRA. Este documento debe actualizarse cada vez que se acuerde algo nuevo o cambie una decisión.

---

## 1. Visión general

**ASTRA** es el nombre provisional de una plataforma astronómica de escritorio, inicialmente open source, para Windows y Linux. Su objetivo es integrar en un ecosistema coherente la captura, organización, procesamiento, análisis e investigación de datos astronómicos.

La aplicación debe poder atender tanto a principiantes como a usuarios expertos:

- **ASTRA Guided:** experiencia sencilla y guiada, con explicaciones, recomendaciones y flujos de trabajo accesibles.
- **ASTRA Laboratory:** entorno avanzado con control detallado de parámetros, algoritmos, pipelines, métricas, modelos, scripts y herramientas científicas.

Ambos modos deben utilizar el mismo motor científico. No deben convertirse en dos aplicaciones independientes.

La ambición no es simplemente reunir botones de otros programas ni crear un clon de PixInsight. ASTRA debe resolver problemas reales de los flujos astronómicos actuales y aportar una experiencia unificada, verificable, extensible y científicamente responsable.

El nombre **ASTRA no es definitivo**. Antes de adoptarlo públicamente habrá que revisar marcas, nombres de proyectos existentes, dominios y posibles conflictos. Se identificó un proyecto llamado Astraios con un alcance cercano que merece una comparación específica.

## 2. Objetivo y alcance funcional

Desde su concepción, el alcance previsto contempla las principales áreas de la astronomía amateur y de investigación:

1. **Planetaria:** captura y procesamiento de vídeo, selección de frames, alineación, registro, apilado, wavelets, deconvolución y herramientas especializadas.
2. **Lunar:** mosaicos, registro, apilado, restauración, análisis de relieve y detalles superficiales.
3. **Solar:** captura y procesamiento solar, análisis de estructuras y eventos, con especial atención a la seguridad del flujo de observación y a la integridad de los datos.
4. **Cielo profundo (Deep Sky):** calibración, registro, integración, reducción de ruido, procesamiento, astrometría y análisis.
5. **Captura y control de equipo:** conexión con cámaras, telescopios, monturas y accesorios compatibles, automatización y adquisición.
6. **Investigación científica:** fotometría, curvas de luz, análisis temporal, detección de transitorios y anomalías, caracterización de sensores e instrumentos y herramientas de validación.
7. **Inteligencia artificial:** asistencia, visión artificial, restauración experimental y análisis científico, siempre con evaluación objetiva y controles de integridad.

El alcance final de cada módulo se definirá mediante investigación, prototipos y pruebas. La visión completa no significa que todas las funciones deban implementarse al mismo tiempo.

## 3. Decisiones y acuerdos actuales

Las siguientes decisiones reflejan lo acordado hasta ahora. Algunas son decisiones de dirección y otras son elecciones preliminares que todavía requieren validación técnica.

| Tema | Acuerdo actual | Estado |
|---|---|---|
| Plataformas | Windows y Linux | Dirección acordada |
| Alcance astronómico | Planetaria, Luna, Sol, cielo profundo y herramientas de investigación | Dirección acordada |
| Licencia/modelo inicial | Open source primero | Acordado como estrategia inicial |
| Experiencia de usuario | Modo sencillo/guiado y modo laboratorio/avanzado | Acordado |
| IA | Ecosistema híbrido de modelos especializados y asistentes; no depender de una sola IA | Dirección acordada |
| Entrenamiento | Entrenar o ajustar modelos propios cuando exista una ventaja medible; comparar alternativas rigurosamente | Acordado |
| Proveedores | Soportar opciones locales y proveedores externos opcionales, evitando dependencia de uno solo | Dirección acordada |
| Validación | Benchmarking y pruebas intensivas contra métodos clásicos, modelos y resultados de referencia | Acordado |
| Integridad científica | Preservar originales, registrar transformaciones y hacer explícitas las operaciones asistidas por IA | Principio acordado |
| Arquitectura | Modular, extensible y con sistema de plugins | Dirección preliminar |
| Nombre | ASTRA | Provisional, pendiente de investigación |
| Tecnologías concretas (v0.1) | Python 3.10+ + NumPy + PySide6 + tifffile (+ astropy opcional para FITS), con `astra_core` desacoplado de `astra_ui` | Validado en Prototipo Vertical v0.1 (`0.1.0`); migración de cuellos de botella a C++/CUDA prevista para v0.2+ |
| Primer Release Público (`v0.1.0`) | Flujo Planetaria/Lunar completo: `.SER` streaming + detección PIPP, calidad `float32` paralela, alineación Global y Multipunto (APs), apilado `float64`, balance neutro con pedestal, revelado Wavelets/RGB Align/Luna Mineral, TIFF/PNG/FITS, `.provenance.json`, CLI, UI PySide6 responsiva y empaquetado `ASTRA-0.1.0-win64.exe` | **Cerrado y validado mediante pruebas (`v0.1.0`)** |
| Siguiente etapa (`v0.2.0`) | Superresolución multiframe / Drizzle subpíxel + Mapas de confianza / incertidumbre sobre baseline multipunto validado | **Siguiente etapa planificada** |

### Principios que deben guiar las decisiones

- No comprar hardware o servicios si existe una alternativa gratuita o de bajo costo razonable.
- No añadir IA por moda: cada uso debe justificar su valor frente a métodos clásicos.
- No sacrificar fidelidad científica para producir imágenes visualmente atractivas.
- No alterar ni sobrescribir los datos originales.
- Mantener la aplicación útil sin conexión y sin servicios de IA externos siempre que sea posible.
- Evitar dependencia de un único proveedor, modelo, formato o sistema operativo.
- Priorizar una arquitectura que pueda crecer sin tener que reescribir todo el proyecto.
- Medir el rendimiento, la calidad y los límites en lugar de hacer afirmaciones sin pruebas.
- No confundir una función experimental con una herramienta científicamente validada.

## 4. Problema que ASTRA quiere resolver

El flujo astronómico suele estar dividido entre programas especializados. Entre las herramientas y proyectos que se deben estudiar están:

- AutoStakkert!
- RegiStax
- PIPP
- AstroSurface
- Siril
- PixInsight
- SharpCap
- N.I.N.A.
- WinJUPOS
- Astraios

El usuario quiere investigar sus errores, limitaciones, fricciones, funciones ausentes y solicitudes recurrentes de la comunidad. ASTRA debe aprender de lo que estas herramientas hacen bien, evitar repetir sus problemas y mejorar la continuidad entre etapas del flujo de trabajo.

No se ha completado todavía una auditoría exhaustiva de cada programa. Las observaciones existentes son hipótesis y puntos de partida, no conclusiones definitivas.

### Observaciones preliminares de la competencia

- **AutoStakkert!:** herramienta especializada en lucky imaging y procesamiento planetario.
- **RegiStax:** conocido por su procesamiento de wavelets y flujo planetario.
- **PIPP:** útil en preparación y preprocesamiento de vídeos e imágenes planetarias.
- **AstroSurface:** ofrece un conjunto de herramientas de procesamiento astronómico.
- **Siril:** solución open source para calibración, registro, apilado y procesamiento, con herramientas científicas.
- **PixInsight:** ecosistema avanzado y amplio para procesamiento de imágenes astronómicas.
- **SharpCap:** combina captura, herramientas planetarias, lunares, solares y de cielo profundo, análisis de seeing, histogramas, estabilización y live stacking.
- **N.I.N.A.:** orientado a captura automatizada, secuencias y control de equipos.
- **WinJUPOS:** herramienta relevante para mediciones y procesamiento relacionado con planetas y rotación.
- **Astraios:** proyecto alpha con una visión cercana a una plataforma amplia; debe estudiarse con especial atención para identificar solapamientos, diferencias y oportunidades reales.

### Método de auditoría competitiva

Para cada herramienta se debe registrar:

1. Funciones principales y casos de uso.
2. Sistemas operativos y equipos compatibles.
3. Formatos de entrada y salida.
4. Experiencia de usuario y curva de aprendizaje.
5. Rendimiento en datasets comparables.
6. Errores reproducibles y limitaciones conocidas.
7. Solicitudes de funciones y problemas recurrentes de usuarios.
8. Calidad de documentación y soporte.
9. Frecuencia de mantenimiento y actividad del proyecto.
10. Licencia, dependencias y restricciones de redistribución.
11. Qué conviene aprender, integrar mediante interfaces legales o implementar de forma independiente.
12. Qué oportunidad concreta tendría ASTRA para mejorar el flujo.

Cada hallazgo debe incluir fuente, fecha, versión del programa, pasos para reproducirlo cuando sea posible y nivel de confianza. No se deben llamar “bugs” a preferencias personales ni asumir que una limitación sigue presente en versiones recientes sin comprobarlo.

## 5. Diferenciación y propuesta de valor

ASTRA no debe competir únicamente por cantidad de herramientas. La diferenciación debe construirse alrededor de:

1. **Flujo de trabajo unificado:** continuidad desde captura hasta análisis, evitando exportaciones y conversiones innecesarias.
2. **Dos niveles de experiencia:** accesible para principiantes y profundo para expertos.
3. **Ciencia verificable:** procedencia de los datos, historial, parámetros, versiones y reproducibilidad.
4. **IA auditable:** recomendaciones explicables, acciones controladas y posibilidad de comparar el resultado con métodos no basados en IA.
5. **Benchmarking objetivo:** comparación de algoritmos y modelos sobre los mismos datos.
6. **Arquitectura modular:** módulos independientes y extensiones comunitarias.
7. **Interoperabilidad:** formatos y herramientas de captura existentes, con respeto a sus licencias.
8. **Procesamiento local:** priorizar privacidad, funcionamiento offline y control del usuario.

## 6. Ideas de innovación que se deben investigar

Estas ideas son oportunidades de investigación, no afirmaciones de que ASTRA sería el primero o el único en ofrecerlas. Antes de presentarlas como innovaciones exclusivas, hay que buscar antecedentes y competidores.

### 6.1 Universal Astronomy Workflow
Identificar el tipo de observación y los datos importados; proponer un pipeline adecuado según objetivo, instrumento, calidad de captura y experiencia del usuario. Permitir editar y entender cada paso.

### 6.2 Scientific Provenance Engine
Registrar:
- Archivos originales y sus hashes.
- Metadatos de captura e instrumento.
- Frames seleccionados y descartados, cuando corresponda.
- Algoritmos, parámetros y versiones.
- Modelos y pesos de IA utilizados.
- Transformaciones y orden de operaciones.
- Métricas, advertencias e incertidumbre.
- Historial reproducible y exportable.

### 6.3 AI Scientific Auditor
Analizar resultados para advertir sobre:
- Clipping y saturación.
- Ringing y halos.
- Artefactos de alineación o apilado.
- Estructuras posiblemente eliminadas o inventadas.
- Exceso de reducción de ruido o sharpening.
- Uso de restauración neuronal que pueda alterar la interpretación científica.

### 6.4 Multi-Algorithm Competition
Ejecutar algoritmos clásicos, modelos de IA y métodos híbridos sobre los mismos datos, con parámetros documentados y comparación visual y cuantitativa.

### 6.5 Atmospheric Reconstruction Lab
Investigar métodos para caracterizar la turbulencia atmosférica y restaurar información a partir de secuencias multiframe.

### 6.6 Cross-Session Observatory
Comparar observaciones de distintas noches, instrumentos y condiciones, controlando diferencias de escala, orientación, calibración y calidad.

### 6.7 Data Recovery & Rescue
Investigar recuperación de archivos SER/FITS y capturas dañadas o incompletas. La herramienta debe indicar qué pudo recuperar y qué información se perdió; nunca prometer recuperación total.

### 6.8 Otras líneas de investigación
- Astronomy Plugin Exchange.
- Optical System Analyzer.
- Sensor Characterization.
- Adaptive Alignment Points.
- Planetary Rotation Lab.
- Solar Event Analyzer.
- Lunar Terrain Lab.
- Smart Mosaic Planner.
- Spectral Analysis.
- Transient Watch.
- Observation Planner.
- Telescope Calibration Lab.
- Uncertainty Explorer.
- Data Compression Lab.
- Collaborative Observatory.


### 6.9 Image Scaling & Super-Resolution

Se incorpora oficialmente al alcance de ASTRA una línea de trabajo para reescalado y superresolución de imágenes. No debe tratarse únicamente como un botón para aumentar dimensiones: será un conjunto de métodos comparables, con trazabilidad y advertencias sobre la información realmente recuperable.

**Métodos previstos:**

1. **Interpolación clásica:** Nearest Neighbor, Bilinear, Bicubic y Lanczos. Aumentan las dimensiones mediante interpolación; no deben presentarse como recuperación de resolución óptica.
2. **Superresolución multiframe:** investigar la reconstrucción a partir de múltiples frames con desplazamientos subpíxel y variaciones de captura. Es una línea prioritaria para planetaria y lunar, sujeta a validación y a los límites impuestos por óptica, muestreo, seeing y calidad de los datos.
3. **Superresolución neuronal:** modelos especializados para restauración y reconstrucción. Se mantendrá como experimental hasta demostrar su comportamiento con datos de referencia y controles contra estructuras inventadas.

**Línea de investigación: Adaptive Super-Resolution**

Investigar un sistema que analice la calidad local de la imagen y seleccione o combine métodos según la información disponible. Podría estimar ruido, enfoque, turbulencia, saturación y confianza por región. La viabilidad y ventaja frente a métodos uniformes deberán demostrarse mediante benchmarks.

**Requisitos de integridad:**

- Conservar siempre el original sin modificaciones.
- Guardar el resultado como una salida derivada y documentar método, factor, parámetros y versiones.
- Registrar el modelo y los pesos cuando se utilice IA.
- Ofrecer comparación entre métodos sobre los mismos datos.
- Incorporar mapas de confianza o incertidumbre cuando el método permita estimarlos de forma defendible.
- Diferenciar claramente interpolación, reconstrucción multiframe y generación neuronal.
- No afirmar que el aumento de dimensiones equivale a un aumento de resolución óptica o de información observada.
- Advertir que la IA puede producir detalles plausibles que no estén respaldados por la observación.

**Prioridad preliminar:**

| Función | Prioridad inicial | Estado |
|---|---|---|
| Interpolación clásica | Alta | Prevista |
| Superresolución multiframe | Muy alta | Investigación prioritaria |
| Superresolución neuronal | Alta | Experimental |
| Mapas de confianza/incertidumbre | Muy alta | Investigación y validación |
| Comparación entre métodos | Muy alta | Requisito del benchmark |


## 7. Arquitectura funcional preliminar

La arquitectura se plantea por módulos. Los nombres son de trabajo y pueden cambiar.

- **ASTRA Core:** gestión de datos, proyectos, memoria, metadatos, operaciones y motor común.
- **ASTRA Capture:** adquisición de imágenes y vídeos, secuencias y control de equipo.
- **ASTRA Planetary:** flujo de procesamiento planetario.
- **ASTRA Lunar:** procesamiento lunar, mosaicos y análisis.
- **ASTRA Solar:** captura, procesamiento y análisis solar.
- **ASTRA Deep Sky:** calibración, registro, integración y procesamiento de cielo profundo.
- **ASTRA Intelligence:** asistente que interpreta solicitudes y propone operaciones.
- **ASTRA Vision:** visión artificial para detectar objetos, regiones, calidad y artefactos.
- **ASTRA Restoration:** restauración y mejora experimental de imágenes.
- **ASTRA Science:** análisis cuantitativo y herramientas de investigación.
- **ASTRA Benchmark:** evaluación comparativa de algoritmos y modelos.
- **ASTRA Extensions:** API y sistema de plugins.

El motor común debe gestionar ejecución CPU/GPU, memoria, procesamiento por bloques, colas de trabajo, cancelación, errores y trazabilidad.

### Tecnologías por evaluar, no seleccionadas todavía

- C++ para motores de alto rendimiento.
- CUDA cuando exista soporte y ventaja en GPU NVIDIA, con alternativa CPU.
- Python para investigación, prototipos y ecosistema de IA.
- Qt/QML como posible opción de interfaz multiplataforma.
- API o bindings entre interfaz, motor y módulos de IA.
- ASCOM/Alpaca en Windows e INDI en Linux, evaluando compatibilidad y alcance real.
- Formatos a considerar: SER, FITS, XISF, TIFF y RAW, además de formatos de vídeo e imagen pertinentes.

No se debe cerrar la selección tecnológica hasta realizar una comparación de requisitos, licencias, rendimiento, mantenimiento y experiencia de desarrollo. Tampoco se debe asumir que una biblioteca o programa puede integrarse sin revisar su licencia.

## 8. Arquitectura de inteligencia artificial

La IA debe ser un ecosistema de componentes especializados, no un único chatbot que intente hacerlo todo.

### 8.1 ASTRA Vision
Visión artificial para tareas como:
- Detección de estrellas y objetos.
- Detección de regiones planetarias.
- Evaluación de calidad de frames.
- Identificación de saturación, defectos y artefactos.
- Segmentación de estructuras lunares, solares y de cielo profundo.
- Estimación de seeing y calidad de observación.

### 8.2 ASTRA Intelligence — Edición y postprocesado asistido por parámetros (cero alucinaciones)
Asistente que:
- Comprenda instrucciones en lenguaje natural.
- Explique métodos y parámetros.
- Recomiende pipelines.
- Cambie parámetros mediante operaciones estructuradas y seguras.
- Compare resultados y explique diferencias.
- Consulte documentación y manuales.
- Ayude a diseñar experimentos reproducibles.

**Regla vinculante de edición asistida por IA (acordado):**
- Durante el revelado y postprocesado estándar, **la IA nunca altera píxeles como caja negra**.
- En su lugar, analiza métricas reales calculadas por el motor (histograma, MAD de ruido, clipping de altas luces, diagnósticos de APs) y **propone o ajusta únicamente parámetros deterministas** de `astra_core/planetary/develop.py` (exposición, curvas/protección de altas luces, balance RGB, Wavelets *À Trous*, Luna Mineral, RGB Align).
- Toda sugerencia es **100% reversible**, visible directamente en los controles de la UI, explicable en lenguaje claro para el usuario y registrada en `.provenance.json`, con soporte prioritario para **ejecución local (Ollama / ONNX)** sin enviar capturas a servidores externos.

### 8.3 ASTRA Restoration — Mejora de resolución y calidad en dos niveles obligatorios
Línea de investigación para:
- Denoising.
- Corrección de defectos.
- Restauración multiframe.
- Superresolución experimental.
- Corrección de artefactos.

La mejora de resolución y calidad en ASTRA queda blindada en **dos niveles estrictamente separados**:

1. **Nivel 1 — Física real (`v0.2.0`):** Superresolución multiframe / **Drizzle subpíxel** + **Mapas de confianza / cobertura píxel a píxel** derivados exclusivamente de los datos observacionales reales.
2. **Nivel 2 — Restauración neuronal auditable (`v0.3.0+`):** Deconvolución, reducción de ruido o superresolución experimental entrenada con física óptica (PSF y ruido reales) corriendo en **GPU local**, bajo las siguientes salvaguardas obligatorias:
   - Siempre etiquetada explícitamente como **experimental** en la UI y en `.provenance.json` (incluyendo arquitectura, versión y hash de pesos).
   - Validada cuantitativamente en `benchmarks/` frente a los baselines físicos (Drizzle y Wavelets *À Trous*).
   - Acompañada obligatoriamente de un **AI Scientific Auditor** que calcule y muestre un **mapa de residuales** (`|IA - apilado físico|`) para detectar halos, sobre-enfoque o detalles inventados.

Toda función de restauración neuronal debe probarse contra referencias conocidas y métodos clásicos. Debe etiquetarse claramente como visual, experimental o científicamente validada, según corresponda.

### 8.4 ASTRA Science
Modelos y herramientas para:
- Detección de transitorios.
- Clasificación de estrellas y objetos.
- Curvas de luz.
- Series temporales.
- Detección de anomalías.
- Priorización de candidatos para revisión humana.

### 8.5 Regla de selección de IA
No usar redes neuronales para tareas en las que los métodos matemáticos tradicionales sean más precisos, rápidos, interpretables o robustos. Registro geométrico, calibración, fotometría y otros procesos deben compararse con métodos clásicos antes de incorporar IA.

## 9. Laboratorio de benchmarking y entrenamiento

Se acordó entrenar y probar modelos con rigor, comparar distintas IAs y métodos y evitar conclusiones basadas en ejemplos seleccionados.

### Protocolo experimental

1. Definir la tarea y la hipótesis.
2. Construir un baseline clásico.
3. Elegir datasets documentados y con permisos de uso.
4. Crear datos sintéticos con verdad de referencia cuando sea posible.
5. Separar train, validation y test evitando fuga de datos.
6. Cuando corresponda, separar por noches, instrumentos, cámaras u objetos para medir generalización.
7. Registrar modelo, pesos, código, parámetros, versiones y hardware.
8. Comparar calidad, fidelidad, velocidad y memoria.
9. Inspeccionar artefactos y conservación de estructuras.
10. Documentar fallos y límites, no solo los mejores resultados.
11. Repetir experimentos y publicar metodología y resultados.

### Métricas posibles

- PSNR.
- SSIM.
- LPIPS.
- Error frente a una referencia conocida.
- Conservación estructural y de fuentes.
- Tasa de artefactos.
- Calidad de detección y clasificación.
- Tiempo de procesamiento.
- Uso de memoria RAM y VRAM.
- Generalización entre instrumentos y condiciones.

Ninguna métrica aislada demuestra fidelidad científica. Se necesita evaluación visual experta y, para tareas cuantitativas, validación sobre magnitudes científicas conocidas.

### Herramientas de experimentación
MLflow es una opción para registrar experimentos, parámetros, métricas y artefactos: https://mlflow.org/. Debe compararse con otras alternativas antes de adoptarla definitivamente.

## 10. Infraestructura y estrategia de cómputo

La estrategia inicial debe minimizar costos y aprovechar los recursos disponibles, sin diseñar el sistema alrededor de servicios gratuitos que pueden cambiar sus límites.

### Recursos conocidos del proyecto
- PC principal: ASUS ROG Strix G16 G614PP-RV006W.
- CPU: AMD Ryzen 9 8940HX.
- GPU: NVIDIA RTX 5070 Laptop, 8 GB de VRAM.
- RAM: 16 GB actualmente; se contempla ampliación a 32 o 64 GB.
- Almacenamiento: SSD NVMe de 1 TB.
- Entornos: Windows y Ubuntu.
- Herramientas y servicios mencionados: Google AI Pro/Colab Pro, Antigravity y crédito limitado en OpenRouter. La disponibilidad y los límites de cada servicio deben verificarse al momento de usarlos.

### Uso recomendado de recursos
- PC local: desarrollo, pruebas, inferencia local, modelos pequeños/medianos y fine-tuning ligero.
- Colab/Kaggle: experimentos y entrenamientos por sesiones, sujetos a cuotas y disponibilidad.
- Hugging Face Spaces: demos o servicios ligeros; no asumir GPU gratuita permanente.
- Servicios externos: opcionales, intercambiables y con costos transparentes.

No montar un servidor 24/7 al principio. No depender de que un runtime gratuito esté disponible en un momento específico. La aplicación debe seguir siendo útil sin IA remota.

### Arquitectura de proveedores
Diseñar adaptadores intercambiables para:
1. Modelos locales.
2. Proveedores de API externos.
3. Modelos propios de ASTRA ejecutados localmente.
4. Modelos propios alojados en infraestructura elegida por el usuario.

Las claves API deben permanecer bajo control del usuario. Ninguna imagen o dato observacional debe enviarse a un servicio externo sin consentimiento explícito y comprensible.

## 11. Seguridad y control de las acciones de IA

La IA no debe ejecutar código arbitrario ni modificar libremente los componentes internos.

Flujo previsto:
1. El usuario expresa una intención.
2. ASTRA Intelligence la traduce a una operación estructurada y tipada.
3. El motor valida parámetros, tipos, rangos y compatibilidad.
4. La interfaz presenta una vista previa y explica el cambio.
5. El usuario confirma cuando la operación pueda afectar el resultado.
6. La operación se ejecuta de forma reversible y queda registrada.
7. El usuario puede comparar y deshacer.

La IA debe explicar qué cambió, por qué lo recomienda y qué riesgos o incertidumbres existen.

## 12. Experiencia de usuario

### ASTRA Guided
- Importación y detección asistida del tipo de datos.
- Flujos guiados por objetivo.
- Explicación de cada etapa.
- Presets documentados.
- Recomendaciones que el usuario puede aceptar o modificar.
- Comparación antes/después.
- Advertencias de calidad y fidelidad.

### ASTRA Laboratory
- Acceso a parámetros completos.
- Selección y comparación de algoritmos.
- Editor de pipelines.
- Métricas y visualización de resultados.
- Gestión de modelos y experimentos.
- Scripts y plugins con permisos claros.
- Herramientas de diagnóstico e investigación.

La dirección visual preliminar es una interfaz oscura, moderna, profesional y clara, sin sacrificar legibilidad ni accesibilidad.

## 13. Open source y sostenibilidad

La estrategia inicial es open source. La licencia del núcleo no se ha decidido.

Se deben estudiar con asesoría y revisión técnica las implicaciones de:
- GPL-3.0.
- MPL-2.0.
- LGPL.
- Licencias de dependencias, plugins, modelos, pesos y datasets.

No se debe asumir que el software open source puede incorporar o redistribuir cualquier ejecutable, biblioteca, modelo o dataset. En particular, hay que revisar las condiciones de AutoStakkert!, AstroSurface y cualquier herramienta que se considere integrar. La opción segura puede ser interoperar mediante formatos o protocolos, o implementar algoritmos propios, en lugar de redistribuir componentes ajenos.

### Posible sostenibilidad futura
Sin bloquear funciones científicas esenciales:
- Soporte profesional.
- Servicios cloud opcionales.
- Colaboración y almacenamiento opcionales.
- Formación y documentación avanzada.
- Integración personalizada para observatorios o instituciones.
- Desarrollo patrocinado.

Estas son posibilidades futuras, no un modelo comercial decidido.

## 14. Riesgos y mitigaciones

| Riesgo | Consecuencia | Mitigación inicial |
|---|---|---|
| Alcance excesivo | Proyecto inabarcable y lento | Modularizar, priorizar y validar prototipos |
| Vídeos SER/FITS grandes | Consumo elevado de RAM/VRAM | Procesamiento por bloques, streaming y límites configurables |
| Diferencias Windows/Linux | Fallos de drivers e instalación | CI/CD en ambos sistemas y capa de compatibilidad |
| Muchos equipos astronómicos | Soporte difícil de mantener | Matriz de compatibilidad y protocolos estándar |
| IA inventa o elimina detalles | Resultados científicamente engañosos | Ground truth, auditoría, advertencias y comparación con métodos clásicos |
| Dependencia de proveedores | Costos, cambios de API o pérdida de servicio | Adaptadores y modo local |
| Licencias incompatibles | Riesgo legal y obligación de publicar código | Auditoría de licencias antes de integrar |
| Usuarios acostumbrados a otras apps | Adopción lenta | Interoperabilidad, importación/exportación y ventajas medibles |
| Mercado especializado | Difícil sostenibilidad | Comunidad, alianzas y servicios opcionales |
| Falta de datasets adecuados | Modelos poco generalizables | Datos sintéticos, colaboraciones y datasets bien documentados |

## 15. Validación científica e integridad de datos

Principios obligatorios:
- Conservar el archivo original de forma inalterada.
- Registrar las operaciones aplicadas y sus parámetros.
- Diferenciar datos observados, datos calibrados, resultados procesados y resultados generados/restaurados por IA.
- No presentar una imagen generada o reconstruida como observación directa.
- Mantener metadatos y unidades.
- Registrar incertidumbres cuando sean relevantes.
- Facilitar reproducibilidad.
- Permitir comparar con un baseline no neuronal.
- Documentar limitaciones y casos de fallo.

ASTRA debe ayudar a producir resultados interpretables, no solo imágenes más llamativas.

## 16. Documentación del proyecto

Se propone mantener estos documentos vivos:

1. `ASTRA_MASTER_PLAN.md` — visión, objetivos, acuerdos, alcance y decisiones (**activo, v0.7**).
2. `COMPETITIVE_ANALYSIS.md` — auditoría de programas, bugs, limitaciones, solicitudes y oportunidades (**creado, v0.1**: fichas verificadas de PIPP v2.5.9 y AutoStakkert! 4.0.13).
3. `CHANGELOG.md` — registro cronológico obligatorio de versiones, cambios, motivos e impacto (**activo, hasta `0.1.0`**).
4. `TECHNICAL_ARCHITECTURE.md` — arquitectura, tecnologías, formatos, motores y compatibilidad (*pendiente*).
5. `AI_RESEARCH_ROADMAP.md` — modelos, datasets, entrenamiento, evaluación y experimentos (*pendiente*).
6. `ASTRA_SCIENTIFIC_VALIDATION.md` — integridad, fidelidad, validación, incertidumbre y reproducibilidad (*pendiente*).
7. `DECISION_LOG.md` — historial cronológico de decisiones, motivos y cambios (*pendiente*).

### Resumen de resultados medidos en Prototipo Vertical v0.1 (`0.1.0`)

- **Benchmark sintético reproducible (200 frames, 640×480, 16-bit mono, 117.19 MiB, `keep=25%`):**
  - Tiempo total: **2.281 s** (**87.66 fps**) | Pico RAM Python (`tracemalloc`): **27.73 MiB** (0.24× el archivo).
  - PSNR vs. *ground truth*: `35.05 dB` → **`51.97 dB`** (`+16.92 dB`) | Ruido de fondo: `1150.65` → **`162.79` ADU** (`7.07×`, `+16.99 dB SNR`, límite teórico $\sqrt{50}$) | Error `(dy, dx)`: `MAE = 0.000 px`.
- **Benchmark real vs. AutoStakkert! 4.0.13 (`aqui (2)_pipp.ser`, 6096×4051 px, 16-bit BGR, 7 frames, 989.14 MiB, `keep=40%`):**
  - ASTRA `0.1.0` detectó y corrigió automáticamente el bug de bandera `LittleEndian=0` de PIPP v2.5.9 (`<u2`=86.7 ADU vs `>u2`=18,402.6 ADU) y normalizó `BGR → RGB` con trazabilidad completa en `.provenance.json`.
  - Coincidencia exacta con AutoStakkert! 4.0.13 en los dos mejores frames (`#3` y `#5`), rango dinámico equivalente (`0.14093` vs `0.14080`), ruido de fondo robusto MAD equivalente (`1.518e-04` vs `1.490e-04`) y `0.000%` de clipping negro frente a `0.074%` en AutoStakkert! (`expand=True`).
  - Cuellos de botella identificados para v0.2: tiempo (22.94 s vs ~10.1 s en 32 hilos nativos), pico de RAM Python en frames >20 MP (3,156 MiB por FFT completa en `float64`) y ausencia todavía de alineación subpíxel/multipunto (APs). Detalle completo en `docs/COMPETITIVE_ANALYSIS.md`.

Este documento maestro debe enlazar o resumir los documentos especializados a medida que se creen.

## 17. Próximos pasos recomendados

El siguiente trabajo debe ser investigación y definición, no comenzar a programar a ciegas.

1. Crear la matriz de auditoría competitiva.
2. Investigar a fondo cada programa y, especialmente, Astraios.
3. Recopilar errores reproducibles, limitaciones y peticiones reales de usuarios.
4. Verificar licencias y posibilidades legales de interoperabilidad.
5. Definir casos de uso representativos para planetaria, Luna, Sol y cielo profundo.
6. Diseñar datasets y benchmarks iniciales.
7. Comparar stacks tecnológicos para Windows/Linux.
8. Crear un prototipo vertical pequeño que demuestre un flujo real de extremo a extremo.
9. Medir rendimiento en el hardware disponible.
10. Actualizar este documento con resultados y decisiones justificadas.

## 18. Registro de decisiones y cambios

| Fecha | Decisión / cambio | Estado |
|---|---|---|
| 2026-11-28 | Consolidar la visión de ASTRA como plataforma astronómica integral para Windows y Linux | Acordado |
| 2026-11-28 | Alcance previsto: planetaria, lunar, solar, deep sky e investigación científica | Acordado como visión |
| 2026-11-28 | Estrategia inicial open source | Acordado |
| 2026-11-28 | Dos modos: Guided y Laboratory, sobre un mismo motor | Acordado |
| 2026-11-28 | IA híbrida, especializada, evaluable y no generativa por defecto | Dirección acordada |
| 2026-11-28 | Realizar pruebas intensivas y benchmarking contra métodos clásicos y modelos alternativos | Acordado |
| 2026-11-28 | Mantener la documentación del proyecto en archivos Markdown actualizados continuamente | Acordado |

| 2026-11-28 | Incorporar Image Scaling & Super-Resolution: interpolación, superresolución multiframe y neuronal experimental, con trazabilidad y controles de fidelidad | Acordado como línea de trabajo |
| 2026-11-28 | Cierre del Prototipo Vertical v0.1 (`v0.1.0`): motor `astra_core` streaming + CLI `astra` + UI PySide6 `astra-ui` (Guided y Laboratory) + procedencia JSON SHA-256 + benchmarks sintético y real contra AutoStakkert! 4.0.13 y PIPP v2.5.9 (`docs/COMPETITIVE_ANALYSIS.md`) | Validado mediante pruebas |
| 2026-11-28 | Acordar hoja de ruta Fase 2 (`v0.2.0`: optimización `float32`/CPU, ROI interior en benchmarks, alineación multipunto APs y balance de canales opcional en UI) y Fase 3 (`v0.3.0`: Drizzle / superresolución multiframe + mapas de confianza) | Acordado |
| 2026-11-28 | Consolidar todos los hitos locales en el primer release público oficial **`v0.1.0`** (con empaquetado reproducible `ASTRA-0.1.0-win64.exe` + `SHA256SUMS.txt`), fijando Drizzle + mapas de confianza como **`v0.2.0`** y restauración neuronal auditable como **`v0.3.0+`** | Validado mediante pruebas |
| 2026-11-28 | Blindar arquitectura de IA en dos ejes: (1) ASTRA Intelligence actúa solo por parámetros deterministas de `develop.py` (cero edición caja negra de píxeles, reversible, trazable en `.provenance.json`, ejecución local prioritaria Ollama/ONNX); (2) Mejora de resolución en dos niveles: Nivel 1 físico (`v0.3.0` Drizzle + mapas de confianza) y Nivel 2 neuronal auditable (`v0.4.0+` GPU local experimental con validación en `benchmarks/` y mapa de residuales `\|IA - apilado físico\|` en AI Scientific Auditor) | Acordado |

---

## 19. Regla de mantenimiento de este documento

Cada vez que se avance en ASTRA:

- Añadir los acuerdos nuevos en la sección correspondiente.
- Registrar decisiones importantes en el historial con fecha.
- Marcar claramente si algo está **acordado**, **provisional**, **en investigación**, **descartado** o **validado mediante pruebas**.
- No borrar decisiones antiguas sin dejar constancia del cambio y su motivo.
- Distinguir siempre hechos comprobados de hipótesis e ideas.
- Actualizar los documentos especializados cuando el tema lo requiera.
- Si una conversación produce una decisión importante, incorporarla al `.md` antes de dar por cerrado ese avance.

**Regla principal: ningún acuerdo importante de ASTRA debe depender únicamente de que alguien recuerde una conversación.**
