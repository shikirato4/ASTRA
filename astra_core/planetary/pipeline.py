"""Punto de entrada unificado del pipeline Planetaria/Lunar.

Reexporta ``run_planetary_pipeline`` y ``PlanetaryPipelineResult`` definidos en
``astra_core.planetary.stack`` para ofrecer una interfaz estable bajo ambos
módulos sin romper la compatibilidad hacia atrás con v0.1.0.
"""

from astra_core.planetary.stack import (
    SUPPORTED_OUTPUT_FORMATS,
    VALID_ALIGNMENT_MODES,
    AlignmentMode,
    PlanetaryPipelineResult,
    StreamingMeanStacker,
    run_planetary_pipeline,
)

__all__ = [
    "AlignmentMode",
    "PlanetaryPipelineResult",
    "SUPPORTED_OUTPUT_FORMATS",
    "StreamingMeanStacker",
    "VALID_ALIGNMENT_MODES",
    "run_planetary_pipeline",
]
