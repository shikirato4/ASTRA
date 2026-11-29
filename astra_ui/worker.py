"""Worker asíncrono en ``QThread`` para ejecutar ``astra_core`` sin bloquear la UI."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QThread, Signal

from astra_core.io.ser import EndianMode, SerColorId, SerReader
from astra_core.planetary.color import ColorBalanceMode
from astra_core.planetary.drizzle import DEFAULT_DRIZZLE_PIXFRAC
from astra_core.planetary.quality import PipelineCancelledError
from astra_core.planetary.stack import (
    AlignmentMode,
    PlanetaryPipelineResult,
    run_planetary_pipeline,
)


@dataclass(frozen=True, slots=True)
class PipelineJobConfig:
    """Parámetros de ejecución compartidos entre ASTRA Guided y ASTRA Laboratory."""

    ser_path: Path
    output_path: Path
    keep_percent: float
    output_format: str
    quality_method: str
    bit_depth: int
    endian_mode: EndianMode = "auto"
    alignment_mode: AlignmentMode = "global"
    ap_size: int = 128
    ap_overlap: float = 0.5
    color_balance: ColorBalanceMode = "none"
    color_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    drizzle_scale: float = 1.0
    drizzle_pixfrac: float = DEFAULT_DRIZZLE_PIXFRAC
    drizzle_fill_holes: bool = False


@dataclass(frozen=True, slots=True)
class PipelineOutcome:
    """Resultado completo devuelto por el worker a la interfaz gráfica."""

    result: PlanetaryPipelineResult
    reference_frame: np.ndarray
    color_id: SerColorId


class PipelineWorker(QThread):
    """Ejecuta ``run_planetary_pipeline`` en segundo plano con progreso y cancelación."""

    progress = Signal(str, int, int, str)
    finished_ok = Signal(object)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(self, config: PipelineJobConfig, parent=None) -> None:
        super().__init__(parent)
        self._config = config
        self._cancel_event = threading.Event()

    @property
    def config(self) -> PipelineJobConfig:
        return self._config

    def request_cancel(self) -> None:
        """Solicita cancelación cooperativa limpia del pipeline en ejecución."""
        self._cancel_event.set()

    def _is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _on_progress(self, stage: str, current: int, total: int, message: str) -> None:
        self.progress.emit(stage, current, total, message)

    def run(self) -> None:
        try:
            result = run_planetary_pipeline(
                ser_path=self._config.ser_path,
                output_path=self._config.output_path,
                keep_percent=self._config.keep_percent,
                output_format=self._config.output_format,
                quality_method=self._config.quality_method,
                bit_depth=self._config.bit_depth,
                endian_mode=self._config.endian_mode,
                alignment_mode=self._config.alignment_mode,
                ap_size=self._config.ap_size,
                ap_overlap=self._config.ap_overlap,
                color_balance=self._config.color_balance,
                color_gains=self._config.color_gains,
                drizzle_scale=self._config.drizzle_scale,
                drizzle_pixfrac=self._config.drizzle_pixfrac,
                drizzle_fill_holes=self._config.drizzle_fill_holes,
                progress_callback=self._on_progress,
                cancel_check=self._is_cancelled,
            )

            # Leer únicamente el frame de referencia con la misma política de endianness
            with SerReader(
                self._config.ser_path,
                endian_mode=self._config.endian_mode,
            ) as reader:
                color_id = reader.header.color_id
                reference_frame = reader.get_frame(result.selection.reference_index)

            self.finished_ok.emit(
                PipelineOutcome(
                    result=result,
                    reference_frame=reference_frame,
                    color_id=color_id,
                )
            )
        except PipelineCancelledError as exc:
            self.cancelled.emit(str(exc))
        except Exception as exc:  # pragma: no cover - protección de hilo UI
            self.failed.emit(str(exc))
