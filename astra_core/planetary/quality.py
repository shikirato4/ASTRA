"""Evaluación clásica de calidad de frames en streaming (optimizada en ``float32``).

Implementa métricas deterministas de nitidez en NumPy puro sin retener frames
en memoria, con paralelización CPU opcional mediante cola acotada en vuelo:
- ``sobel_gradient_energy`` (por defecto): energía media del gradiente Sobel 2D.
- ``laplacian_variance``: varianza del operador Laplaciano 2D (4-vecinos).
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

import numpy as np

from astra_core.io.ser import SerColorId, SerReader

QUALITY_METHODS = frozenset({"sobel_gradient_energy", "laplacian_variance"})
DEFAULT_QUALITY_METHOD = "sobel_gradient_energy"

# Presupuesto de memoria para frames en vuelo durante evaluación paralela (512 MiB)
_MAX_INFLIGHT_BYTES = 512 * 1024 * 1024

ProgressCallback = Callable[[str, int, int, str], None]
CancelCheck = Callable[[], bool]


class PipelineCancelledError(Exception):
    """Excepción lanzada cuando una ejecución del pipeline es cancelada limpiamente."""


@dataclass(frozen=True, slots=True)
class FrameQuality:
    """Puntaje de calidad asociado a un índice de frame."""

    frame_index: int
    score: float


@dataclass(frozen=True, slots=True)
class QualitySelection:
    """Resultado de la selección del mejor porcentaje de frames."""

    keep_percent: float
    total_frames: int
    reference_index: int
    selected_indices: tuple[int, ...]
    discarded_indices: tuple[int, ...]
    scores: tuple[FrameQuality, ...]

    @property
    def selected_count(self) -> int:
        return len(self.selected_indices)

    @property
    def discarded_count(self) -> int:
        return len(self.discarded_indices)


def resolve_worker_count(max_workers: int | None) -> int:
    """Resuelve el número efectivo de hilos CPU para evaluación en streaming."""
    if max_workers is None:
        return max(1, min(4, os.cpu_count() or 1))
    if max_workers < 1:
        raise ValueError(f"max_workers debe ser >= 1 o None, recibido: {max_workers}.")
    return int(max_workers)


def to_luminance(
    frame: np.ndarray,
    *,
    color_id: SerColorId | None = None,
    dtype: np.dtype | type = np.float32,
) -> np.ndarray:
    """Convierte un frame 2D o RGB/BGR 3D a mapa de luminancia 2D eficiente en memoria.

    Para imágenes 3D, evita convertir el cubo completo ``(H, W, 3)`` a punto
    flotante acumulando canal por canal sobre un único buffer 2D.
    """
    arr = np.asarray(frame)
    target_dtype = np.dtype(dtype)
    if arr.ndim == 2:
        return arr.astype(target_dtype, copy=False)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if color_id is SerColorId.BGR:
            w0, w1, w2 = (
                target_dtype.type(0.114),
                target_dtype.type(0.587),
                target_dtype.type(0.299),
            )
        else:
            w0, w1, w2 = (
                target_dtype.type(0.299),
                target_dtype.type(0.587),
                target_dtype.type(0.114),
            )
        lum = arr[:, :, 0].astype(target_dtype, copy=True)
        lum *= w0
        tmp = arr[:, :, 1].astype(target_dtype, copy=True)
        tmp *= w1
        lum += tmp
        np.copyto(tmp, arr[:, :, 2], casting="unsafe")
        tmp *= w2
        lum += tmp
        return lum
    raise ValueError(
        f"Forma de frame no soportada para luminancia: {arr.shape} (se esperaba (H, W) o (H, W, 3))."
    )


def score_frame_sharpness(
    frame: np.ndarray,
    *,
    method: str = DEFAULT_QUALITY_METHOD,
    color_id: SerColorId | None = None,
) -> float:
    """Calcula un puntaje escalar determinista de nitidez en ``float32`` con reducción ``float64``."""
    if method not in QUALITY_METHODS:
        raise ValueError(
            f"Método de calidad desconocido: {method!r}. Opciones válidas: {sorted(QUALITY_METHODS)}."
        )

    lum = to_luminance(frame, color_id=color_id, dtype=np.float32)
    height, width = lum.shape
    if height < 3 or width < 3:
        raise ValueError(
            f"El frame es demasiado pequeño ({height}x{width}) para evaluar nitidez (mínimo 3x3)."
        )

    two = np.float32(2.0)

    if method == "sobel_gradient_energy":
        # Calcular Gx en un único buffer float32, acumular su energía media y reutilizar para Gy
        buf = lum[:-2, 2:].copy()
        buf -= lum[:-2, :-2]
        buf += two * lum[1:-1, 2:]
        buf -= two * lum[1:-1, :-2]
        buf += lum[2:, 2:]
        buf -= lum[2:, :-2]
        np.square(buf, out=buf)
        energy_x = float(np.mean(buf, dtype=np.float64))

        np.copyto(buf, lum[2:, :-2])
        buf -= lum[:-2, :-2]
        buf += two * lum[2:, 1:-1]
        buf -= two * lum[:-2, 1:-1]
        buf += lum[2:, 2:]
        buf -= lum[:-2, 2:]
        np.square(buf, out=buf)
        energy_y = float(np.mean(buf, dtype=np.float64))
        return energy_x + energy_y

    # method == "laplacian_variance"
    buf = lum[1:-1, 1:-1].copy()
    buf *= np.float32(-4.0)
    buf += lum[:-2, 1:-1]
    buf += lum[2:, 1:-1]
    buf += lum[1:-1, :-2]
    buf += lum[1:-1, 2:]
    return float(np.var(buf, dtype=np.float64))


def evaluate_ser_quality(
    reader: SerReader,
    *,
    method: str = DEFAULT_QUALITY_METHOD,
    max_workers: int | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> list[FrameQuality]:
    """Evalúa la calidad de todos los frames de un ``SerReader`` en streaming.

    Soporta ejecución paralela CPU (``ThreadPoolExecutor``, aprovechando que
    NumPy libera el GIL) con cola acotada de frames en vuelo para mantener la
    memoria estrictamente acotada y garantizar resultados deterministas en el
    orden de índices ``0..N-1``.
    """
    if method not in QUALITY_METHODS:
        raise ValueError(
            f"Método de calidad desconocido: {method!r}. Opciones válidas: {sorted(QUALITY_METHODS)}."
        )

    workers = resolve_worker_count(max_workers)
    color_id = reader.header.color_id
    total_frames = reader.header.frame_count
    if total_frames == 0:
        return []

    # Camino secuencial directo (sin overhead de pool)
    if workers == 1 or total_frames == 1:
        results: list[FrameQuality] = []
        for index, frame in enumerate(reader.iter_frames()):
            if cancel_check is not None and cancel_check():
                raise PipelineCancelledError(
                    f"Evaluación de calidad cancelada en el frame {index}/{total_frames}."
                )
            score = score_frame_sharpness(frame, method=method, color_id=color_id)
            results.append(FrameQuality(frame_index=index, score=score))
            if progress_callback is not None:
                progress_callback(
                    "quality",
                    index + 1,
                    total_frames,
                    f"Evaluado frame {index + 1}/{total_frames}",
                )
        return results

    # Camino paralelo CPU con cola estrictamente acotada por workers y presupuesto de RAM
    frame_bytes = max(1, reader.header.frame_size_bytes)
    budget_cap = max(1, int(_MAX_INFLIGHT_BYTES // frame_bytes))
    max_in_flight = max(1, min(workers * 2, budget_cap))
    effective_workers = min(workers, max_in_flight, total_frames)

    if effective_workers == 1:
        return evaluate_ser_quality(
            reader,
            method=method,
            max_workers=1,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )

    ordered_scores: list[FrameQuality | None] = [None] * total_frames
    completed_count = 0
    in_flight: dict[Future[float], int] = {}

    def _drain(done_futures: set[Future[float]]) -> None:
        nonlocal completed_count
        for fut in done_futures:
            idx = in_flight.pop(fut)
            score_val = fut.result()
            ordered_scores[idx] = FrameQuality(frame_index=idx, score=score_val)
            completed_count += 1
            if progress_callback is not None:
                progress_callback(
                    "quality",
                    completed_count,
                    total_frames,
                    f"Evaluado frame {completed_count}/{total_frames}",
                )

    with ThreadPoolExecutor(max_workers=effective_workers) as executor:
        try:
            for index, frame in enumerate(reader.iter_frames()):
                if cancel_check is not None and cancel_check():
                    raise PipelineCancelledError(
                        f"Evaluación de calidad cancelada en el frame {index}/{total_frames}."
                    )

                future = executor.submit(
                    score_frame_sharpness,
                    frame,
                    method=method,
                    color_id=color_id,
                )
                in_flight[future] = index

                while len(in_flight) >= max_in_flight:
                    done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    _drain(done)
                    if cancel_check is not None and cancel_check():
                        raise PipelineCancelledError(
                            f"Evaluación de calidad cancelada ({completed_count}/{total_frames})."
                        )

            while in_flight:
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                _drain(done)
                if cancel_check is not None and cancel_check():
                    raise PipelineCancelledError(
                        f"Evaluación de calidad cancelada ({completed_count}/{total_frames})."
                    )
        except Exception:
            for fut in in_flight:
                fut.cancel()
            raise

    return [item for item in ordered_scores if item is not None]


def select_best_frames(
    scores: Sequence[FrameQuality],
    keep_percent: float,
) -> QualitySelection:
    """Selecciona el mejor porcentaje de frames ``keep_percent`` en ``(0, 100]``.

    El desempate es determinista por menor ``frame_index``. Los índices
    devueltos en ``selected_indices`` y ``discarded_indices`` se ordenan de
    forma ascendente para optimizar lecturas secuenciales en disco, mientras
    que ``reference_index`` identifica el frame de mayor puntaje.
    """
    if not math.isfinite(keep_percent) or keep_percent <= 0.0 or keep_percent > 100.0:
        raise ValueError(
            f"keep_percent debe estar en el intervalo (0, 100], recibido: {keep_percent}."
        )
    if not scores:
        raise ValueError("No hay puntajes de frames disponibles para seleccionar.")

    total = len(scores)
    ranked = sorted(scores, key=lambda item: (-item.score, item.frame_index))
    keep_count = min(total, max(1, math.ceil(total * (keep_percent / 100.0))))

    reference_index = ranked[0].frame_index
    selected_indices = tuple(sorted(item.frame_index for item in ranked[:keep_count]))
    discarded_indices = tuple(sorted(item.frame_index for item in ranked[keep_count:]))

    return QualitySelection(
        keep_percent=float(keep_percent),
        total_frames=total,
        reference_index=reference_index,
        selected_indices=selected_indices,
        discarded_indices=discarded_indices,
        scores=tuple(scores),
    )
