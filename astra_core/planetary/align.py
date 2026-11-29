"""Alineación global 2D por correlación de fase con FFT en ``float32`` / ``complex64``.

Estima traslaciones 2D ``(dy, dx)`` usando ``np.fft.rfft2`` / ``np.fft.irfft2``
con ventana Hann separable 1D (sin alojar matrices 2D de ventana) y espectros
``complex64`` operados in-place para minimizar el pico de memoria en frames
grandes (>20 MP) manteniendo la precisión de desplazamiento.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from astra_core.io.ser import SerColorId
from astra_core.planetary.quality import to_luminance

_PHASE_EPS = np.float32(1e-7)


@dataclass(frozen=True, slots=True)
class ShiftEstimate:
    """Desplazamiento correctivo ``(dy, dx)`` para alinear un frame con la referencia.

    Convención de signos:
        Aplicar ``apply_shift(target, dy, dx)`` traslada el contenido de
        ``target`` de ``(y, x)`` a ``(y + dy, x + dx)`` para hacerlo coincidir
        con ``reference``.
    """

    dy: int
    dx: int
    response: float


@dataclass(frozen=True, slots=True)
class PreparedPhaseReference:
    """Estado precalculado en ``float32``/``complex64`` de la imagen de referencia."""

    shape: tuple[int, int]
    window_y: np.ndarray
    window_x: np.ndarray
    ref_fft: np.ndarray


def _build_hann_1d(length: int) -> np.ndarray:
    if length <= 1:
        return np.ones(1, dtype=np.float32)
    return np.hanning(length).astype(np.float32)


def _apply_centered_hann_inplace(
    lum: np.ndarray,
    window_y: np.ndarray,
    window_x: np.ndarray,
) -> np.ndarray:
    """Resta la media y aplica ventana Hann 2D separable in-place sin copias 2D extra."""
    mean_val = np.float32(np.mean(lum, dtype=np.float64))
    lum -= mean_val
    lum *= window_y[:, np.newaxis]
    lum *= window_x[np.newaxis, :]
    return lum


def prepare_phase_reference(
    reference_frame: np.ndarray,
    *,
    color_id: SerColorId | None = None,
) -> PreparedPhaseReference:
    """Precalcula los vectores Hann 1D y la FFT real ``complex64`` de la referencia."""
    ref_lum = to_luminance(reference_frame, color_id=color_id, dtype=np.float32).copy()
    height, width = ref_lum.shape
    window_y = _build_hann_1d(height)
    window_x = _build_hann_1d(width)
    _apply_centered_hann_inplace(ref_lum, window_y, window_x)
    ref_fft = np.fft.rfft2(ref_lum).astype(np.complex64, copy=False)
    return PreparedPhaseReference(
        shape=(height, width),
        window_y=window_y,
        window_x=window_x,
        ref_fft=ref_fft,
    )


def estimate_phase_shift_from_prepared(
    prepared_ref: PreparedPhaseReference,
    target_frame: np.ndarray,
    *,
    color_id: SerColorId | None = None,
) -> ShiftEstimate:
    """Estima ``(dy, dx)`` de ``target_frame`` en ``float32``/``complex64`` in-place."""
    tgt_lum = to_luminance(target_frame, color_id=color_id, dtype=np.float32).copy()
    height, width = prepared_ref.shape
    if tgt_lum.shape != prepared_ref.shape:
        raise ValueError(
            f"Dimensiones incompatibles entre referencia {prepared_ref.shape} "
            f"y frame objetivo {tgt_lum.shape}."
        )

    _apply_centered_hann_inplace(tgt_lum, prepared_ref.window_y, prepared_ref.window_x)
    spec = np.fft.rfft2(tgt_lum).astype(np.complex64, copy=False)
    del tgt_lum

    # Espectro de potencia cruzado in-place: ref_fft * conj(tgt_fft)
    np.conj(spec, out=spec)
    spec *= prepared_ref.ref_fft

    magnitude = np.abs(spec)
    if float(np.max(magnitude)) <= float(_PHASE_EPS):
        return ShiftEstimate(dy=0, dx=0, response=0.0)

    magnitude += _PHASE_EPS
    spec /= magnitude
    del magnitude

    correlation = np.fft.irfft2(spec, s=(height, width))
    del spec

    flat_peak = int(np.argmax(correlation))
    peak_y, peak_x = divmod(flat_peak, width)
    response = float(correlation[peak_y, peak_x])

    dy = peak_y if peak_y <= height // 2 else peak_y - height
    dx = peak_x if peak_x <= width // 2 else peak_x - width
    return ShiftEstimate(dy=int(dy), dx=int(dx), response=response)


def estimate_phase_shift(
    reference_frame: np.ndarray,
    target_frame: np.ndarray,
    *,
    color_id: SerColorId | None = None,
) -> ShiftEstimate:
    """Estima el desplazamiento correctivo ``(dy, dx)`` entre dos frames por correlación de fase."""
    prepared = prepare_phase_reference(reference_frame, color_id=color_id)
    return estimate_phase_shift_from_prepared(prepared, target_frame, color_id=color_id)


def compute_shift_slices(
    height: int,
    width: int,
    dy: int | float,
    dx: int | float,
) -> tuple[slice, slice, slice, slice] | None:
    """Devuelve ``(dst_y, dst_x, src_y, src_x)`` para traslación limpia sin wrap-around."""
    iy = int(round(dy))
    ix = int(round(dx))
    if abs(iy) >= height or abs(ix) >= width:
        return None

    src_y = slice(max(0, -iy), min(height, height - iy))
    dst_y = slice(max(0, iy), min(height, height + iy))
    src_x = slice(max(0, -ix), min(width, width - ix))
    dst_x = slice(max(0, ix), min(width, width + ix))
    return dst_y, dst_x, src_y, src_x


def apply_shift_with_mask(
    frame: np.ndarray,
    dy: int | float,
    dx: int | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica una traslación 2D limpia sin wrap-around circular.

    Los píxeles desplazados fuera de rango se rellenan con ``0`` y la máscara
    booleana ``(H, W)`` devuelta marca con ``True`` exclusivamente los píxeles
    válidos provenientes del frame original.
    """
    arr = np.asarray(frame)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"Forma de frame no soportada para desplazamiento: {arr.shape}."
        )

    height, width = arr.shape[:2]
    shifted = np.zeros_like(arr)
    valid_mask = np.zeros((height, width), dtype=bool)

    slices = compute_shift_slices(height, width, dy, dx)
    if slices is None:
        return shifted, valid_mask

    dst_y, dst_x, src_y, src_x = slices
    shifted[dst_y, dst_x, ...] = arr[src_y, src_x, ...]
    valid_mask[dst_y, dst_x] = True
    return shifted, valid_mask


def apply_shift(
    frame: np.ndarray,
    dy: int | float,
    dx: int | float,
) -> np.ndarray:
    """Aplica una traslación 2D limpia rellenando los bordes fuera de rango con 0."""
    shifted, _ = apply_shift_with_mask(frame, dy, dx)
    return shifted
