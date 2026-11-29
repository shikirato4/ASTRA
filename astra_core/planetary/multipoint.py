"""Alineación multipunto clásica (Alignment Points / APs) en streaming.

Flujo científico en dos etapas con memoria acotada:
1. Alineación global previa ``(dy_global, dx_global)`` en ``float32``/``complex64``
   para absorber deriva de montura y dejar solo deformación diferencial residual.
2. Rejilla automática de APs (``generate_ap_grid``) con solapamiento configurable
   (por defecto 50%) y filtrado de parches sin señal suficiente (fondo/cielo plano).
3. Registro local por AP mediante correlación de fase FFT ``float32``/``complex64``
   en lotes vectorizados, con límite de seguridad ``max_local_shift``.
4. Fusión sin costuras en ``float64`` (``MultipointStreamingStacker``) usando
   ventana 2D de coseno elevado (partición de la unidad exacta al 50% de traslape)
   y fallback suave al apilado global en píxeles de fondo fuera de APs activos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from astra_core.io.ser import SerColorId
from astra_core.planetary.align import compute_shift_slices
from astra_core.planetary.quality import (
    CancelCheck,
    PipelineCancelledError,
    to_luminance,
)

_PHASE_EPS = np.float32(1e-7)
_DEFAULT_BATCH_SIZE = 256
# Peso suave de fondo para transición continua C1 entre APs activos y fondo global
_GLOBAL_FALLBACK_WEIGHT = 1e-5


@dataclass(frozen=True, slots=True)
class AlignmentPoint:
    """Parche local (Alignment Point) sobre la imagen de referencia."""

    ap_id: int
    y0: int
    y1: int
    x0: int
    x1: int
    signal_strength: float

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


@dataclass(frozen=True, slots=True)
class MultipointDiagnostics:
    """Resumen cuantitativo de la alineación multipunto para procedencia científica."""

    total_grid_aps: int
    active_ap_count: int
    filtered_ap_count: int
    ap_size: int
    ap_overlap: float
    max_local_shift: int
    local_shift_evaluations: int
    rejected_local_shifts: int
    mean_local_shift_px: float
    max_local_shift_px: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_grid_aps": self.total_grid_aps,
            "active_ap_count": self.active_ap_count,
            "filtered_ap_count": self.filtered_ap_count,
            "ap_size": self.ap_size,
            "ap_overlap": self.ap_overlap,
            "max_local_shift": self.max_local_shift,
            "local_shift_evaluations": self.local_shift_evaluations,
            "rejected_local_shifts": self.rejected_local_shifts,
            "mean_local_shift_px": self.mean_local_shift_px,
            "max_local_shift_px": self.max_local_shift_px,
        }


def resolve_max_local_shift(ap_size: int, max_local_shift: int | None = None) -> int:
    """Devuelve el límite de desplazamiento local en píxeles."""
    if max_local_shift is None:
        return max(1, min(16, ap_size // 4))
    if max_local_shift < 0:
        raise ValueError(
            f"max_local_shift debe ser >= 0 o None, recibido: {max_local_shift}."
        )
    return int(max_local_shift)


def recommend_ap_size(width: int, height: int) -> int:
    """Sugiere un tamaño de parche AP (px) según la resolución del sensor.

    Heurística documentada (basada en la dimensión mayor ``max(width, height)``):
    - ``<= 640 px`` (ROI planetaria pequeña, p. ej. 640×480): ``64 px``.
    - ``641..1500 px`` (planetaria/lunar estándar, p. ej. 1280×1024): ``128 px``.
    - ``1501..3000 px`` (sensores Full HD / 2K, p. ej. 1920×1080): ``256 px``.
    - ``> 3000 px`` (capturas DSLR / gran formato, p. ej. 6096×4051): ``512 px``.
    """
    if width <= 0 or height <= 0:
        raise ValueError(
            f"Las dimensiones deben ser positivas, recibido: {width}x{height}."
        )
    max_dim = max(int(width), int(height))
    if max_dim <= 640:
        return 64
    if max_dim <= 1500:
        return 128
    if max_dim <= 3000:
        return 256
    return 512


def _build_raised_cosine_2d(height: int, width: int) -> np.ndarray:
    """Ventana 2D ``sin^2`` (Hann) que forma partición exacta de la unidad al 50% de traslape."""
    if height <= 1:
        wy = np.ones(1, dtype=np.float32)
    else:
        idx_y = np.arange(height, dtype=np.float32) + np.float32(0.5)
        wy = np.sin(np.float32(math.pi) * idx_y / np.float32(height)) ** 2

    if width <= 1:
        wx = np.ones(1, dtype=np.float32)
    else:
        idx_x = np.arange(width, dtype=np.float32) + np.float32(0.5)
        wx = np.sin(np.float32(math.pi) * idx_x / np.float32(width)) ** 2

    return np.outer(wy, wx).astype(np.float32, copy=False)


def _estimate_noise_floor(lum: np.ndarray) -> float:
    """Estima el ruido de alta frecuencia de un frame vía MAD de diferencias adyacentes."""
    height, width = lum.shape
    if width < 2:
        return 0.0
    sy = max(1, height // 128)
    sx = max(1, (width - 1) // 128)
    diffs = lum[::sy, 1::sx] - lum[::sy, :-1:sx]
    if diffs.size == 0:
        return 0.0
    med = float(np.median(diffs))
    mad = float(np.median(np.abs(diffs - med)))
    return float((1.4826 * mad) / math.sqrt(2.0))


def generate_ap_grid(
    reference_lum: np.ndarray,
    *,
    ap_size: int = 128,
    ap_overlap: float = 0.5,
    min_signal_ratio: float = 0.015,
) -> tuple[list[AlignmentPoint], int]:
    """Genera una rejilla de APs sobre la luminancia de referencia filtrando fondo plano.

    Devuelve ``(aps_activos, total_grid_aps)``.
    """
    if ap_size < 16:
        raise ValueError(f"ap_size debe ser >= 16 px, recibido: {ap_size}.")
    if not (0.0 <= ap_overlap < 0.9):
        raise ValueError(
            f"ap_overlap debe estar en [0.0, 0.9), recibido: {ap_overlap}."
        )

    lum = np.asarray(reference_lum, dtype=np.float32)
    if lum.ndim != 2:
        raise ValueError(f"reference_lum debe ser 2D, recibido: {lum.shape}.")

    height, width = lum.shape
    patch_h = min(ap_size, height)
    patch_w = min(ap_size, width)
    step_y = max(1, int(round(patch_h * (1.0 - ap_overlap))))
    step_x = max(1, int(round(patch_w * (1.0 - ap_overlap))))

    ys = list(range(0, max(1, height - patch_h + 1), step_y))
    if ys[-1] != height - patch_h:
        ys.append(height - patch_h)

    xs = list(range(0, max(1, width - patch_w + 1), step_x))
    if xs[-1] != width - patch_w:
        xs.append(width - patch_w)

    # Muestreo rápido para rango dinámico global y estimación de piso de ruido
    sy = max(1, height // 256)
    sx = max(1, width // 256)
    sample = lum[::sy, ::sx]
    p01 = float(np.percentile(sample, 1.0))
    p99 = float(np.percentile(sample, 99.0))
    dyn_range = max(p99 - p01, 0.0)
    noise_floor = _estimate_noise_floor(lum)

    total_grid = len(ys) * len(xs)
    if dyn_range <= 1e-6:
        return [], total_grid

    min_contrast = max(dyn_range * min_signal_ratio, noise_floor * 2.0, 1e-6)

    active_aps: list[AlignmentPoint] = []
    ap_id = 0
    for y0 in ys:
        y1 = y0 + patch_h
        for x0 in xs:
            x1 = x0 + patch_w
            patch = lum[y0:y1, x0:x1]
            patch_std = float(np.std(patch, dtype=np.float64))
            if patch_std >= min_contrast:
                active_aps.append(
                    AlignmentPoint(
                        ap_id=ap_id,
                        y0=y0,
                        y1=y1,
                        x0=x0,
                        x1=x1,
                        signal_strength=patch_std,
                    )
                )
                ap_id += 1

    return active_aps, total_grid


def estimate_local_ap_shifts(
    reference_lum: np.ndarray,
    target_global_lum: np.ndarray,
    aps: list[AlignmentPoint],
    *,
    max_local_shift: int,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    cancel_check: CancelCheck | None = None,
) -> tuple[list[tuple[int, int]], int]:
    """Estima desplazamientos locales ``(dy_local, dx_local)`` en lotes FFT ``complex64``.

    Devuelve ``(lista_desplazamientos, cantidad_rechazados)``. Los APs que
    exceden ``max_local_shift`` o tienen respuesta nula caen limpiamente a ``(0, 0)``.
    """
    if not aps:
        return [], 0

    patch_h = aps[0].height
    patch_w = aps[0].width
    win2d = _build_raised_cosine_2d(patch_h, patch_w)

    shifts: list[tuple[int, int]] = []
    rejected = 0

    for start in range(0, len(aps), batch_size):
        if cancel_check is not None and cancel_check():
            raise PipelineCancelledError(
                f"Alineación multipunto cancelada en el lote AP {start}/{len(aps)}."
            )

        batch_aps = aps[start : start + batch_size]
        bsz = len(batch_aps)

        ref_batch = np.empty((bsz, patch_h, patch_w), dtype=np.float32)
        tgt_batch = np.empty((bsz, patch_h, patch_w), dtype=np.float32)
        for i, ap in enumerate(batch_aps):
            ref_batch[i] = reference_lum[ap.y0 : ap.y1, ap.x0 : ap.x1]
            tgt_batch[i] = target_global_lum[ap.y0 : ap.y1, ap.x0 : ap.x1]

        ref_batch -= np.mean(ref_batch, axis=(-2, -1), keepdims=True)
        tgt_batch -= np.mean(tgt_batch, axis=(-2, -1), keepdims=True)
        ref_batch *= win2d
        tgt_batch *= win2d

        ref_fft = np.fft.rfft2(ref_batch, axes=(-2, -1)).astype(np.complex64, copy=False)
        del ref_batch
        spec = np.fft.rfft2(tgt_batch, axes=(-2, -1)).astype(np.complex64, copy=False)
        del tgt_batch

        np.conj(spec, out=spec)
        spec *= ref_fft
        del ref_fft

        mag = np.abs(spec)
        max_mags = np.max(mag, axis=(-2, -1))
        mag += _PHASE_EPS
        spec /= mag
        del mag

        corr = np.fft.irfft2(spec, s=(patch_h, patch_w), axes=(-2, -1))
        del spec

        flat_peaks = np.argmax(corr.reshape(bsz, -1), axis=1)
        peak_ys, peak_xs = np.divmod(flat_peaks, patch_w)
        dys = np.where(peak_ys <= patch_h // 2, peak_ys, peak_ys - patch_h)
        dxs = np.where(peak_xs <= patch_w // 2, peak_xs, peak_xs - patch_w)

        for i in range(bsz):
            dy_i = int(dys[i])
            dx_i = int(dxs[i])
            if (
                float(max_mags[i]) <= float(_PHASE_EPS)
                or abs(dy_i) > max_local_shift
                or abs(dx_i) > max_local_shift
            ):
                shifts.append((0, 0))
                rejected += 1
            else:
                shifts.append((dy_i, dx_i))

    return shifts, rejected


class MultipointStreamingStacker:
    """Acumulador multipunto sin costuras en ``float64`` con mapa de pesos ``float64``.

    Combina en una única estructura de memoria acotada:
    - Fusión ponderada por ventana 2D de coseno elevado (``sin^2``) de todos
      los APs activos, leyendo directamente del frame original con el
      desplazamiento combinado ``(dy_global + dy_local, dx_global + dx_local)``.
    - Aporte global de respaldo con peso suave ``1e-5`` para transiciones
      continuas sin costuras hacia regiones de fondo oscuro sin APs.
    """

    def __init__(
        self,
        reference_frame: np.ndarray,
        *,
        color_id: SerColorId | None = None,
        ap_size: int = 128,
        ap_overlap: float = 0.5,
        max_local_shift: int | None = None,
    ) -> None:
        arr = np.asarray(reference_frame)
        if arr.ndim not in (2, 3):
            raise ValueError(
                f"Forma de frame no soportada para apilado multipunto: {arr.shape}."
            )

        self._frame_shape = arr.shape
        self._height, self._width = arr.shape[:2]
        self._color_id = color_id
        self._ap_size = int(ap_size)
        self._ap_overlap = float(ap_overlap)
        self._max_local_shift = resolve_max_local_shift(self._ap_size, max_local_shift)

        self._ref_lum = to_luminance(arr, color_id=color_id, dtype=np.float32)
        self._aps, self._total_grid_aps = generate_ap_grid(
            self._ref_lum,
            ap_size=self._ap_size,
            ap_overlap=self._ap_overlap,
        )

        if self._aps:
            self._patch_window = _build_raised_cosine_2d(
                self._aps[0].height,
                self._aps[0].width,
            ).astype(np.float64)
        else:
            self._patch_window = None

        self._accumulator = np.zeros(self._frame_shape, dtype=np.float64)
        self._weight_map = np.zeros((self._height, self._width), dtype=np.float64)
        self._coverage = np.zeros((self._height, self._width), dtype=np.uint32)
        self._frame_count = 0

        self._local_shift_evals = 0
        self._rejected_local_shifts = 0
        self._local_shift_mag_sum = 0.0
        self._max_local_shift_observed = 0.0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def active_aps(self) -> list[AlignmentPoint]:
        return self._aps

    def _add_global_fallback(
        self,
        frame: np.ndarray,
        dy_global: int,
        dx_global: int,
    ) -> bool:
        slices = compute_shift_slices(self._height, self._width, dy_global, dx_global)
        if slices is None:
            return False

        dst_y, dst_x, src_y, src_x = slices
        overlap_h = dst_y.stop - dst_y.start
        chunk_rows = 512
        w_bg = _GLOBAL_FALLBACK_WEIGHT
        for offset in range(0, overlap_h, chunk_rows):
            end = min(overlap_h, offset + chunk_rows)
            dy_s = slice(dst_y.start + offset, dst_y.start + end)
            sy_s = slice(src_y.start + offset, src_y.start + end)
            self._accumulator[dy_s, dst_x] += (
                frame[sy_s, src_x].astype(np.float64) * w_bg
            )
        self._weight_map[dst_y, dst_x] += w_bg
        self._coverage[dst_y, dst_x] += 1
        return True

    def _extract_global_aligned_lum(
        self,
        frame: np.ndarray,
        dy_global: int,
        dx_global: int,
    ) -> np.ndarray:
        raw_lum = to_luminance(frame, color_id=self._color_id, dtype=np.float32)
        if dy_global == 0 and dx_global == 0:
            return raw_lum

        aligned_lum = np.zeros_like(raw_lum)
        slices = compute_shift_slices(self._height, self._width, dy_global, dx_global)
        if slices is not None:
            dst_y, dst_x, src_y, src_x = slices
            aligned_lum[dst_y, dst_x] = raw_lum[src_y, src_x]
        return aligned_lum

    def _accumulate_ap_patch(
        self,
        frame: np.ndarray,
        ap: AlignmentPoint,
        dy_total: int,
        dx_total: int,
    ) -> None:
        assert self._patch_window is not None
        # Coordenadas fuente en el frame original para destino [ap.y0:ap.y1, ap.x0:ap.x1]
        sy0 = ap.y0 - dy_total
        sy1 = ap.y1 - dy_total
        sx0 = ap.x0 - dx_total
        sx1 = ap.x1 - dx_total

        # Recorte limpio dentro de [0, H) x [0, W)
        clip_top = max(0, -sy0)
        clip_left = max(0, -sx0)
        clip_bottom = max(0, sy1 - self._height)
        clip_right = max(0, sx1 - self._width)

        src_y0 = sy0 + clip_top
        src_y1 = sy1 - clip_bottom
        src_x0 = sx0 + clip_left
        src_x1 = sx1 - clip_right
        if src_y0 >= src_y1 or src_x0 >= src_x1:
            return

        dst_y0 = ap.y0 + clip_top
        dst_y1 = ap.y1 - clip_bottom
        dst_x0 = ap.x0 + clip_left
        dst_x1 = ap.x1 - clip_right

        win_sub = self._patch_window[
            clip_top : ap.height - clip_bottom,
            clip_left : ap.width - clip_right,
        ]
        patch_vals = frame[src_y0:src_y1, src_x0:src_x1].astype(np.float64)
        if len(self._frame_shape) == 3:
            self._accumulator[dst_y0:dst_y1, dst_x0:dst_x1] += (
                patch_vals * win_sub[:, :, np.newaxis]
            )
        else:
            self._accumulator[dst_y0:dst_y1, dst_x0:dst_x1] += patch_vals * win_sub
        self._weight_map[dst_y0:dst_y1, dst_x0:dst_x1] += win_sub

    def add_frame(
        self,
        frame: np.ndarray,
        *,
        dy_global: int,
        dx_global: int,
        is_reference: bool = False,
        cancel_check: CancelCheck | None = None,
    ) -> bool:
        """Registra localmente todos los APs del frame y lo fusiona en el acumulador."""
        arr = np.asarray(frame)
        if arr.shape != self._frame_shape:
            raise ValueError(
                f"Forma de frame inconsistente: esperado {self._frame_shape}, recibido {arr.shape}."
            )

        had_overlap = self._add_global_fallback(arr, dy_global, dx_global)
        if not had_overlap:
            self._frame_count += 1
            return False

        if self._aps:
            if is_reference:
                local_shifts = [(0, 0)] * len(self._aps)
            else:
                tgt_global_lum = self._extract_global_aligned_lum(arr, dy_global, dx_global)
                local_shifts, rejected = estimate_local_ap_shifts(
                    self._ref_lum,
                    tgt_global_lum,
                    self._aps,
                    max_local_shift=self._max_local_shift,
                    cancel_check=cancel_check,
                )
                del tgt_global_lum

                self._local_shift_evals += len(self._aps)
                self._rejected_local_shifts += rejected
                for dy_l, dx_l in local_shifts:
                    mag = math.hypot(dy_l, dx_l)
                    self._local_shift_mag_sum += mag
                    if mag > self._max_local_shift_observed:
                        self._max_local_shift_observed = mag

            for ap, (dy_l, dx_l) in zip(self._aps, local_shifts, strict=True):
                self._accumulate_ap_patch(
                    arr,
                    ap,
                    dy_global + dy_l,
                    dx_global + dx_l,
                )

        self._frame_count += 1
        return True

    def get_diagnostics(self) -> MultipointDiagnostics:
        mean_shift = (
            self._local_shift_mag_sum / self._local_shift_evals
            if self._local_shift_evals > 0
            else 0.0
        )
        return MultipointDiagnostics(
            total_grid_aps=self._total_grid_aps,
            active_ap_count=len(self._aps),
            filtered_ap_count=self._total_grid_aps - len(self._aps),
            ap_size=self._ap_size,
            ap_overlap=self._ap_overlap,
            max_local_shift=self._max_local_shift,
            local_shift_evaluations=self._local_shift_evals,
            rejected_local_shifts=self._rejected_local_shifts,
            mean_local_shift_px=float(mean_shift),
            max_local_shift_px=float(self._max_local_shift_observed),
        )

    def finalize(self) -> tuple[np.ndarray, np.ndarray, MultipointDiagnostics]:
        """Normaliza in-place el acumulador por el mapa de pesos y devuelve resultados."""
        if self._frame_count == 0:
            raise ValueError("No se ha agregado ningún frame al acumulador multipunto.")

        chunk_rows = 512
        is_3d = len(self._frame_shape) == 3
        for y0 in range(0, self._height, chunk_rows):
            y1 = min(self._height, y0 + chunk_rows)
            w_chunk = self._weight_map[y0:y1]
            acc_chunk = self._accumulator[y0:y1]
            valid = w_chunk > 0.0
            if np.all(valid):
                if is_3d:
                    acc_chunk /= w_chunk[:, :, np.newaxis]
                else:
                    acc_chunk /= w_chunk
            elif np.any(valid):
                if is_3d:
                    acc_chunk[valid] /= w_chunk[valid, np.newaxis]
                else:
                    acc_chunk[valid] /= w_chunk[valid]
                acc_chunk[~valid] = 0.0
            else:
                acc_chunk[...] = 0.0

        return self._accumulator, self._coverage.copy(), self.get_diagnostics()
