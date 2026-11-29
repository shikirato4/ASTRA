"""Apilado en streaming y pipeline Planetaria/Lunar (acumulador ``float64``).

Acumula los frames seleccionados uno por uno en ``float64`` por bloques de
filas con mapa de cobertura por píxel (evitando copias completas intermedias),
normaliza correctamente los bordes desplazados, aplica normalización
``BGR -> RGB`` cuando corresponde y genera la salida derivada junto con el
archivo ``.provenance.json``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from astra_core import __version__ as ASTRA_VERSION
from astra_core.io.export import (
    export_fits,
    export_tiff,
    normalize_channel_order_to_rgb,
    validate_derived_output_path,
)
from astra_core.io.ser import EndianMode, SerColorId, SerReader
from astra_core.planetary.align import (
    ShiftEstimate,
    compute_shift_slices,
    estimate_phase_shift_from_prepared,
    prepare_phase_reference,
)
from astra_core.planetary.color import (
    VALID_COLOR_BALANCE_MODES,
    ColorBalanceMode,
    ColorBalanceResult,
    apply_color_balance,
)
from astra_core.planetary.drizzle import (
    DEFAULT_DRIZZLE_PIXFRAC,
    ConfidenceColormap,
    DrizzleAccumulator,
    DrizzleMetrics,
    export_confidence_map,
    validate_drizzle_params,
)
from astra_core.planetary.multipoint import (
    MultipointDiagnostics,
    MultipointStreamingStacker,
)
from astra_core.planetary.quality import (
    DEFAULT_QUALITY_METHOD,
    CancelCheck,
    FrameQuality,
    PipelineCancelledError,
    ProgressCallback,
    QualitySelection,
    evaluate_ser_quality,
    resolve_worker_count,
    select_best_frames,
)
from astra_core.provenance.record import ProvenanceRecord

AlignmentMode = Literal["global", "multipoint"]
VALID_ALIGNMENT_MODES = frozenset({"global", "multipoint"})
SUPPORTED_OUTPUT_FORMATS = frozenset({"tiff", "tif", "fits", "fit"})
_ACCUM_ROW_CHUNK = 512


def _check_cancelled(cancel_check: CancelCheck | None, stage: str) -> None:
    if cancel_check is not None and cancel_check():
        raise PipelineCancelledError(
            f"Pipeline cancelado por el usuario en la etapa '{stage}'."
        )


def _emit_progress(
    progress_callback: ProgressCallback | None,
    stage: str,
    current: int,
    total: int,
    message: str,
) -> None:
    if progress_callback is not None:
        progress_callback(stage, current, total, message)


class StreamingMeanStacker:
    """Acumulador de apilado por promedio en ``float64`` con mapa de cobertura.

    Mantiene únicamente un acumulador ``float64`` del tamaño de un frame y un
    contador ``uint32`` de píxeles válidos por posición ``(H, W)``, acumulando
    por bloques de filas para evitar picos de memoria en frames >20 MP.
    """

    def __init__(self, frame_shape: tuple[int, ...]) -> None:
        if len(frame_shape) not in (2, 3):
            raise ValueError(
                f"Forma de frame no soportada para apilado: {frame_shape}."
            )
        self._frame_shape = frame_shape
        self._accumulator = np.zeros(frame_shape, dtype=np.float64)
        self._coverage = np.zeros(frame_shape[:2], dtype=np.uint32)
        self._frame_count = 0

    @property
    def frame_shape(self) -> tuple[int, ...]:
        return self._frame_shape

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def add_frame(
        self,
        frame: np.ndarray,
        *,
        valid_mask: np.ndarray | None = None,
    ) -> None:
        """Agrega un frame alineado al acumulador y actualiza la cobertura por píxel."""
        arr = np.asarray(frame)
        if arr.shape != self._frame_shape:
            raise ValueError(
                f"Forma de frame inconsistente: esperado {self._frame_shape}, recibido {arr.shape}."
            )

        height = self._frame_shape[0]
        if valid_mask is None:
            for y0 in range(0, height, _ACCUM_ROW_CHUNK):
                y1 = min(height, y0 + _ACCUM_ROW_CHUNK)
                self._accumulator[y0:y1] += arr[y0:y1]
            self._coverage += 1
        else:
            mask = np.asarray(valid_mask, dtype=bool)
            if mask.shape != self._frame_shape[:2]:
                raise ValueError(
                    f"Forma de máscara inválida: esperado {self._frame_shape[:2]}, recibido {mask.shape}."
                )
            for y0 in range(0, height, _ACCUM_ROW_CHUNK):
                y1 = min(height, y0 + _ACCUM_ROW_CHUNK)
                sub_mask = mask[y0:y1]
                if np.any(sub_mask):
                    self._accumulator[y0:y1][sub_mask] += arr[y0:y1][sub_mask]
                    self._coverage[y0:y1][sub_mask] += 1

        self._frame_count += 1

    def add_shifted_frame(
        self,
        frame: np.ndarray,
        dy: int | float,
        dx: int | float,
    ) -> bool:
        """Acumula un frame trasladado directamente por slices sin copiar el frame completo.

        Devuelve ``True`` si el frame tuvo al menos un píxel válido en la región común.
        """
        arr = np.asarray(frame)
        if arr.shape != self._frame_shape:
            raise ValueError(
                f"Forma de frame inconsistente: esperado {self._frame_shape}, recibido {arr.shape}."
            )

        height, width = self._frame_shape[:2]
        slices = compute_shift_slices(height, width, dy, dx)
        if slices is None:
            self._frame_count += 1
            return False

        dst_y, dst_x, src_y, src_x = slices
        overlap_h = dst_y.stop - dst_y.start
        for offset in range(0, overlap_h, _ACCUM_ROW_CHUNK):
            end = min(overlap_h, offset + _ACCUM_ROW_CHUNK)
            dy_slice = slice(dst_y.start + offset, dst_y.start + end)
            sy_slice = slice(src_y.start + offset, src_y.start + end)
            self._accumulator[dy_slice, dst_x] += arr[sy_slice, src_x]
        self._coverage[dst_y, dst_x] += 1
        self._frame_count += 1
        return True

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        """Normaliza el acumulador in-place por el mapa de cobertura y devuelve ``(imagen, cobertura)``."""
        if self._frame_count == 0:
            raise ValueError("No se ha agregado ningún frame al acumulador de apilado.")

        height = self._frame_shape[0]
        is_3d = len(self._frame_shape) == 3
        for y0 in range(0, height, _ACCUM_ROW_CHUNK):
            y1 = min(height, y0 + _ACCUM_ROW_CHUNK)
            cov_chunk = self._coverage[y0:y1]
            acc_chunk = self._accumulator[y0:y1]
            valid = cov_chunk > 0
            if np.all(valid):
                if is_3d:
                    acc_chunk /= cov_chunk[:, :, np.newaxis]
                else:
                    acc_chunk /= cov_chunk
            elif np.any(valid):
                if is_3d:
                    acc_chunk[valid] /= cov_chunk[valid, np.newaxis]
                else:
                    acc_chunk[valid] /= cov_chunk[valid]
                acc_chunk[~valid] = 0.0
            else:
                acc_chunk[...] = 0.0

        return self._accumulator, self._coverage.copy()


@dataclass(frozen=True, slots=True)
class PlanetaryPipelineResult:
    """Resultado completo de la ejecución del pipeline Planetaria/Lunar."""

    output_path: Path
    provenance_path: Path
    stacked_image: np.ndarray
    coverage_map: np.ndarray
    quality_scores: tuple[FrameQuality, ...]
    selection: QualitySelection
    shifts: dict[int, ShiftEstimate]
    provenance: ProvenanceRecord
    stage_timings: dict[str, float] = field(default_factory=dict)
    effective_endianness: str = "n/a"
    endianness_warning: str | None = None
    channel_order_converted: str | None = None
    multipoint_diagnostics: MultipointDiagnostics | None = None
    color_balance: ColorBalanceResult | None = None
    confidence_map: np.ndarray | None = None
    drizzle_metrics: DrizzleMetrics | None = None
    confidence_output_path: Path | None = None


def _build_provenance_path(output_path: Path) -> Path:
    """Genera la ruta del archivo ``.provenance.json`` junto a la imagen derivada."""
    return output_path.with_name(f"{output_path.stem}.provenance.json")


def run_planetary_pipeline(
    ser_path: Path | str,
    output_path: Path | str,
    keep_percent: float = 25.0,
    output_format: str = "tiff",
    *,
    quality_method: str = DEFAULT_QUALITY_METHOD,
    bit_depth: int | None = None,
    endian_mode: EndianMode = "auto",
    max_workers: int | None = None,
    alignment_mode: AlignmentMode = "global",
    ap_size: int = 128,
    ap_overlap: float = 0.5,
    max_local_shift: int | None = None,
    color_balance: ColorBalanceMode = "none",
    color_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
    drizzle_scale: float = 1.0,
    drizzle_pixfrac: float = DEFAULT_DRIZZLE_PIXFRAC,
    drizzle_fill_holes: bool = False,
    export_confidence_path: Path | str | None = None,
    confidence_colormap: ConfidenceColormap = "grayscale",
    progress_callback: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> PlanetaryPipelineResult:
    """Ejecuta el pipeline Planetaria/Lunar de extremo a extremo en streaming.

    Etapas:
    1. Apertura en solo lectura del ``.SER`` (con resolución transparente de
       endianness 16-bit) y cálculo en streaming de SHA-256.
    2. Evaluación clásica de nitidez en ``float32`` con paralelización CPU
       acotada y selección del mejor ``keep_percent``.
    3. Alineación 2D por correlación de fase FFT ``float32``/``complex64`` con
       ventana Hann separable respecto al mejor frame.
    4. Apilado por promedio en ``float64`` por bloques de filas con mapa de
       cobertura y normalización ``BGR -> RGB`` si la entrada es ``BGR``.
    5. Exportación de imagen derivada (TIFF o FITS) y archivo ``.provenance.json``.
    """
    t_total_start = time.perf_counter()
    stage_timings: dict[str, float] = {}

    src_path = Path(ser_path)
    out_path = validate_derived_output_path(output_path, source_path=src_path)
    prov_path = validate_derived_output_path(
        _build_provenance_path(out_path),
        source_path=src_path,
    )

    fmt = output_format.strip().lower()
    if fmt not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(
            f"Formato de salida no soportado: {output_format!r}. "
            f"Opciones válidas: {sorted(SUPPORTED_OUTPUT_FORMATS)}."
        )

    align_mode = alignment_mode.strip().lower()
    if align_mode not in VALID_ALIGNMENT_MODES:
        raise ValueError(
            f"alignment_mode inválido: {alignment_mode!r}. "
            f"Opciones válidas: {sorted(VALID_ALIGNMENT_MODES)}."
        )

    cb_mode = color_balance.strip().lower()
    if cb_mode not in VALID_COLOR_BALANCE_MODES:
        raise ValueError(
            f"color_balance inválido: {color_balance!r}. "
            f"Opciones válidas: {sorted(VALID_COLOR_BALANCE_MODES)}."
        )

    d_scale, d_pixfrac = validate_drizzle_params(drizzle_scale, drizzle_pixfrac)
    use_drizzle = d_scale > 1.0
    conf_out_path: Path | None = None
    if export_confidence_path is not None:
        conf_out_path = validate_derived_output_path(
            export_confidence_path,
            source_path=src_path,
        )

    effective_workers = resolve_worker_count(max_workers)
    is_tiff = fmt in ("tiff", "tif")
    effective_bit_depth = bit_depth if bit_depth is not None else (16 if is_tiff else 32)

    _check_cancelled(cancel_check, "init")

    with SerReader(src_path, endian_mode=endian_mode) as reader:
        header = reader.header
        if header.frame_count == 0:
            raise ValueError(f"El archivo SER no contiene frames: {src_path.name}.")

        endian_diag = reader.get_endianness_diagnostics()
        effective_endianness = reader.effective_endianness
        endianness_warning = reader.endianness_warning

        # 1. Hash SHA-256 en streaming y registro base de procedencia
        _check_cancelled(cancel_check, "hash")
        _emit_progress(progress_callback, "hash", 0, 1, f"Calculando SHA-256 de {src_path.name}")
        t_hash = time.perf_counter()
        input_metadata = header.to_metadata_dict()
        input_metadata.update(
            {
                "endian_mode": endian_diag["endian_mode"],
                "header_endianness": endian_diag["header_endianness"],
                "effective_endianness": endian_diag["effective_endianness"],
                "endianness_overridden": endian_diag["endianness_overridden"],
            }
        )
        provenance = ProvenanceRecord.from_input_file(
            src_path,
            input_metadata=input_metadata,
        )
        provenance.add_operation(
            algorithm="ser_stream_decode",
            version=ASTRA_VERSION,
            parameters={
                "endian_mode": endian_diag["endian_mode"],
                "header_little_endian_flag": endian_diag["header_little_endian_flag"],
                "header_endianness": endian_diag["header_endianness"],
                "effective_endianness": endian_diag["effective_endianness"],
                "endianness_overridden": endian_diag["endianness_overridden"],
            },
            warnings=[endianness_warning] if endianness_warning else [],
            metrics={
                "spatial_variation_little_adu": endian_diag["spatial_variation_little_adu"],
                "spatial_variation_big_adu": endian_diag["spatial_variation_big_adu"],
            },
        )
        stage_timings["hash"] = time.perf_counter() - t_hash
        _emit_progress(progress_callback, "hash", 1, 1, "SHA-256 calculado")

        # 2. Evaluación de calidad en streaming (float32 + paralelización acotada)
        _check_cancelled(cancel_check, "quality")
        t_quality = time.perf_counter()
        quality_scores = evaluate_ser_quality(
            reader,
            method=quality_method,
            max_workers=effective_workers,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        selection = select_best_frames(quality_scores, keep_percent)
        stage_timings["quality"] = time.perf_counter() - t_quality

        all_score_values = [q.score for q in quality_scores]
        selected_set = set(selection.selected_indices)
        selected_score_values = [
            q.score for q in quality_scores if q.frame_index in selected_set
        ]
        provenance.add_operation(
            algorithm=f"planetary_quality_{quality_method}",
            version=ASTRA_VERSION,
            parameters={
                "quality_method": quality_method,
                "keep_percent": selection.keep_percent,
                "compute_dtype": "float32",
                "workers": effective_workers,
            },
            metrics={
                "total_frames": selection.total_frames,
                "selected_count": selection.selected_count,
                "discarded_count": selection.discarded_count,
                "reference_index": selection.reference_index,
                "selected_indices": list(selection.selected_indices),
                "discarded_indices": list(selection.discarded_indices),
                "score_min": float(min(all_score_values)),
                "score_max": float(max(all_score_values)),
                "score_mean": float(np.mean(all_score_values)),
                "selected_score_min": float(min(selected_score_values)),
                "selected_score_mean": float(np.mean(selected_score_values)),
            },
        )

        # 3. Preparar referencia FFT (float32/complex64) y apilar en streaming (float64)
        _check_cancelled(cancel_check, "align_stack")
        t_align_stack = time.perf_counter()
        ref_frame = reader.get_frame(selection.reference_index)
        prepared_ref = prepare_phase_reference(
            ref_frame,
            color_id=header.color_id,
            window="tukey" if use_drizzle else "hann",
        )

        shifts: dict[int, ShiftEstimate] = {}
        align_warnings: list[str] = []
        selected_total = selection.selected_count
        mp_diagnostics: MultipointDiagnostics | None = None
        confidence_map: np.ndarray | None = None
        drizzle_metrics: DrizzleMetrics | None = None
        drizzle_warnings: list[str] = []

        if use_drizzle:
            del ref_frame
            drizzle_acc = DrizzleAccumulator(
                header.frame_shape,
                scale=d_scale,
                pixfrac=d_pixfrac,
            )

            for step_num, idx in enumerate(selection.selected_indices, start=1):
                _check_cancelled(cancel_check, "align_stack")
                frame = reader.get_frame(idx)
                if idx == selection.reference_index:
                    shift = ShiftEstimate(dy=0.0, dx=0.0, response=1.0)
                else:
                    shift = estimate_phase_shift_from_prepared(
                        prepared_ref,
                        frame,
                        color_id=header.color_id,
                        subpixel=True,
                    )
                had_overlap = drizzle_acc.add_frame(
                    frame,
                    dy=float(shift.dy),
                    dx=float(shift.dx),
                )
                del frame
                if not had_overlap:
                    align_warnings.append(
                        f"Frame {idx} quedó sin píxeles válidos tras desplazamiento subpíxel "
                        f"({shift.dy:.3f}, {shift.dx:.3f})."
                    )

                shifts[idx] = shift
                _emit_progress(
                    progress_callback,
                    "align_stack",
                    step_num,
                    selected_total,
                    f"Drizzle {d_scale:.1f}x {step_num}/{selected_total} (frame #{idx})",
                )

            del prepared_ref
            drizzle_res = drizzle_acc.finalize(fill_holes=drizzle_fill_holes)
            stacked_image = drizzle_res.image
            coverage_map = drizzle_res.weight_map
            confidence_map = drizzle_res.confidence_map
            drizzle_metrics = drizzle_res.metrics
            drizzle_warnings.extend(drizzle_res.warnings)
            frames_stacked_count = drizzle_acc.frame_count
        elif align_mode == "multipoint":
            mp_stacker = MultipointStreamingStacker(
                ref_frame,
                color_id=header.color_id,
                ap_size=ap_size,
                ap_overlap=ap_overlap,
                max_local_shift=max_local_shift,
            )
            del ref_frame

            for step_num, idx in enumerate(selection.selected_indices, start=1):
                _check_cancelled(cancel_check, "align_stack")
                frame = reader.get_frame(idx)
                is_ref = idx == selection.reference_index
                if is_ref:
                    shift = ShiftEstimate(dy=0, dx=0, response=1.0)
                else:
                    shift = estimate_phase_shift_from_prepared(
                        prepared_ref,
                        frame,
                        color_id=header.color_id,
                    )

                had_overlap = mp_stacker.add_frame(
                    frame,
                    dy_global=shift.dy,
                    dx_global=shift.dx,
                    is_reference=is_ref,
                    cancel_check=cancel_check,
                )
                del frame
                if not had_overlap:
                    align_warnings.append(
                        f"Frame {idx} quedó sin píxeles válidos tras desplazamiento global ({shift.dy}, {shift.dx})."
                    )

                shifts[idx] = shift
                _emit_progress(
                    progress_callback,
                    "align_stack",
                    step_num,
                    selected_total,
                    f"Multipunto ({len(mp_stacker.active_aps)} APs) {step_num}/{selected_total} (frame #{idx})",
                )

            del prepared_ref
            stacked_image, coverage_map, mp_diagnostics = mp_stacker.finalize()
            frames_stacked_count = mp_stacker.frame_count
        else:
            del ref_frame
            stacker = StreamingMeanStacker(header.frame_shape)

            for step_num, idx in enumerate(selection.selected_indices, start=1):
                _check_cancelled(cancel_check, "align_stack")
                frame = reader.get_frame(idx)
                if idx == selection.reference_index:
                    shift = ShiftEstimate(dy=0, dx=0, response=1.0)
                    stacker.add_frame(frame)
                else:
                    shift = estimate_phase_shift_from_prepared(
                        prepared_ref,
                        frame,
                        color_id=header.color_id,
                    )
                    had_overlap = stacker.add_shifted_frame(frame, shift.dy, shift.dx)
                    if not had_overlap:
                        align_warnings.append(
                            f"Frame {idx} quedó sin píxeles válidos tras desplazamiento ({shift.dy}, {shift.dx})."
                        )
                del frame

                shifts[idx] = shift
                _emit_progress(
                    progress_callback,
                    "align_stack",
                    step_num,
                    selected_total,
                    f"Alineado y apilado {step_num}/{selected_total} (frame #{idx})",
                )

            del prepared_ref
            stacked_image, coverage_map = stacker.finalize()
            frames_stacked_count = stacker.frame_count

        stage_timings["align_stack"] = time.perf_counter() - t_align_stack

    # Normalización BGR -> RGB in-place en el acumulador derivado
    channel_order_converted: str | None = None
    if header.color_id is SerColorId.BGR:
        stacked_image, channel_order_converted = normalize_channel_order_to_rgb(
            stacked_image,
            source_color_order="BGR",
        )

    # Balance de canales / blancos opcional y explícito (por defecto "none")
    native_max_value = float((1 << header.pixel_depth_per_plane) - 1)
    stacked_image, cb_result = apply_color_balance(
        stacked_image,
        mode=cb_mode,  # type: ignore[arg-type]
        manual_gains=color_gains,
        max_value=native_max_value,
    )

    dy_values = [s.dy for s in shifts.values()]
    dx_values = [s.dx for s in shifts.values()]
    align_params: dict[str, Any] = {
        "alignment_mode": align_mode,
        "reference_index": selection.reference_index,
        "window": "hann_separable_1d",
        "compute_dtype": "float32",
        "spectrum_dtype": "complex64",
        "border_mode": "zero_masked_no_wrap",
    }
    if use_drizzle:
        align_params["subpixel"] = True
        align_params["subpixel_method"] = "local_dft_parabolic"
    align_metrics: dict[str, Any] = {
        "aligned_count": len(shifts),
        "dy_min": float(min(dy_values)) if use_drizzle else int(min(dy_values)),
        "dy_max": float(max(dy_values)) if use_drizzle else int(max(dy_values)),
        "dx_min": float(min(dx_values)) if use_drizzle else int(min(dx_values)),
        "dx_max": float(max(dx_values)) if use_drizzle else int(max(dx_values)),
        "shifts": {
            str(idx): {"dy": est.dy, "dx": est.dx, "response": est.response}
            for idx, est in shifts.items()
        },
    }
    if mp_diagnostics is not None:
        align_params.update(
            {
                "ap_size": mp_diagnostics.ap_size,
                "ap_overlap": mp_diagnostics.ap_overlap,
                "max_local_shift": mp_diagnostics.max_local_shift,
            }
        )
        align_metrics.update(mp_diagnostics.to_dict())
        if mp_diagnostics.active_ap_count == 0:
            align_warnings.append(
                "No se detectaron APs con señal suficiente; se aplicó apilado global de respaldo."
            )

    provenance.add_operation(
        algorithm=(
            "planetary_align_phase_correlation_subpixel_fft"
            if use_drizzle
            else (
                "planetary_align_multipoint_fft"
                if align_mode == "multipoint"
                else "planetary_align_phase_correlation_fft"
            )
        ),
        version=ASTRA_VERSION,
        parameters=align_params,
        warnings=align_warnings,
        metrics=align_metrics,
    )

    if use_drizzle and drizzle_metrics is not None:
        stack_params: dict[str, Any] = {
            "alignment_mode": align_mode,
            "accumulator_dtype": "float64",
            "coverage_normalization": True,
            "variance_estimator": "weighted_welford_float64",
            "drizzle_scale": d_scale,
            "drizzle_pixfrac": d_pixfrac,
            "drizzle_fill_holes": bool(drizzle_fill_holes),
        }
        if channel_order_converted is not None:
            stack_params["channel_order_converted"] = channel_order_converted

        stack_metrics = drizzle_metrics.to_dict()
        stack_metrics["frames_stacked"] = frames_stacked_count

        provenance.add_operation(
            algorithm="planetary_stack_drizzle_float64",
            version=ASTRA_VERSION,
            parameters=stack_params,
            warnings=drizzle_warnings,
            metrics=stack_metrics,
        )
    else:
        zero_coverage_pixels = int(np.count_nonzero(coverage_map == 0))
        partial_coverage_pixels = int(
            np.count_nonzero((coverage_map > 0) & (coverage_map < selection.selected_count))
        )
        stack_warnings: list[str] = []
        if zero_coverage_pixels > 0:
            stack_warnings.append(
                f"{zero_coverage_pixels} píxeles con cobertura 0 (sin contribución de ningún frame)."
            )

        stack_params = {
            "alignment_mode": align_mode,
            "accumulator_dtype": "float64",
            "coverage_normalization": True,
        }
        if align_mode == "multipoint":
            stack_params["ap_apodization"] = "raised_cosine_2d_sin2"
        if channel_order_converted is not None:
            stack_params["channel_order_converted"] = channel_order_converted

        provenance.add_operation(
            algorithm=(
                "planetary_stack_multipoint_float64"
                if align_mode == "multipoint"
                else "planetary_stack_streaming_mean_float64"
            ),
            version=ASTRA_VERSION,
            parameters=stack_params,
            warnings=stack_warnings,
            metrics={
                "frames_stacked": frames_stacked_count,
                "coverage_min": int(np.min(coverage_map)),
                "coverage_max": int(np.max(coverage_map)),
                "coverage_mean": float(np.mean(coverage_map)),
                "partial_coverage_pixels": partial_coverage_pixels,
                "zero_coverage_pixels": zero_coverage_pixels,
            },
        )

    if cb_mode != "none":
        provenance.add_operation(
            algorithm="planetary_color_balance",
            version=ASTRA_VERSION,
            parameters=cb_result.to_dict(),
            warnings=[cb_result.warning] if cb_result.warning else [],
        )

    # 4. Exportar imagen derivada (ya en RGB si provenía de BGR) y JSON de procedencia
    _check_cancelled(cancel_check, "export")
    _emit_progress(progress_callback, "export", 0, 2, f"Exportando {out_path.name}")
    t_export = time.perf_counter()

    algo_tag = (
        f"planetary_drizzle_{d_scale:.1f}x_v0.2"
        if use_drizzle
        else "planetary_baseline_v0.1"
    )
    export_metadata: dict[str, Any] = {
        "algorithm": algo_tag,
        "keep_percent": selection.keep_percent,
        "frames_stacked": selection.selected_count,
        "source_sha256": provenance.input_sha256,
        "output_bit_depth": effective_bit_depth,
        "effective_endianness": effective_endianness,
    }
    if use_drizzle:
        export_metadata["drizzle_scale"] = d_scale
        export_metadata["drizzle_pixfrac"] = d_pixfrac
    if channel_order_converted is not None:
        export_metadata["channel_order_converted"] = channel_order_converted

    saved_output: Path | None = None
    saved_confidence: Path | None = None
    try:
        if is_tiff:
            saved_output = export_tiff(
                stacked_image,
                out_path,
                bit_depth=effective_bit_depth,
                input_bit_depth=header.pixel_depth_per_plane,
                source_color_order="RGB",
                source_path=src_path,
                metadata=export_metadata,
            )
            export_algo = "export_tiff"
        else:
            extra_cards: dict[str, Any] = {}
            if channel_order_converted is not None:
                extra_cards["CHORDER"] = ("RGB", "Converted from BGR->RGB on export")
            if use_drizzle:
                extra_cards["DRZSCALE"] = (float(d_scale), "Drizzle scale factor")
                extra_cards["DRZPIXFR"] = (float(d_pixfrac), "Drizzle pixfrac parameter")
            saved_output = export_fits(
                stacked_image,
                out_path,
                bit_depth=effective_bit_depth,
                input_bit_depth=header.pixel_depth_per_plane,
                source_color_order="RGB",
                source_path=src_path,
                algorithm=algo_tag,
                keep_percent=selection.keep_percent,
                source_sha256=provenance.input_sha256,
                extra_cards=extra_cards,
            )
            export_algo = "export_fits"

        if conf_out_path is not None and confidence_map is not None:
            saved_confidence = export_confidence_map(
                confidence_map,
                conf_out_path,
                colormap=confidence_colormap,
                source_path=src_path,
                metadata=drizzle_metrics.to_dict() if drizzle_metrics is not None else None,
            )

        _emit_progress(progress_callback, "export", 1, 2, f"Imagen guardada: {saved_output.name}")
        _check_cancelled(cancel_check, "export")

        export_params: dict[str, Any] = {
            "output_format": "tiff" if is_tiff else "fits",
            "bit_depth": effective_bit_depth,
            "output_name": saved_output.name,
            "lossless": True,
            "color_balance_mode": cb_result.mode,
            "color_gains": [cb_result.gain_r, cb_result.gain_g, cb_result.gain_b],
        }
        if channel_order_converted is not None:
            export_params["channel_order_converted"] = channel_order_converted
        if saved_confidence is not None:
            export_params["confidence_output_name"] = saved_confidence.name
            export_params["confidence_colormap"] = confidence_colormap

        provenance.add_operation(
            algorithm=export_algo,
            version=ASTRA_VERSION,
            parameters=export_params,
        )
        saved_provenance = provenance.save_json(prov_path)
    except PipelineCancelledError:
        if saved_output is not None and saved_output.exists():
            saved_output.unlink(missing_ok=True)
        if saved_confidence is not None and saved_confidence.exists():
            saved_confidence.unlink(missing_ok=True)
        if prov_path.exists():
            prov_path.unlink(missing_ok=True)
        raise

    stage_timings["export"] = time.perf_counter() - t_export
    stage_timings["total"] = time.perf_counter() - t_total_start
    _emit_progress(progress_callback, "export", 2, 2, f"Procedencia guardada: {saved_provenance.name}")

    return PlanetaryPipelineResult(
        output_path=saved_output,
        provenance_path=saved_provenance,
        stacked_image=stacked_image,
        coverage_map=coverage_map,
        quality_scores=tuple(quality_scores),
        selection=selection,
        shifts=shifts,
        provenance=provenance,
        stage_timings=stage_timings,
        effective_endianness=effective_endianness,
        endianness_warning=endianness_warning,
        channel_order_converted=channel_order_converted,
        multipoint_diagnostics=mp_diagnostics,
        color_balance=cb_result,
        confidence_map=confidence_map,
        drizzle_metrics=drizzle_metrics,
        confidence_output_path=saved_confidence,
    )
