"""Motor de superresolución multiframe / Drizzle subpíxel y mapas de confianza.

Implementa el algoritmo clásico de Fruchter & Hook (2002) adaptado al apilado
planetario y lunar en streaming:

- Factores de escala soportados: ``1.0``, ``1.5`` y ``2.0``.
- Parámetro ``pixfrac`` configurable en ``(0.0, 1.0]`` (recomendado ``0.75``).
- Acumulación vectorizada separable en ``float64`` por franjas de filas de
  salida para mantener acotado el pico de RAM incluso en capturas >20 MP.
- Seguimiento de varianza temporal por píxel mediante algoritmo de Welford
  ponderado (West, 1979) para generar un mapa de confianza ``float32`` en
  ``[0.0, 1.0]``.
- Protección explícita contra huecos (``weight == 0``): nunca inventa señal en
  silencio; deja constancia en ``weight_map``, ``confidence_map`` y metadatos.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from astra_core.io.export import export_png, export_tiff

SUPPORTED_DRIZZLE_SCALES: tuple[float, ...] = (1.0, 1.5, 2.0)
DEFAULT_DRIZZLE_PIXFRAC: float = 0.75
_OUTPUT_STRIP_ROWS: int = 512
_MEMORY_WARNING_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GiB

ConfidenceColormap = Literal["grayscale", "heatmap"]
VALID_CONFIDENCE_COLORMAPS = frozenset({"grayscale", "heatmap"})

# Paleta científica perceptualmente ordenada (estilo inferno/viridis simplificado)
# definida por 6 puntos de control en [0, 1] -> RGB [0, 255] sin dependencias externas.
_HEATMAP_STOPS = np.array(
    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    dtype=np.float64,
)
_HEATMAP_RGB = np.array(
    [
        [12.0, 8.0, 38.0],      # 0.0: azul índigo muy oscuro (sin cobertura / muy baja)
        [87.0, 16.0, 110.0],    # 0.2: púrpura
        [188.0, 55.0, 84.0],    # 0.4: magenta/carmesí
        [249.0, 142.0, 9.0],    # 0.6: naranja
        [252.0, 210.0, 37.0],   # 0.8: amarillo brillante
        [252.0, 255.0, 164.0],  # 1.0: amarillo crema de máxima confianza
    ],
    dtype=np.float64,
)


def validate_drizzle_params(scale: float, pixfrac: float) -> tuple[float, float]:
    """Valida ``scale`` (1.0, 1.5 o 2.0) y ``pixfrac`` en ``(0.0, 1.0]``."""
    scale_f = float(scale)
    matched_scale: float | None = None
    for allowed in SUPPORTED_DRIZZLE_SCALES:
        if abs(scale_f - allowed) <= 1e-9:
            matched_scale = allowed
            break
    if matched_scale is None:
        raise ValueError(
            f"drizzle_scale no soportado: {scale!r}. "
            f"Valores permitidos: {SUPPORTED_DRIZZLE_SCALES}."
        )

    pixfrac_f = float(pixfrac)
    if not np.isfinite(pixfrac_f) or pixfrac_f <= 0.0 or pixfrac_f > 1.0:
        raise ValueError(
            f"drizzle_pixfrac debe estar en (0.0, 1.0], recibido: {pixfrac!r}."
        )

    return matched_scale, pixfrac_f


def compute_drizzle_output_shape(
    input_shape: tuple[int, ...],
    scale: float,
) -> tuple[int, ...]:
    """Calcula la forma de salida ``(H_out, W_out[, C])`` para un factor Drizzle."""
    if len(input_shape) not in (2, 3):
        raise ValueError(
            f"Forma de frame no soportada para Drizzle: {input_shape} (esperado 2D o 3D)."
        )
    scale_v, _ = validate_drizzle_params(scale, DEFAULT_DRIZZLE_PIXFRAC)
    h_in, w_in = input_shape[:2]
    if h_in <= 0 or w_in <= 0:
        raise ValueError(f"Dimensiones de entrada inválidas: {input_shape}.")
    h_out = int(round(h_in * scale_v))
    w_out = int(round(w_in * scale_v))
    if len(input_shape) == 3:
        return (h_out, w_out, input_shape[2])
    return (h_out, w_out)


def estimate_drizzle_memory_bytes(
    input_shape: tuple[int, ...],
    scale: float,
) -> int:
    """Estima la memoria RAM requerida por los acumuladores persistentes de Drizzle.

    Incluye ``signal_sum`` (float64), ``weight_map`` (float64), ``mean_lum``
    (float64), ``m2_lum`` (float64) y ``confidence_map`` (float32).
    """
    out_shape = compute_drizzle_output_shape(input_shape, scale)
    h_out, w_out = out_shape[:2]
    channels = out_shape[2] if len(out_shape) == 3 else 1
    pixels = h_out * w_out
    # signal_sum (C * 8) + weight_map (8) + mean_lum (8) + m2_lum (8) + confidence (4)
    return int(pixels * (channels * 8 + 28))


def _compute_1d_drizzle_overlaps(
    n_in: int,
    n_out: int,
    shift: float,
    scale: float,
    pixfrac: float,
    *,
    offset_in: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Calcula los solapamientos 1D exactos de cada gota ``pixfrac`` sobre la malla de salida.

    Como ``scale >= 1.0`` y ``pixfrac <= 1.0``, cada gota de ancho ``pixfrac * scale <= 2.0``
    solapa a lo sumo 3 píxeles consecutivos de salida y los índices ``out_idx``
    son estrictamente crecientes en cada pase ``k in (0, 1, 2)`` (cero colisiones).
    """
    idx_in = np.arange(n_in, dtype=np.int64)
    centers_in = (idx_in.astype(np.float64) + float(offset_in)) + 0.5 + float(shift)
    half_drop = 0.5 * pixfrac
    u_min = (centers_in - half_drop) * scale
    u_max = (centers_in + half_drop) * scale
    base = np.floor(u_min).astype(np.int64)

    passes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for k in (0, 1, 2):
        out_idx = base + k
        ov = np.minimum(u_max, out_idx.astype(np.float64) + 1.0) - np.maximum(
            u_min, out_idx.astype(np.float64)
        )
        valid = (out_idx >= 0) & (out_idx < n_out) & (ov > 1e-12)
        if np.any(valid):
            passes.append((idx_in[valid], out_idx[valid], ov[valid]))
    return passes


def _frame_strip_luminance(sig_strip: np.ndarray) -> np.ndarray:
    """Luminancia escalar ``float64`` de una franja acumulada 2D o 3D."""
    if sig_strip.ndim == 2:
        return sig_strip
    if sig_strip.shape[2] == 3:
        return (
            0.299 * sig_strip[:, :, 0]
            + 0.587 * sig_strip[:, :, 1]
            + 0.114 * sig_strip[:, :, 2]
        )
    return np.mean(sig_strip, axis=2)


@dataclass(frozen=True, slots=True)
class DrizzleMetrics:
    """Métricas resumen de Drizzle y confianza para ``.provenance.json``."""

    drizzle_scale: float
    drizzle_pixfrac: float
    min_coverage: float
    median_coverage: float
    max_coverage: float
    zero_weight_pixels: int
    zero_weight_fraction: float
    mean_confidence: float
    holes_filled: bool
    holes_filled_count: int
    frame_count: int
    output_shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serializa las métricas a diccionario compatible con JSON."""
        return {
            "drizzle_scale": float(self.drizzle_scale),
            "drizzle_pixfrac": float(self.drizzle_pixfrac),
            "min_coverage": float(self.min_coverage),
            "median_coverage": float(self.median_coverage),
            "max_coverage": float(self.max_coverage),
            "zero_weight_pixels": int(self.zero_weight_pixels),
            "zero_weight_fraction": float(self.zero_weight_fraction),
            "mean_confidence": float(self.mean_confidence),
            "holes_filled": bool(self.holes_filled),
            "holes_filled_count": int(self.holes_filled_count),
            "frame_count": int(self.frame_count),
            "output_shape": list(self.output_shape),
        }


@dataclass(frozen=True, slots=True)
class DrizzleResult:
    """Resultado completo de la acumulación Drizzle multiframe."""

    image: np.ndarray
    weight_map: np.ndarray
    variance_map: np.ndarray
    confidence_map: np.ndarray
    metrics: DrizzleMetrics
    warnings: tuple[str, ...] = ()


def compute_confidence_map(
    weight_map: np.ndarray,
    variance_map: np.ndarray,
) -> np.ndarray:
    """Calcula el mapa de confianza normalizado ``[0.0, 1.0]`` en ``float32``.

    Combina dos factores físicos observables:
    1. **Cobertura efectiva:** ``weight_map`` normalizado frente a la mediana de
       cobertura de los píxeles válidos (penaliza bordes sin solapamiento completo
       y asigna ``0.0`` exacto a huecos con ``weight == 0``).
    2. **Consistencia temporal:** a partir de la desviación estándar ponderada
       ``sqrt(variance_map)``, penaliza suavemente píxeles con dispersión anómala
       por encima de ``mediana + 2 * MAD`` (seeing extremo, rayos cósmicos o
       artefactos de alineación) sin castigar el ruido fotónico normal.
    """
    w = np.asarray(weight_map, dtype=np.float64)
    v = np.asarray(variance_map, dtype=np.float64)
    if w.shape != v.shape or w.ndim != 2:
        raise ValueError(
            f"weight_map {w.shape} y variance_map {v.shape} deben ser 2D con la misma forma."
        )

    valid = w > 0.0
    if not np.any(valid):
        return np.zeros(w.shape, dtype=np.float32)

    valid_weights = w[valid]
    median_cov = float(np.median(valid_weights))
    if median_cov <= 0.0:
        return np.zeros(w.shape, dtype=np.float32)

    cov_conf = np.zeros(w.shape, dtype=np.float64)
    cov_conf[valid] = np.clip(valid_weights / median_cov, 0.0, 1.0)

    std_valid = np.sqrt(np.maximum(v[valid], 0.0))
    med_std = float(np.median(std_valid))
    mad_std = 1.4826 * float(np.median(np.abs(std_valid - med_std)))

    consistency_conf = np.ones(w.shape, dtype=np.float64)
    if med_std > 0.0 or mad_std > 0.0:
        threshold = med_std + 2.0 * mad_std if mad_std > 0.0 else med_std * 1.5
        scale_denom = max(3.0 * mad_std, 0.5 * med_std, 1e-6)
        excess = np.maximum(0.0, std_valid - threshold)
        consistency_conf[valid] = 1.0 / (1.0 + (excess / scale_denom) ** 2)

    confidence = np.clip(cov_conf * consistency_conf, 0.0, 1.0)
    confidence[~valid] = 0.0
    return confidence.astype(np.float32)


def _fill_zero_weight_holes_from_neighbors(
    image: np.ndarray,
    weight_map: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Rellena píxeles con ``weight == 0`` usando promedio ponderado de vecinos 3×3 válidos.

    Se ejecuta únicamente cuando el llamador solicita ``fill_holes=True`` de
    forma explícita. No altera ``weight_map`` ni ``confidence_map`` (que siguen
    marcando ``0.0`` en dichos píxeles para total trazabilidad científica).
    """
    holes = weight_map <= 0.0
    total_holes = int(np.count_nonzero(holes))
    if total_holes == 0:
        return image, 0

    out = image.copy()
    valid_w = np.where(holes, 0.0, weight_map)
    is_3d = out.ndim == 3

    # Hasta 2 pasadas de vecindad 3×3 para cubrir huecos aislados de 1–2 px
    remaining = holes.copy()
    filled_count = 0
    for _ in range(2):
        if not np.any(remaining):
            break
        w_pad = np.pad(valid_w, 1, mode="constant", constant_values=0.0)
        if is_3d:
            img_pad = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
            num = np.zeros_like(out)
        else:
            img_pad = np.pad(out, 1, mode="constant", constant_values=0.0)
            num = np.zeros_like(out)
        den = np.zeros(weight_map.shape, dtype=np.float64)

        for dy in (-1, 0, 1):
            sy = slice(1 + dy, 1 + dy + weight_map.shape[0])
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sx = slice(1 + dx, 1 + dx + weight_map.shape[1])
                nw = w_pad[sy, sx]
                den += nw
                if is_3d:
                    num += img_pad[sy, sx, :] * nw[:, :, np.newaxis]
                else:
                    num += img_pad[sy, sx] * nw

        fillable = remaining & (den > 0.0)
        newly_filled = int(np.count_nonzero(fillable))
        if newly_filled == 0:
            break
        if is_3d:
            out[fillable] = num[fillable] / den[fillable, np.newaxis]
        else:
            out[fillable] = num[fillable] / den[fillable]
        valid_w[fillable] = den[fillable] / 8.0
        remaining[fillable] = False
        filled_count += newly_filled

    return out, filled_count


class DrizzleAccumulator:
    """Acumulador Drizzle multiframe en streaming (Fruchter & Hook, 2002).

    Mantiene acumuladores ``float64`` (``signal_sum``, ``weight_map`` y estado de
    Welford ponderado para varianza temporal) y acumula cada frame o parche local
    por franjas de filas de salida para minimizar picos de memoria.
    """

    def __init__(
        self,
        input_shape: tuple[int, ...],
        *,
        scale: float = 2.0,
        pixfrac: float = DEFAULT_DRIZZLE_PIXFRAC,
    ) -> None:
        self._scale, self._pixfrac = validate_drizzle_params(scale, pixfrac)
        self._input_shape = tuple(int(d) for d in input_shape)
        self._output_shape = compute_drizzle_output_shape(self._input_shape, self._scale)
        self._estimated_memory_bytes = estimate_drizzle_memory_bytes(
            self._input_shape, self._scale
        )

        self._warnings: list[str] = []
        if self._estimated_memory_bytes >= _MEMORY_WARNING_BYTES:
            gib = self._estimated_memory_bytes / (1024.0**3)
            self._warnings.append(
                f"Drizzle {self._scale:.1f}x sobre {self._input_shape[1]}x{self._input_shape[0]} "
                f"requiere ~{gib:.2f} GiB de RAM para acumuladores float64."
            )

        h_out, w_out = self._output_shape[:2]
        self._signal_sum = np.zeros(self._output_shape, dtype=np.float64)
        self._weight_map = np.zeros((h_out, w_out), dtype=np.float64)
        self._mean_lum = np.zeros((h_out, w_out), dtype=np.float64)
        self._m2_lum = np.zeros((h_out, w_out), dtype=np.float64)
        self._frame_count = 0

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def pixfrac(self) -> float:
        return self._pixfrac

    @property
    def input_shape(self) -> tuple[int, ...]:
        return self._input_shape

    @property
    def output_shape(self) -> tuple[int, ...]:
        return self._output_shape

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def estimated_memory_bytes(self) -> int:
        return self._estimated_memory_bytes

    @property
    def signal_sum(self) -> np.ndarray:
        return self._signal_sum

    @property
    def weight_map(self) -> np.ndarray:
        return self._weight_map

    def add_frame(
        self,
        frame: np.ndarray,
        dy: float,
        dx: float,
        *,
        frame_weight: float = 1.0,
        region_offset: tuple[int, int] = (0, 0),
        spatial_weight: np.ndarray | None = None,
    ) -> bool:
        """Proyecta un frame (o parche local AP) en la malla Drizzle de alta resolución.

        Parámetros:
            frame: Array 2D ``(H, W)`` o 3D ``(H, W, C)``.
            dy, dx: Desplazamiento correctivo subpíxel en píxeles de entrada
                (misma convención que ``apply_shift``: ``(y, x) -> (y + dy, x + dx)``).
            frame_weight: Peso escalar positivo del frame (por defecto ``1.0``).
            region_offset: ``(y0, x0)`` opcional en coordenadas de entrada para
                acumular parches locales/APs sobre la malla global.
            spatial_weight: Ventana opcional 2D ``(H_patch, W_patch)`` de pesos
                espaciales (por ejemplo apodización ``sin²`` para APs).

        Devuelve ``True`` si el frame aportó al menos un píxel válido a la malla.
        """
        fw = float(frame_weight)
        if not np.isfinite(fw) or fw <= 0.0:
            raise ValueError(f"frame_weight debe ser finito y > 0, recibido: {frame_weight!r}.")

        arr = np.asarray(frame)
        is_3d = len(self._input_shape) == 3
        if arr.ndim != len(self._input_shape):
            raise ValueError(
                f"Dimensionalidad inconsistente: esperado {len(self._input_shape)}D, "
                f"recibido {arr.ndim}D ({arr.shape})."
            )
        if is_3d and arr.shape[2] != self._input_shape[2]:
            raise ValueError(
                f"Número de canales inconsistente: esperado {self._input_shape[2]}, "
                f"recibido {arr.shape[2]}."
            )

        y_off, x_off = int(region_offset[0]), int(region_offset[1])
        if y_off == 0 and x_off == 0 and spatial_weight is None:
            if arr.shape != self._input_shape:
                raise ValueError(
                    f"Forma de frame inconsistente: esperado {self._input_shape}, "
                    f"recibido {arr.shape}."
                )

        if spatial_weight is not None:
            sw = np.asarray(spatial_weight, dtype=np.float64)
            if sw.shape != arr.shape[:2]:
                raise ValueError(
                    f"spatial_weight {sw.shape} no coincide con la forma espacial {arr.shape[:2]}."
                )
        else:
            sw = None

        h_patch, w_patch = arr.shape[:2]
        h_out, w_out = self._output_shape[:2]

        x_passes = _compute_1d_drizzle_overlaps(
            w_patch, w_out, float(dx), self._scale, self._pixfrac, offset_in=x_off
        )
        y_passes = _compute_1d_drizzle_overlaps(
            h_patch, h_out, float(dy), self._scale, self._pixfrac, offset_in=y_off
        )
        if not x_passes or not y_passes:
            self._frame_count += 1
            return False

        min_out_y = min(int(out_y[0]) for _, out_y, _ in y_passes)
        max_out_y = max(int(out_y[-1]) for _, out_y, _ in y_passes) + 1

        contributed = False
        for oy_start in range(min_out_y, max_out_y, _OUTPUT_STRIP_ROWS):
            oy_end = min(max_out_y, oy_start + _OUTPUT_STRIP_ROWS)
            strip_h = oy_end - oy_start

            # Filtrar pases Y que caen dentro de la franja [oy_start, oy_end)
            strip_y_passes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            y_in_min = h_patch
            y_in_max = 0
            for in_y, out_y, wy in y_passes:
                sel = (out_y >= oy_start) & (out_y < oy_end)
                if np.any(sel):
                    sy_in = in_y[sel]
                    sy_out = out_y[sel] - oy_start
                    sy_w = wy[sel]
                    strip_y_passes.append((sy_in, sy_out, sy_w))
                    y_in_min = min(y_in_min, int(sy_in[0]))
                    y_in_max = max(y_in_max, int(sy_in[-1]) + 1)

            if not strip_y_passes:
                continue

            sub_h = y_in_max - y_in_min
            sub_frame = arr[y_in_min:y_in_max].astype(np.float64, copy=False)
            if sw is not None:
                sub_sw = sw[y_in_min:y_in_max]
                if is_3d:
                    sub_frame = sub_frame * sub_sw[:, :, np.newaxis]
                else:
                    sub_frame = sub_frame * sub_sw
            else:
                sub_sw = None

            # Paso separable 1: Drizzle en X sobre las filas de entrada requeridas
            if is_3d:
                temp_sig = np.zeros((sub_h, w_out, self._input_shape[2]), dtype=np.float64)
            else:
                temp_sig = np.zeros((sub_h, w_out), dtype=np.float64)
            temp_w = np.zeros((sub_h, w_out), dtype=np.float64)

            for in_x, out_x, wx in x_passes:
                if is_3d:
                    temp_sig[:, out_x, :] += sub_frame[:, in_x, :] * wx[np.newaxis, :, np.newaxis]
                else:
                    temp_sig[:, out_x] += sub_frame[:, in_x] * wx[np.newaxis, :]
                if sub_sw is None:
                    temp_w[:, out_x] += wx[np.newaxis, :]
                else:
                    temp_w[:, out_x] += sub_sw[:, in_x] * wx[np.newaxis, :]

            # Paso separable 2: Drizzle en Y hacia la franja de salida [oy_start, oy_end)
            if is_3d:
                strip_sig = np.zeros((strip_h, w_out, self._input_shape[2]), dtype=np.float64)
            else:
                strip_sig = np.zeros((strip_h, w_out), dtype=np.float64)
            strip_w = np.zeros((strip_h, w_out), dtype=np.float64)

            for sy_in, sy_out, sy_w in strip_y_passes:
                rel_in = sy_in - y_in_min
                if is_3d:
                    strip_sig[sy_out, :, :] += (
                        temp_sig[rel_in, :, :] * sy_w[:, np.newaxis, np.newaxis]
                    )
                else:
                    strip_sig[sy_out, :] += temp_sig[rel_in, :] * sy_w[:, np.newaxis]
                strip_w[sy_out, :] += temp_w[rel_in, :] * sy_w[:, np.newaxis]

            if fw != 1.0:
                strip_sig *= fw
                strip_w *= fw

            active = strip_w > 0.0
            if not np.any(active):
                continue

            contributed = True
            # Actualizar señal, cobertura y varianza temporal ponderada (Welford)
            dst_sig = self._signal_sum[oy_start:oy_end]
            dst_w = self._weight_map[oy_start:oy_end]
            dst_mean = self._mean_lum[oy_start:oy_end]
            dst_m2 = self._m2_lum[oy_start:oy_end]

            w_new_vals = strip_w[active]
            old_w_vals = dst_w[active]
            tot_w_vals = old_w_vals + w_new_vals

            frame_lum = _frame_strip_luminance(strip_sig)[active] / w_new_vals
            old_mean_vals = dst_mean[active]
            delta = frame_lum - old_mean_vals
            new_mean_vals = old_mean_vals + (w_new_vals / tot_w_vals) * delta
            dst_mean[active] = new_mean_vals
            dst_m2[active] += w_new_vals * delta * (frame_lum - new_mean_vals)

            dst_sig += strip_sig
            dst_w += strip_w

        self._frame_count += 1
        return contributed

    def finalize(self, *, fill_holes: bool = False) -> DrizzleResult:
        """Normaliza los acumuladores, calcula varianza y mapa de confianza."""
        if self._frame_count == 0:
            raise ValueError("No se ha agregado ningún frame al acumulador Drizzle.")

        h_out, w_out = self._output_shape[:2]
        is_3d = len(self._output_shape) == 3

        image = np.zeros(self._output_shape, dtype=np.float64)
        variance_map = np.zeros((h_out, w_out), dtype=np.float64)

        for y0 in range(0, h_out, _OUTPUT_STRIP_ROWS):
            y1 = min(h_out, y0 + _OUTPUT_STRIP_ROWS)
            w_chunk = self._weight_map[y0:y1]
            sig_chunk = self._signal_sum[y0:y1]
            m2_chunk = self._m2_lum[y0:y1]
            valid = w_chunk > 0.0
            if np.all(valid):
                if is_3d:
                    image[y0:y1] = sig_chunk / w_chunk[:, :, np.newaxis]
                else:
                    image[y0:y1] = sig_chunk / w_chunk
                variance_map[y0:y1] = np.maximum(m2_chunk / w_chunk, 0.0)
            elif np.any(valid):
                if is_3d:
                    image[y0:y1][valid] = sig_chunk[valid] / w_chunk[valid, np.newaxis]
                else:
                    image[y0:y1][valid] = sig_chunk[valid] / w_chunk[valid]
                variance_map[y0:y1][valid] = np.maximum(m2_chunk[valid] / w_chunk[valid], 0.0)

        weight_copy = self._weight_map.copy()
        confidence_map = compute_confidence_map(weight_copy, variance_map)

        zero_weight_pixels = int(np.count_nonzero(weight_copy <= 0.0))
        total_pixels = int(h_out * w_out)
        zero_weight_fraction = float(zero_weight_pixels / total_pixels) if total_pixels > 0 else 0.0

        warnings = list(self._warnings)
        holes_filled_count = 0
        if zero_weight_pixels > 0:
            if fill_holes:
                image, holes_filled_count = _fill_zero_weight_holes_from_neighbors(
                    image, weight_copy
                )
                warnings.append(
                    f"Drizzle detectó {zero_weight_pixels} píxeles sin cobertura (weight==0, "
                    f"{zero_weight_fraction * 100.0:.3f}%); se rellenaron {holes_filled_count} "
                    "por vecindad 3x3 (fill_holes=True) manteniendo confidence_map=0.0."
                )
            else:
                warnings.append(
                    f"Drizzle detectó {zero_weight_pixels} píxeles sin cobertura (weight==0, "
                    f"{zero_weight_fraction * 100.0:.3f}%); marcados explícitamente con 0.0 "
                    "en weight_map y confidence_map sin rellenar señal."
                )

        metrics = DrizzleMetrics(
            drizzle_scale=self._scale,
            drizzle_pixfrac=self._pixfrac,
            min_coverage=float(np.min(weight_copy)),
            median_coverage=float(np.median(weight_copy)),
            max_coverage=float(np.max(weight_copy)),
            zero_weight_pixels=zero_weight_pixels,
            zero_weight_fraction=zero_weight_fraction,
            mean_confidence=float(np.mean(confidence_map, dtype=np.float64)),
            holes_filled=bool(fill_holes and holes_filled_count > 0),
            holes_filled_count=holes_filled_count,
            frame_count=self._frame_count,
            output_shape=self._output_shape,
        )

        return DrizzleResult(
            image=image,
            weight_map=weight_copy,
            variance_map=variance_map,
            confidence_map=confidence_map,
            metrics=metrics,
            warnings=tuple(warnings),
        )


def drizzle_accumulate(
    frames: Sequence[np.ndarray],
    shifts: Sequence[tuple[float, float]],
    *,
    scale: float = 2.0,
    pixfrac: float = DEFAULT_DRIZZLE_PIXFRAC,
    frame_weights: Sequence[float] | None = None,
    fill_holes: bool = False,
) -> DrizzleResult:
    """Función de alto nivel para acumular una secuencia de frames mediante Drizzle."""
    if not frames:
        raise ValueError("La secuencia de frames para Drizzle está vacía.")
    if len(frames) != len(shifts):
        raise ValueError(
            f"Número de frames ({len(frames)}) distinto al número de desplazamientos ({len(shifts)})."
        )
    if frame_weights is not None and len(frame_weights) != len(frames):
        raise ValueError(
            f"Número de pesos ({len(frame_weights)}) distinto al número de frames ({len(frames)})."
        )

    first = np.asarray(frames[0])
    acc = DrizzleAccumulator(first.shape, scale=scale, pixfrac=pixfrac)
    for idx, (frame, (dy, dx)) in enumerate(zip(frames, shifts, strict=True)):
        fw = 1.0 if frame_weights is None else float(frame_weights[idx])
        acc.add_frame(frame, dy=float(dy), dx=float(dx), frame_weight=fw)
    return acc.finalize(fill_holes=fill_holes)


def render_confidence_heatmap(confidence_map: np.ndarray) -> np.ndarray:
    """Convierte un mapa de confianza ``[0.0, 1.0]`` a imagen RGB ``uint8`` científica."""
    conf = np.clip(np.asarray(confidence_map, dtype=np.float64), 0.0, 1.0)
    if conf.ndim != 2:
        raise ValueError(
            f"confidence_map debe ser 2D, recibido: {conf.shape}."
        )
    rgb = np.empty(conf.shape + (3,), dtype=np.uint8)
    for ch in range(3):
        vals = np.interp(conf, _HEATMAP_STOPS, _HEATMAP_RGB[:, ch])
        rgb[:, :, ch] = np.clip(np.rint(vals), 0.0, 255.0).astype(np.uint8)
    return rgb


def export_confidence_map(
    confidence_map: np.ndarray,
    output_path: Path | str,
    *,
    colormap: ConfidenceColormap = "grayscale",
    source_path: Path | str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Exporta ``confidence_map`` a TIFF 16-bit o PNG (escala de grises o mapa de calor).

    - ``.tif`` / ``.tiff``: escala de grises 16-bit ``uint16`` en ``[0, 65535]`` sin pérdida.
    - ``.png`` con ``colormap="grayscale"``: PNG 16-bit escala de grises en ``[0, 65535]``.
    - ``.png`` con ``colormap="heatmap"``: PNG 8-bit RGB con mapa de calor científico.
    """
    cmap = colormap.strip().lower()
    if cmap not in VALID_CONFIDENCE_COLORMAPS:
        raise ValueError(
            f"colormap inválido: {colormap!r}. Opciones válidas: {sorted(VALID_CONFIDENCE_COLORMAPS)}."
        )

    conf = np.clip(np.asarray(confidence_map, dtype=np.float64), 0.0, 1.0)
    if conf.ndim != 2:
        raise ValueError(f"confidence_map debe ser 2D, recibido: {conf.shape}.")

    target = Path(output_path)
    suffix = target.suffix.lower()

    if suffix in (".tif", ".tiff"):
        scaled_u16 = np.clip(np.rint(conf * 65535.0), 0.0, 65535.0).astype(np.uint16)
        meta: dict[str, Any] = {"map_type": "astra_confidence_map", "range": [0.0, 1.0]}
        if metadata:
            meta.update(metadata)
        return export_tiff(
            scaled_u16,
            target,
            bit_depth=16,
            input_bit_depth=16,
            source_path=source_path,
            metadata=meta,
        )

    if suffix == ".png":
        if cmap == "heatmap":
            rgb = render_confidence_heatmap(conf)
            return export_png(
                rgb,
                target,
                bit_depth=8,
                input_bit_depth=8,
                source_path=source_path,
            )
        scaled_u16 = np.clip(np.rint(conf * 65535.0), 0.0, 65535.0).astype(np.uint16)
        return export_png(
            scaled_u16,
            target,
            bit_depth=16,
            input_bit_depth=16,
            source_path=source_path,
        )

    raise ValueError(
        f"Extensión no soportada para mapa de confianza: {target.suffix!r} "
        "(use .tiff, .tif o .png)."
    )
