"""Motor de revelado no destructivo post-apilado (Wavelets À Trous, RGB Align, Luna Mineral, Niveles).

Opera exclusivamente en memoria sobre la imagen ya apilada en ``float32``
vectorizado in-place (sin promociones innecesarias a ``float64`` por capa) sin
modificar jamás el archivo ``.SER`` original ni el apilado crudo guardado.
Cero dependencias externas adicionales (NumPy puro).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from astra_core.planetary.align import (
    apply_shift_with_mask,
    estimate_phase_shift_from_prepared,
    prepare_phase_reference,
)


@dataclass(frozen=True, slots=True)
class DevelopParams:
    """Configuración tipada y auditable del revelado científico post-apilado."""

    rgb_align: bool = False
    max_rgb_shift: int = 8
    auto_neutralize_color: bool = False
    detail_strength: float = 0.0
    fine_scale: float = 1.0
    medium_scale: float = 0.6
    denoise_strength: float = 0.2
    mineral_saturation: float = 1.0
    black_point: float = 0.0
    white_point: float = 1.0
    gamma: float = 1.0
    highlight_protection: float = 0.0
    color_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    temperature: float = 0.0
    tint: float = 0.0
    vibrance: float = 0.0
    sat_red_ochre: float = 0.0
    sat_yellow: float = 0.0
    sat_blue_cyan: float = 0.0

    def to_kwargs(self) -> dict[str, Any]:
        """Convierte los parámetros a kwargs directos para ``develop_planetary_image``."""
        return {
            "rgb_align": bool(self.rgb_align),
            "max_rgb_shift": int(self.max_rgb_shift),
            "auto_neutralize_color": bool(self.auto_neutralize_color),
            "detail_strength": float(self.detail_strength),
            "fine_scale": float(self.fine_scale),
            "medium_scale": float(self.medium_scale),
            "denoise_strength": float(self.denoise_strength),
            "mineral_saturation": float(self.mineral_saturation),
            "black_point": float(self.black_point),
            "white_point": float(self.white_point),
            "gamma": float(self.gamma),
            "highlight_protection": float(self.highlight_protection),
            "color_gains": tuple(float(g) for g in self.color_gains),
            "temperature": float(self.temperature),
            "tint": float(self.tint),
            "vibrance": float(self.vibrance),
            "sat_red_ochre": float(self.sat_red_ochre),
            "sat_yellow": float(self.sat_yellow),
            "sat_blue_cyan": float(self.sat_blue_cyan),
        }


@dataclass(frozen=True, slots=True)
class DevelopResult:
    """Resultado completo y auditable del revelado post-apilado."""

    image: np.ndarray
    parameters: dict[str, Any]
    rgb_align_shifts: dict[str, dict[str, int | float]] | None = None
    warnings: list[str] = field(default_factory=list)

    def to_provenance_dict(self) -> dict[str, Any]:
        payload = dict(self.parameters)
        if self.rgb_align_shifts is not None:
            payload["rgb_align_shifts"] = self.rgb_align_shifts
        return payload


def _atrous_b3_smooth(arr_2d: np.ndarray, step: int) -> np.ndarray:
    """Filtro B3-spline 2D separable ``[1, 4, 6, 4, 1] / 16`` en ``float32`` in-place."""
    pad = 2 * step
    inv16 = np.float32(1.0 / 16.0)
    four = np.float32(4.0)
    six = np.float32(6.0)

    # Pasada horizontal in-place sobre un único buffer float32
    ph = np.pad(arr_2d, ((0, 0), (pad, pad)), mode="edge")
    horiz = ph[:, : -4 * step].copy()
    horiz += ph[:, 4 * step :]
    tmp_h = ph[:, step : -3 * step].copy()
    tmp_h += ph[:, 3 * step : -step]
    tmp_h *= four
    horiz += tmp_h
    del tmp_h
    horiz += ph[:, 2 * step : -2 * step] * six
    horiz *= inv16
    del ph

    # Pasada vertical in-place sobre un único buffer float32
    pv = np.pad(horiz, ((pad, pad), (0, 0)), mode="edge")
    del horiz
    vert = pv[: -4 * step, :].copy()
    vert += pv[4 * step :, :]
    tmp_v = pv[step : -3 * step, :].copy()
    tmp_v += pv[3 * step : -step, :]
    tmp_v *= four
    vert += tmp_v
    del tmp_v
    vert += pv[2 * step : -2 * step, :] * six
    vert *= inv16
    return vert


def _soft_threshold(plane: np.ndarray, threshold: float) -> np.ndarray:
    """Umbral suave (soft thresholding) en ``float32`` para no amplificar ruido del cielo."""
    if threshold <= 0.0:
        return plane
    thr = np.float32(threshold)
    mag = np.abs(plane)
    mag -= thr
    np.maximum(mag, np.float32(0.0), out=mag)
    mag *= np.sign(plane)
    return mag


def _infer_peak_value(arr: np.ndarray, max_value: float | None) -> float:
    if max_value is not None and max_value > 0.0:
        return float(max_value)
    if np.issubdtype(arr.dtype, np.integer):
        return float(np.iinfo(arr.dtype).max)
    max_obs = float(np.max(arr)) if arr.size else 1.0
    if max_obs > 255.0:
        return 65535.0
    if max_obs > 1.0:
        return 255.0
    return 1.0


def _to_luminance_f32(work: np.ndarray) -> np.ndarray:
    if work.ndim == 2:
        return work
    lum = work[:, :, 0] * np.float32(0.299)
    lum += work[:, :, 1] * np.float32(0.587)
    lum += work[:, :, 2] * np.float32(0.114)
    return lum


def estimate_color_neutralization(
    image_rgb: np.ndarray,
    *,
    peak_ref: float,
) -> dict[str, Any]:
    """Estima pedestal de fondo por canal y ganancias neutras sobre la señal ya sin fondo.

    Orden físico estricto (evita teñir el cielo de verde al multiplicar por ganancias):
    1. **Fondo por canal (``bg_r, bg_g, bg_b``):** ignora bordes exactos en ``0``
       y estima el pedestal real del cielo oscuro mediante la mediana de la meseta
       oscura (25% más oscuro / ``p10–p15`` + margen robusto de ruido).
    2. **Señal sin fondo:** ``signal_c = max(0, img_c - bg_c)`` ancla el cielo a ``0.0``
       en los tres canales **antes** de aplicar cualquier ganancia.
    3. **Balance de blancos sobre la señal:** calcula ``color_gains`` únicamente sobre
       píxeles con señal real por encima del ruido del cielo y por debajo de saturación
       (``< 95%``), logrando ``median(signal_r) ≈ median(signal_g) ≈ median(signal_b)``.
    """
    sy = max(1, image_rgb.shape[0] // 256)
    sx = max(1, image_rgb.shape[1] // 256)
    sample = image_rgb[::sy, ::sx].astype(np.float32, copy=False)
    lum_s = _to_luminance_f32(sample)

    # Excluir bordes negros exactos (p. ej. padding 0 de alineación) al estimar el cielo real
    valid_mask = np.max(sample, axis=2) > np.float32(1e-6 * peak_ref)
    if int(np.count_nonzero(valid_mask)) < 16:
        valid_mask = np.ones(lum_s.shape, dtype=bool)

    lum_v = lum_s[valid_mask]
    p10_lum = float(np.percentile(lum_v, 10.0))
    p15_lum = float(np.percentile(lum_v, 15.0))
    p25_lum = float(np.percentile(lum_v, 25.0))
    p95_lum = float(np.percentile(lum_v, 95.0))
    p99_lum = float(np.percentile(lum_v, 99.0))

    dark_q25_vals = lum_v[lum_v <= np.float32(p25_lum)]
    dark_med = float(np.median(dark_q25_vals)) if dark_q25_vals.size else p15_lum
    dark_mad = (
        1.4826 * float(np.median(np.abs(dark_q25_vals - np.float32(dark_med))))
        if dark_q25_vals.size
        else 0.0
    )

    span = max(p99_lum - p15_lum, 0.0)
    is_classic_dark_sky = (
        p15_lum < 0.78 * p95_lum
        and (p15_lum < 0.35 * peak_ref or dark_mad < 0.25 * span)
    )
    # Meseta plana de cielo con pedestal alto (típico de RAW/PIPP diurno o sin balancear,
    # donde el cielo está en ~35-55% y la Luna añade +10-20% sobre él, pero dark_mad << span).
    is_flat_pedestal_sky = (
        p15_lum < 0.65 * peak_ref
        and dark_mad < 0.08 * span
    )
    has_dark_sky = (
        p99_lum > 0.0
        and span > 0.005 * peak_ref
        and p15_lum < 0.65 * peak_ref
        and (is_classic_dark_sky or is_flat_pedestal_sky)
    )

    if has_dark_sky:
        # Incluir la meseta completa del cielo (evitando sesgo de cola izquierda y sin tocar el disco)
        sky_upper = min(
            p15_lum + 3.0 * max(dark_mad, 0.002 * peak_ref),
            p15_lum + 0.25 * span,
        )
        sky_mask = valid_mask & (lum_s <= np.float32(max(sky_upper, p10_lum)))
        if int(np.count_nonzero(sky_mask)) < 8:
            sky_mask = valid_mask & (lum_s <= np.float32(p25_lum))
        bg_ch = [float(np.median(sample[:, :, ch][sky_mask])) for ch in range(3)]
        sky_lum_vals = lum_s[sky_mask]
        bg_med_lum = float(np.median(sky_lum_vals))
        bg_mad = 1.4826 * float(np.median(np.abs(sky_lum_vals - np.float32(bg_med_lum))))
    else:
        bg_ch = [0.0, 0.0, 0.0]
        bg_med_lum = p10_lum
        bg_mad = dark_mad

    bg_spread_norm = (max(bg_ch) - min(bg_ch)) / max(peak_ref, 1e-6)

    # Paso 1 sobre la muestra: señal con fondo completamente restado por canal (cielo -> 0.0)
    sig_sample = np.empty_like(sample)
    for ch in range(3):
        sig_sample[:, :, ch] = np.maximum(
            sample[:, :, ch] - np.float32(bg_ch[ch]),
            np.float32(0.0),
        )
    sig_lum = _to_luminance_f32(sig_sample)

    # Ruido del cielo por canal (MAD en píxeles de fondo) para aislar píxeles de objeto real
    if has_dark_sky:
        sky_sigmas = [
            1.4826 * float(np.median(np.abs(sample[:, :, ch][sky_mask] - np.float32(bg_ch[ch]))))
            for ch in range(3)
        ]
        sky_sigma = max(max(sky_sigmas), bg_mad)
    else:
        sky_sigma = bg_mad

    # Paso 2: máscara escalonada de objeto real (nunca cae en fallback silencioso (1, 1, 1))
    # Usar p98 en lugar de p99/max para ser inmune a hot pixels aislados en 1.0.
    p98_sig = max(float(np.percentile(sig_lum[valid_mask], 98.0)), 1e-6)
    obj_low = max(5.0 * sky_sigma, 0.03 * p98_sig, 1e-4 * peak_ref)
    max_orig_rgb = np.max(sample, axis=2)
    min_obj_pixels = max(16, min(200, int(lum_v.size * 0.001)))

    # Nivel 1 (estricto): objeto real por encima del cielo y < 95% en todos los canales
    mask_tier = "strict"
    obj_mask = valid_mask & (sig_lum > np.float32(obj_low)) & (max_orig_rgb < np.float32(0.95 * peak_ref))

    # Nivel 2 (Luna muy brillante cerca de saturación): relajar límite a < 99.5%
    if int(np.count_nonzero(obj_mask)) < min_obj_pixels:
        mask_tier = "relaxed_995"
        obj_mask = (
            valid_mask
            & (sig_lum > np.float32(obj_low))
            & (max_orig_rgb < np.float32(0.995 * peak_ref))
        )

    # Nivel 3 (saturación severa o señal muy compacta): rango p50–p95 sobre píxeles con señal > obj_low
    if int(np.count_nonzero(obj_mask)) < min_obj_pixels:
        mask_tier = "fallback_p50_p95"
        above_sky = valid_mask & (sig_lum > np.float32(obj_low))
        if int(np.count_nonzero(above_sky)) >= 16:
            ab_vals = sig_lum[above_sky]
            p50_ab = float(np.percentile(ab_vals, 50.0))
            p95_ab = float(np.percentile(ab_vals, 95.0))
            obj_mask = above_sky & (sig_lum >= np.float32(p50_ab)) & (sig_lum <= np.float32(max(p95_ab, p50_ab)))
        else:
            p75_sig = float(np.percentile(sig_lum[valid_mask], 75.0))
            obj_mask = valid_mask & (sig_lum > np.float32(max(p75_sig, 1e-6)))

    # Rango medio-alto del objeto (percentiles 25%-85% de luminancia del objeto):
    # inmune tanto al cielo residual como a cráteres quemados y hot pixels.
    sig_mask = obj_mask
    if int(np.count_nonzero(obj_mask)) >= 32:
        obj_lums = sig_lum[obj_mask]
        obj_p25 = float(np.percentile(obj_lums, 25.0))
        obj_p85 = float(np.percentile(obj_lums, 85.0))
        mid_mask = obj_mask & (sig_lum >= np.float32(obj_p25)) & (sig_lum <= np.float32(obj_p85))
        if int(np.count_nonzero(mid_mask)) >= 16:
            sig_mask = mid_mask

    mask_fraction = float(np.count_nonzero(sig_mask)) / max(1, int(lum_s.size))
    gains = (1.0, 1.0, 1.0)
    signal_cast_dev = 0.0
    if int(np.count_nonzero(sig_mask)) >= 8:
        med_sig = [
            max(float(np.median(sig_sample[:, :, ch][sig_mask])), 1e-6 * peak_ref)
            for ch in range(3)
        ]
        # Promedio geométrico como objetivo neutro para preservar brillo natural
        target = float((med_sig[0] * med_sig[1] * med_sig[2]) ** (1.0 / 3.0))
        raw_gains = [float(np.clip(target / m, 0.10, 10.0)) for m in med_sig]

        # Normalización proporcional anti-recorte usando p99 sobre obj_mask (inmune a hot pixels):
        # conserva siempre la proporción exacta g_r : g_g : g_b.
        if int(np.count_nonzero(obj_mask)) >= 8:
            max_scaled_p99 = max(
                float(np.percentile(sig_sample[:, :, ch][obj_mask], 99.0)) * raw_gains[ch]
                for ch in range(3)
            )
            limit = 0.98 * peak_ref
            if max_scaled_p99 > limit and max_scaled_p99 > 0.0:
                down_scale = limit / max_scaled_p99
                raw_gains = [g * down_scale for g in raw_gains]

        signal_cast_dev = max(abs(g - 1.0) for g in raw_gains)
        gains = (
            round(raw_gains[0], 4),
            round(raw_gains[1], 4),
            round(raw_gains[2], 4),
        )

    return {
        "has_dark_sky": has_dark_sky,
        "bg_per_channel": bg_ch,
        "bg_per_channel_norm": [round(float(v) / max(peak_ref, 1e-6), 4) for v in bg_ch],
        "bg_target": 0.0,
        "bg_cast_deviation": bg_spread_norm,
        "color_gains": gains,
        "signal_cast_deviation": signal_cast_dev,
        "color_cast_deviation": max(signal_cast_dev, bg_spread_norm * 4.0),
        "mask_fraction": round(mask_fraction, 5),
        "mask_tier": mask_tier,
    }


def apply_neutralize_color_inplace(
    work: np.ndarray,
    *,
    bg_per_channel: list[float],
    bg_target: float = 0.0,
    gains: tuple[float, float, float],
) -> None:
    """Resta el fondo completo por canal (anclando el cielo a 0.0) y aplica ganancias RGB.

    ``signal_c = max(0, img_c - bg_c)`` -> ``out_c = signal_c * gain_c + bg_target``
    (donde ``bg_target`` es un escalar idéntico en R, G, B aplicado **después** de ``gain_c``,
    por defecto ``0.0``, garantizando que el cielo nunca adquiere tinte verde ni magenta).
    """
    target_f32 = np.float32(max(0.0, float(bg_target)))
    for ch in range(3):
        bg_c = np.float32(bg_per_channel[ch])
        gain_c = np.float32(gains[ch])
        plane = work[:, :, ch]
        plane -= bg_c
        np.maximum(plane, np.float32(0.0), out=plane)
        plane *= gain_c
        if float(target_f32) > 0.0:
            plane += target_f32


def _compute_mineral_sky_protection_mask(
    lum: np.ndarray,
    *,
    peak_ref: float,
) -> np.ndarray:
    """Máscara suave C1 en ``[0, 1]`` relativa al brillo real del objeto y ruido del cielo.

    Calcula la transición ``smoothstep`` entre ``max(3 * sky_sigma, 0.04 * ref_peak)``
    y ``max(8 * sky_sigma, 0.16 * ref_peak)`` donde ``ref_peak = max(p99_above_bg, 0.05 * peak_ref)``:
    - ``0.0`` en cielo negro/fondo oscuro (cero amplificación de tinte/ruido).
    - ``1.0`` en mares lunares oscuros y tierras altas incluso en capturas comprimidas.
    """
    sy = max(1, lum.shape[0] // 256)
    sx = max(1, lum.shape[1] // 256)
    sample = lum[::sy, ::sx]
    p05 = float(np.percentile(sample, 5.0))
    p15 = float(np.percentile(sample, 15.0))
    p95 = float(np.percentile(sample, 95.0))
    p99 = float(np.percentile(sample, 99.0))
    span = max(p99 - p15, 0.0)

    dark_vals = sample[sample <= np.float32(max(p15, p05 + 1e-5))]
    dark_med = float(np.median(dark_vals)) if dark_vals.size else p05
    sky_sigma = (
        1.4826 * float(np.median(np.abs(dark_vals - np.float32(dark_med))))
        if dark_vals.size
        else 0.0
    )
    has_sky = (
        p99 > 0.0
        and span > 0.005 * peak_ref
        and p15 < 0.65 * peak_ref
        and (p05 < 0.75 * p95 or sky_sigma < 0.08 * span)
    )
    bg_floor = dark_med if has_sky else 0.0
    lum_above = np.maximum(lum - np.float32(bg_floor), np.float32(0.0))

    ref_peak = max(float(p99 - bg_floor), 0.05 * peak_ref)
    low_thr = max(3.0 * sky_sigma, 0.04 * ref_peak)
    high_thr = max(8.0 * sky_sigma, 0.16 * ref_peak, low_thr + 1e-4 * peak_ref)

    t = (lum_above - np.float32(low_thr)) * np.float32(1.0 / (high_thr - low_thr))
    np.clip(t, np.float32(0.0), np.float32(1.0), out=t)
    # Smoothstep: t^2 * (3 - 2t)
    mask = t * t
    mask *= np.float32(3.0) - np.float32(2.0) * t
    return mask


def _apply_temperature_tint_inplace(
    work: np.ndarray,
    *,
    temperature: float,
    tint: float,
) -> tuple[float, float, float]:
    """Ajuste multiplicativo determinista de Temperatura y Matiz preservando luminancia Rec.709.

    Como es estrictamente multiplicativo por canal, el cielo negro en ``0.0``
    permanece exactamente en ``0.0`` (cero desplazamiento de pedestal).
    """
    t = float(temperature) / 100.0
    m = float(tint) / 100.0

    g_r = (1.0 + 0.25 * t) * (1.0 + 0.12 * m)
    g_g = 1.0 - 0.22 * m
    g_b = (1.0 - 0.25 * t) * (1.0 + 0.12 * m)

    lum_gain = 0.2126 * g_r + 0.7152 * g_g + 0.0722 * g_b
    if lum_gain > 1e-6:
        g_r /= lum_gain
        g_g /= lum_gain
        g_b /= lum_gain

    work[:, :, 0] *= np.float32(g_r)
    work[:, :, 1] *= np.float32(g_g)
    work[:, :, 2] *= np.float32(g_b)
    return (round(g_r, 4), round(g_g, 4), round(g_b, 4))


def _hue_cosine_band_weight(
    hue_deg: np.ndarray,
    center_deg: float,
    half_width_deg: float,
) -> np.ndarray:
    """Ventana angular suave coseno² en ``[0, 1]`` centrada en ``center_deg`` (vectorizada ``float32``)."""
    diff = np.abs(
        ((hue_deg - np.float32(center_deg) + np.float32(180.0)) % np.float32(360.0))
        - np.float32(180.0)
    )
    ratio = np.minimum(diff * np.float32(1.0 / half_width_deg), np.float32(1.0))
    c = np.cos(ratio * np.float32(math.pi * 0.5))
    c *= c
    return c


def _apply_vibrance_and_selective_saturation_inplace(
    work: np.ndarray,
    *,
    peak_ref: float,
    vibrance: float,
    sat_red_ochre: float,
    sat_yellow: float,
    sat_blue_cyan: float,
) -> None:
    """Aplica Intensidad (Vibrance) y Saturación selectiva por banda en ``float32``.

    - Preserva exactamente la luminancia Rec.709 ``Y`` y el matiz (hue) en cada píxel
      al escalar la crominancia ``(RGB - Y)`` por un factor escalar no negativo ``sat_scale``.
    - Multiplica todo efecto por la máscara anti-cielo adaptativa ``_compute_mineral_sky_protection_mask``
      para que el cielo negro jamás reciba amplificación de ruido cromático.
    """
    if peak_ref <= 0.0:
        return

    inv_peak = np.float32(1.0 / peak_ref)
    r = np.clip(work[:, :, 0] * inv_peak, np.float32(0.0), np.float32(1.0))
    g = np.clip(work[:, :, 1] * inv_peak, np.float32(0.0), np.float32(1.0))
    b = np.clip(work[:, :, 2] * inv_peak, np.float32(0.0), np.float32(1.0))

    lum_n = (
        np.float32(0.2126) * r
        + np.float32(0.7152) * g
        + np.float32(0.0722) * b
    )
    sky_mask = _compute_mineral_sky_protection_mask(lum_n, peak_ref=1.0)

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    sat_scale = np.ones_like(lum_n, dtype=np.float32)

    if abs(vibrance) > 1e-6:
        sat = np.where(
            cmax > np.float32(1e-6),
            delta / np.maximum(cmax, np.float32(1e-6)),
            np.float32(0.0),
        )
        v = np.float32(vibrance / 100.0)
        if vibrance > 0.0:
            # Inversamente proporcional a la saturación existente: realza tonos sutiles sin recortar los ya saturados
            inv_sat = np.float32(1.0) - sat
            vib_delta = v * np.float32(1.2) * (inv_sat * np.sqrt(np.maximum(inv_sat, np.float32(0.0))))
        else:
            vib_delta = v * (np.float32(1.0) - np.float32(0.5) * sat)
        sat_scale += vib_delta * sky_mask

    has_selective = (
        abs(sat_red_ochre) > 1e-6
        or abs(sat_yellow) > 1e-6
        or abs(sat_blue_cyan) > 1e-6
    )
    if has_selective:
        has_chroma = delta > np.float32(1e-6)
        safe_delta = np.where(has_chroma, delta, np.float32(1.0))
        hue = np.zeros_like(cmax, dtype=np.float32)
        is_r = has_chroma & (cmax == r)
        is_g = has_chroma & (~is_r) & (cmax == g)
        is_b = has_chroma & (~is_r) & (~is_g)

        if np.any(is_r):
            hue[is_r] = np.float32(60.0) * (((g[is_r] - b[is_r]) / safe_delta[is_r]) % np.float32(6.0))
        if np.any(is_g):
            hue[is_g] = np.float32(60.0) * (((b[is_g] - r[is_g]) / safe_delta[is_g]) + np.float32(2.0))
        if np.any(is_b):
            hue[is_b] = np.float32(60.0) * (((r[is_b] - g[is_b]) / safe_delta[is_b]) + np.float32(4.0))

        sel_delta = np.zeros_like(lum_n, dtype=np.float32)
        if abs(sat_red_ochre) > 1e-6:
            # Rojos / ocres / naranjas (~330°..60°, centro 15°, semiancho 45°)
            sel_delta += np.float32(sat_red_ochre / 100.0) * _hue_cosine_band_weight(hue, 15.0, 45.0)
        if abs(sat_yellow) > 1e-6:
            # Amarillos / dorados (~20°..90°, centro 55°, semiancho 35°)
            sel_delta += np.float32(sat_yellow / 100.0) * _hue_cosine_band_weight(hue, 55.0, 35.0)
        if abs(sat_blue_cyan) > 1e-6:
            # Azules / cianes (~155°..265°, centro 210°, semiancho 55°)
            sel_delta += np.float32(sat_blue_cyan / 100.0) * _hue_cosine_band_weight(hue, 210.0, 55.0)

        sel_factor = np.where(
            sel_delta >= np.float32(0.0),
            np.float32(1.0) + np.float32(1.5) * sel_delta,
            np.maximum(np.float32(0.0), np.float32(1.0) + sel_delta),
        )
        sat_scale *= np.float32(1.0) + (sel_factor - np.float32(1.0)) * sky_mask

    np.maximum(sat_scale, np.float32(0.0), out=sat_scale)

    peak_f32 = np.float32(peak_ref)
    r_out = np.clip(lum_n + (r - lum_n) * sat_scale, np.float32(0.0), np.float32(1.0))
    g_out = np.clip(lum_n + (g - lum_n) * sat_scale, np.float32(0.0), np.float32(1.0))
    b_out = np.clip(lum_n + (b - lum_n) * sat_scale, np.float32(0.0), np.float32(1.0))

    work[:, :, 0] = r_out * peak_f32
    work[:, :, 1] = g_out * peak_f32
    work[:, :, 2] = b_out * peak_f32


def develop_planetary_image(
    stacked_image: np.ndarray,
    *,
    rgb_align: bool = False,
    max_rgb_shift: int = 8,
    auto_neutralize_color: bool = False,
    detail_strength: float = 0.0,
    fine_scale: float = 1.0,
    medium_scale: float = 0.6,
    denoise_strength: float = 0.2,
    mineral_saturation: float = 1.0,
    black_point: float = 0.0,
    white_point: float = 1.0,
    gamma: float = 1.0,
    highlight_protection: float = 0.0,
    color_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
    temperature: float = 0.0,
    tint: float = 0.0,
    vibrance: float = 0.0,
    sat_red_ochre: float = 0.0,
    sat_yellow: float = 0.0,
    sat_blue_cyan: float = 0.0,
    max_value: float | None = None,
    output_dtype: np.dtype | type = np.float64,
) -> DevelopResult:
    """Ejecuta el revelado científico no destructivo sobre una imagen ya apilada.

    Etapas deterministas aplicadas en ``float32`` vectorizado:
    1. **RGB Align automático** (si ``rgb_align=True`` en RGB).
    2. **Neutralización de fondo por canal + balance neutro de señal**.
    3. **Niveles lineales científicos** (``black_point`` y ``white_point``).
    4. **Temperatura y Matiz** (``temperature``, ``tint`` en ``[-100, 100]``).
    5. **Wavelets À Trous 2D en luminancia** (3 escalas B3-spline + umbral MAD).
    6. **Gamma y Protección de altas luces** (``gamma``, ``highlight_protection``).
    7. **Luna Mineral** (``mineral_saturation`` con máscara anti-cielo adaptativa).
    8. **Intensidad (Vibrance) y Saturación selectiva por banda**
       (``vibrance``, ``sat_red_ochre``, ``sat_yellow``, ``sat_blue_cyan``),
       preservando matiz y protegiendo el cielo negro.
    """
    if max_rgb_shift < 0:
        raise ValueError(f"max_rgb_shift debe ser >= 0, recibido: {max_rgb_shift}.")
    if not (0.0 <= detail_strength <= 2.0):
        raise ValueError(f"detail_strength debe estar en [0.0, 2.0], recibido: {detail_strength}.")
    if not (0.0 <= denoise_strength <= 2.0):
        raise ValueError(f"denoise_strength debe estar en [0.0, 2.0], recibido: {denoise_strength}.")
    if not (0.0 <= mineral_saturation <= 6.0):
        raise ValueError(
            f"mineral_saturation debe estar en [0.0, 6.0], recibido: {mineral_saturation}."
        )
    if not (0.0 <= black_point <= 0.25):
        raise ValueError(f"black_point debe estar en [0.0, 0.25], recibido: {black_point}.")
    if not (0.10 <= white_point <= 1.00):
        raise ValueError(f"white_point debe estar en [0.10, 1.00], recibido: {white_point}.")
    if not (0.50 <= gamma <= 2.00):
        raise ValueError(f"gamma debe estar en [0.50, 2.00], recibido: {gamma}.")
    if not (0.0 <= highlight_protection <= 1.0):
        raise ValueError(
            f"highlight_protection debe estar en [0.0, 1.0], recibido: {highlight_protection}."
        )
    if len(color_gains) != 3 or any(not np.isfinite(g) or g <= 0.0 for g in color_gains):
        raise ValueError(
            f"color_gains debe contener 3 ganancias finitas > 0, recibido: {color_gains!r}."
        )
    for cname, cval in (
        ("temperature", temperature),
        ("tint", tint),
        ("vibrance", vibrance),
        ("sat_red_ochre", sat_red_ochre),
        ("sat_yellow", sat_yellow),
        ("sat_blue_cyan", sat_blue_cyan),
    ):
        if not (-100.0 <= float(cval) <= 100.0):
            raise ValueError(f"{cname} debe estar en [-100.0, 100.0], recibido: {cval}.")

    src = np.asarray(stacked_image)
    if src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] != 3):
        raise ValueError(
            f"Forma de imagen no soportada para revelado: {src.shape} (esperado 2D o (H, W, 3))."
        )

    peak_ref = np.float32(_infer_peak_value(src, max_value))
    work = src.astype(np.float32, copy=True)
    is_rgb = work.ndim == 3
    warnings: list[str] = []
    rgb_shifts: dict[str, dict[str, int | float]] | None = None

    # 1. RGB Align (corrección de dispersión atmosférica)
    if rgb_align:
        if not is_rgb:
            warnings.append("RGB Align omitido: la imagen es monocroma.")
        else:
            green = work[:, :, 1]
            prep_g = prepare_phase_reference(green)
            rgb_shifts = {}
            for ch_name, ch_idx in (("red", 0), ("blue", 2)):
                est = estimate_phase_shift_from_prepared(prep_g, work[:, :, ch_idx])
                if abs(est.dy) > max_rgb_shift or abs(est.dx) > max_rgb_shift:
                    warnings.append(
                        f"RGB Align ({ch_name}): desplazamiento ({est.dy}, {est.dx}) px "
                        f"excede ±{max_rgb_shift} px; se mantuvo (0, 0)."
                    )
                    rgb_shifts[ch_name] = {"dy": 0, "dx": 0, "response": est.response}
                else:
                    if est.dy != 0 or est.dx != 0:
                        shifted, mask = apply_shift_with_mask(
                            work[:, :, ch_idx],
                            est.dy,
                            est.dx,
                        )
                        work[:, :, ch_idx] = np.where(mask, shifted, work[:, :, ch_idx])
                    rgb_shifts[ch_name] = {
                        "dy": est.dy,
                        "dx": est.dx,
                        "response": est.response,
                    }

    # 2. Neutralización de fondo por canal + Balance de blancos neutro en señal
    explicit_gains_active = is_rgb and any(abs(float(g) - 1.0) > 1e-6 for g in color_gains)
    applied_color_gains: tuple[float, float, float] | None = None
    applied_bg_pedestal: list[float] | None = None
    applied_bg_pedestal_norm: list[float] | None = None
    applied_mask_fraction: float | None = None
    applied_mask_tier: str | None = None

    if is_rgb and (auto_neutralize_color or explicit_gains_active):
        neut = estimate_color_neutralization(work, peak_ref=float(peak_ref))
        # Si hay ganancias explícitas (p. ej. desde Auto-revelado), se respetan;
        # si no, se usan las ganancias neutras estimadas sobre la señal real.
        effective_gains = (
            tuple(float(g) for g in color_gains)
            if explicit_gains_active
            else tuple(float(g) for g in neut["color_gains"])
        )
        apply_neutralize_color_inplace(
            work,
            bg_per_channel=neut["bg_per_channel"],
            bg_target=float(neut["bg_target"]),
            gains=effective_gains,
        )
        applied_color_gains = effective_gains
        applied_bg_pedestal = [round(float(v), 3) for v in neut["bg_per_channel"]]
        applied_bg_pedestal_norm = list(neut["bg_per_channel_norm"])
        applied_mask_fraction = float(neut["mask_fraction"])
        applied_mask_tier = str(neut["mask_tier"])
    elif auto_neutralize_color and not is_rgb:
        warnings.append("Neutralización de color omitida: la imagen es monocroma.")

    # 3. Niveles lineales científicos (Punto negro y Punto blanco)
    if (black_point > 0.0 or white_point < 1.0) and float(peak_ref) > 0.0:
        inv_peak = np.float32(1.0 / float(peak_ref))
        work *= inv_peak
        bp = np.float32(black_point)
        wp = np.float32(white_point)
        inv_span = np.float32(1.0 / max(float(wp) - float(bp), 1e-4))
        if black_point > 0.0:
            work -= bp
        np.maximum(work, np.float32(0.0), out=work)
        work *= inv_span
        if highlight_protection <= 0.0:
            np.clip(work, np.float32(0.0), np.float32(1.0), out=work)
        work *= peak_ref

    # 4. Temperatura y Matiz (ajuste multiplicativo preservando luminancia y cielo en 0.0)
    if abs(temperature) > 1e-6 or abs(tint) > 1e-6:
        if is_rgb:
            _apply_temperature_tint_inplace(work, temperature=temperature, tint=tint)
            if highlight_protection <= 0.0:
                np.clip(work, np.float32(0.0), peak_ref, out=work)
            else:
                np.maximum(work, np.float32(0.0), out=work)
        else:
            warnings.append("Temperatura/Matiz omitidos: la imagen es monocroma.")

    # 5. Wavelets À Trous 2D en luminancia (3 escalas B3-spline en float32)
    if detail_strength > 0.0 and work.shape[0] >= 8 and work.shape[1] >= 8:
        if is_rgb:
            lum = _to_luminance_f32(work)
            chroma = work - lum[:, :, np.newaxis]
        else:
            lum = work
            chroma = None

        c1 = _atrous_b3_smooth(lum, step=1)
        w1 = lum - c1
        c2 = _atrous_b3_smooth(c1, step=2)
        w2 = c1 - c2
        del c1
        c3 = _atrous_b3_smooth(c2, step=4)
        w3 = c2 - c3
        del c2

        # Estimador robusto de ruido MAD sobre muestra del plano más fino w1
        sy = max(1, w1.shape[0] // 256)
        sx = max(1, w1.shape[1] // 256)
        w1_sample = w1[::sy, ::sx]
        med_w1 = float(np.median(w1_sample))
        sigma_w1 = 1.4826 * float(np.median(np.abs(w1_sample - np.float32(med_w1))))

        thr1 = sigma_w1 * (1.5 + 3.0 * denoise_strength)
        thr2 = sigma_w1 * (0.75 + 1.5 * denoise_strength)

        w1_sig = _soft_threshold(w1, thr1)
        w2_sig = _soft_threshold(w2, thr2)

        noise_atten = np.float32(max(0.25, 1.0 - 0.35 * denoise_strength))
        w1 -= w1_sig
        w1 *= noise_atten
        w1_sig *= np.float32(1.0 + detail_strength * fine_scale)
        w1 += w1_sig
        del w1_sig

        w2_sig *= np.float32(detail_strength * medium_scale)
        w2 += w2_sig
        del w2_sig

        w3 *= np.float32(1.0 + 0.2 * detail_strength)

        lum = c3
        lum += w3
        lum += w2
        lum += w1
        del w1, w2, w3

        if highlight_protection <= 0.0:
            np.clip(lum, np.float32(0.0), peak_ref, out=lum)
        else:
            np.maximum(lum, np.float32(0.0), out=lum)

        if is_rgb and chroma is not None:
            work = chroma
            work += lum[:, :, np.newaxis]
        else:
            work = lum

    # 6a. Gamma en [0, 1] tras Wavelets y antes de protección de altas luces
    if abs(gamma - 1.0) > 1e-6 and float(peak_ref) > 0.0:
        inv_peak = np.float32(1.0 / float(peak_ref))
        work *= inv_peak
        np.maximum(work, np.float32(0.0), out=work)
        inv_gamma = np.float32(1.0 / float(gamma))
        in_unit = work <= np.float32(1.0)
        if np.all(in_unit):
            np.power(work, inv_gamma, out=work)
        elif np.any(in_unit):
            work[in_unit] = np.power(work[in_unit], inv_gamma)
        work *= peak_ref

    # 6b. Protección de altas luces (roll-off suave tipo tanh sobre hombro en float32)
    if highlight_protection > 0.0 and float(peak_ref) > 0.0:
        inv_peak = np.float32(1.0 / float(peak_ref))
        work *= inv_peak
        np.maximum(work, np.float32(0.0), out=work)
        shoulder = np.float32(1.0 - 0.45 * highlight_protection)
        headroom = np.float32(max(1.0 - float(shoulder), 1e-4))
        above = work > shoulder
        if np.any(above):
            excess = (work[above] - shoulder) / headroom
            work[above] = shoulder + headroom * np.tanh(excess)
        work *= peak_ref

    # 7. Luna Mineral (realce de crominancia suavizada preservando luminancia Y y cielo negro)
    if is_rgb and abs(mineral_saturation - 1.0) > 1e-6:
        lum_m = _to_luminance_f32(work)
        chroma_m = work - lum_m[:, :, np.newaxis]
        sat_f32 = np.float32(mineral_saturation)
        sky_mask = (
            _compute_mineral_sky_protection_mask(lum_m, peak_ref=float(peak_ref))
            if mineral_saturation > 1.0
            else None
        )
        if chroma_m.shape[0] >= 8 and chroma_m.shape[1] >= 8:
            for ch in range(3):
                orig_c = chroma_m[:, :, ch]
                sm = _atrous_b3_smooth(orig_c, step=1)
                if mineral_saturation > 2.5:
                    sm = _atrous_b3_smooth(sm, step=2)
                sm *= sat_f32
                if sky_mask is not None:
                    chroma_m[:, :, ch] = orig_c + (sm - orig_c) * sky_mask
                else:
                    chroma_m[:, :, ch] = sm
        else:
            if sky_mask is not None:
                chroma_m *= (
                    np.float32(1.0) + (sat_f32 - np.float32(1.0)) * sky_mask
                )[:, :, np.newaxis]
            else:
                chroma_m *= sat_f32
        work = chroma_m
        work += lum_m[:, :, np.newaxis]

    # 8. Intensidad (Vibrance) y Saturación selectiva por banda (protegidas por máscara anti-cielo)
    selective_color_applied = (
        abs(sat_red_ochre) > 1e-6
        or abs(sat_yellow) > 1e-6
        or abs(sat_blue_cyan) > 1e-6
    )
    if abs(vibrance) > 1e-6 or selective_color_applied:
        if is_rgb:
            _apply_vibrance_and_selective_saturation_inplace(
                work,
                peak_ref=float(peak_ref),
                vibrance=vibrance,
                sat_red_ochre=sat_red_ochre,
                sat_yellow=sat_yellow,
                sat_blue_cyan=sat_blue_cyan,
            )
        else:
            warnings.append("Intensidad/Saturación selectiva omitidas: la imagen es monocroma.")

    np.clip(work, np.float32(0.0), peak_ref, out=work)

    params: dict[str, Any] = {
        "rgb_align": bool(rgb_align),
        "max_rgb_shift": int(max_rgb_shift),
        "auto_neutralize_color": bool(auto_neutralize_color),
        "detail_strength": float(detail_strength),
        "fine_scale": float(fine_scale),
        "medium_scale": float(medium_scale),
        "denoise_strength": float(denoise_strength),
        "mineral_saturation": float(mineral_saturation),
        "black_point": float(black_point),
        "white_point": float(white_point),
        "gamma": float(gamma),
        "highlight_protection": float(highlight_protection),
        "temperature": float(temperature),
        "tint": float(tint),
        "vibrance": float(vibrance),
        "sat_red_ochre": float(sat_red_ochre),
        "sat_yellow": float(sat_yellow),
        "sat_blue_cyan": float(sat_blue_cyan),
        "selective_color_applied": bool(selective_color_applied),
    }
    if applied_color_gains is not None:
        params["color_gains"] = [round(float(g), 4) for g in applied_color_gains]
    if applied_bg_pedestal is not None:
        params["neutralize_bg_pedestal"] = applied_bg_pedestal
    if applied_bg_pedestal_norm is not None:
        params["neutralize_bg_pedestal_norm"] = applied_bg_pedestal_norm
    if applied_mask_fraction is not None:
        params["neutralize_mask_fraction"] = round(applied_mask_fraction, 5)
    if applied_mask_tier is not None:
        params["neutralize_mask_tier"] = applied_mask_tier

    target_dtype = np.dtype(output_dtype)
    out_image = work if work.dtype == target_dtype else work.astype(target_dtype)

    return DevelopResult(
        image=out_image,
        parameters=params,
        rgb_align_shifts=rgb_shifts,
        warnings=warnings,
    )


def suggest_develop_params(
    image: np.ndarray,
    *,
    max_value: float | None = None,
) -> tuple[DevelopParams, dict[str, Any]]:
    """Auto-revelado científico 100% determinista basado en estadística física real.

    Analiza ruido MAD en luminancia, relación señal/ruido estructural, dispersión
    cromática RGB (correlación de fase subpíxel), riesgo de recorte en altas luces
    (percentil 99.5%), dominante de color por canal en fondo y señal, y pedestal.

    Devuelve ``(DevelopParams, diagnostics)`` sin modificar la imagen de entrada.
    """
    src = np.asarray(image)
    if src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] != 3):
        raise ValueError(
            f"Forma de imagen no soportada para auto-revelado: {src.shape} (esperado 2D o (H, W, 3))."
        )

    peak_ref = _infer_peak_value(src, max_value)
    # Submuestreo ligero únicamente para mantener el análisis < 50 ms en capturas >20 MP
    h, w = src.shape[:2]
    largest = max(h, w)
    stride = max(1, int(math.ceil(largest / 1024)))
    sample_arr = src[::stride, ::stride].astype(np.float32, copy=False)
    norm = np.clip(sample_arr / np.float32(max(peak_ref, 1e-6)), np.float32(0.0), np.float32(1.0))

    is_rgb = norm.ndim == 3
    lum = _to_luminance_f32(norm)

    # 1. Ruido MAD en plano wavelet fino w1 y SNR estructural en w2
    if lum.shape[0] >= 8 and lum.shape[1] >= 8:
        c1 = _atrous_b3_smooth(lum, step=1)
        w1 = lum - c1
        c2 = _atrous_b3_smooth(c1, step=2)
        w2 = c1 - c2
        med_w1 = float(np.median(w1))
        noise_mad = 1.4826 * float(np.median(np.abs(w1 - np.float32(med_w1))))
        struct_std = float(np.std(w2, dtype=np.float64))
    else:
        noise_mad = float(np.std(lum, dtype=np.float64))
        struct_std = 0.0

    p02 = float(np.percentile(lum, 2.0))
    p10 = float(np.percentile(lum, 10.0))
    p95 = float(np.percentile(lum, 95.0))
    p995 = float(np.percentile(lum, 99.5))
    near_sat_frac = float(np.mean(lum >= np.float32(0.92)))

    noise_floor = max(noise_mad, 1e-5)
    structure_snr = struct_std / noise_floor
    dynamic_snr = max(0.0, p95 - p10) / noise_floor

    # Calibración conservadora de wavelets: cero sobre-enfoque en imágenes dominadas por ruido
    if structure_snr < 0.70 or dynamic_snr < 8.0:
        detail_strength = 0.0
        denoise_strength = 0.80
    else:
        snr_factor = min(1.0, max(0.0, (math.log10(max(dynamic_snr, 1.0)) - 0.9) / 1.4))
        struct_factor = min(1.0, max(0.0, (structure_snr - 0.70) / 1.5))
        detail_strength = round(0.35 + 0.75 * snr_factor * struct_factor, 2)
        denoise_strength = round(max(0.15, min(0.75, 0.55 - 0.35 * snr_factor)), 2)

    # 2. Detección de dispersión atmosférica RGB (umbral > 0.25 px en resolución de entrada)
    rgb_align = False
    max_rgb_disp_px = 0.0
    rgb_shifts_px: dict[str, dict[str, float]] = {}
    if is_rgb and norm.shape[0] >= 16 and norm.shape[1] >= 16:
        prep_g = prepare_phase_reference(norm[:, :, 1], window="tukey")
        for ch_name, ch_idx in (("red", 0), ("blue", 2)):
            est = estimate_phase_shift_from_prepared(prep_g, norm[:, :, ch_idx], subpixel=True)
            dy_px = float(est.dy) * stride
            dx_px = float(est.dx) * stride
            dist_px = math.hypot(dy_px, dx_px)
            rgb_shifts_px[ch_name] = {
                "dy": round(dy_px, 3),
                "dx": round(dx_px, 3),
                "distance_px": round(dist_px, 3),
                "response": round(float(est.response), 4),
            }
            if float(est.response) >= 0.02 and dist_px <= 8.0:
                max_rgb_disp_px = max(max_rgb_disp_px, dist_px)
        rgb_align = max_rgb_disp_px > 0.25

    # 3. Protección de altas luces según p99.5 y fracción cerca de saturación
    if p995 >= 0.88 or near_sat_frac > 0.005:
        highlight_protection = round(
            float(np.clip(0.20 + (p995 - 0.85) * 4.0, 0.20, 0.80)),
            2,
        )
    elif detail_strength >= 0.60 and p995 >= 0.75:
        highlight_protection = 0.15
    else:
        highlight_protection = 0.0

    # 4. Neutralización de fondo por canal + Balance RGB neutro sobre la señal real
    auto_neutralize_color = False
    has_dark_sky_neut = False
    color_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    color_cast_deviation = 0.0
    bg_cast_deviation = 0.0
    p995_eff = p995
    lum_eff = lum
    if is_rgb and structure_snr >= 0.70:
        neut = estimate_color_neutralization(norm, peak_ref=1.0)
        has_dark_sky_neut = bool(neut["has_dark_sky"])
        color_cast_deviation = float(neut["color_cast_deviation"])
        bg_cast_deviation = float(neut["bg_cast_deviation"])
        if color_cast_deviation > 0.06 or bg_cast_deviation > 0.008:
            auto_neutralize_color = True
            color_gains = tuple(round(float(g), 3) for g in neut["color_gains"])  # type: ignore[assignment]
            if has_dark_sky_neut:
                # Estimar p99.5 efectivo tras restar cielo y aplicar ganancias
                sig_norm = norm.copy()
                apply_neutralize_color_inplace(
                    sig_norm,
                    bg_per_channel=neut["bg_per_channel"],
                    bg_target=0.0,
                    gains=color_gains,
                )
                lum_eff = _to_luminance_f32(sig_norm)
                p995_eff = float(np.percentile(lum_eff, 99.5))

    # 5. Punto negro, Punto blanco y Gamma en [0, 1]
    sky_already_zeroed = auto_neutralize_color and has_dark_sky_neut
    if not sky_already_zeroed and structure_snr >= 0.70 and p02 > 0.015 and (p95 - p02) > 0.15:
        black_point = round(float(np.clip(p02 * 0.75, 0.0, 0.20)), 3)
    else:
        black_point = 0.0

    # Si tras neutralizar el cielo la señal útil queda comprimida (p99.5 < 0.70),
    # sugerir un white_point conservador para aprovechar el rango dinámico sin quemar cráteres.
    if structure_snr >= 0.70 and 0.02 < p995_eff < 0.70:
        white_point = round(float(np.clip(p995_eff / 0.88, 0.12, 1.0)), 2)
    else:
        white_point = 1.0

    gamma = 1.0
    if structure_snr >= 0.70 and dynamic_snr >= 12.0:
        eff_span = max(white_point - black_point, 1e-4)
        lum_scaled = np.clip((lum_eff - np.float32(black_point)) / np.float32(eff_span), np.float32(0.0), np.float32(1.0))
        sig_vals = lum_scaled[lum_scaled > np.float32(0.04)]
        if sig_vals.size > 0:
            med_sig = float(np.median(sig_vals))
            if med_sig < 0.28:
                gamma = round(float(np.clip(1.0 + (0.28 - med_sig) * 1.2, 1.0, 1.35)), 2)

    params = DevelopParams(
        rgb_align=rgb_align,
        auto_neutralize_color=auto_neutralize_color,
        detail_strength=detail_strength,
        denoise_strength=denoise_strength,
        mineral_saturation=1.0,
        black_point=black_point,
        white_point=white_point,
        gamma=gamma,
        highlight_protection=highlight_protection,
        color_gains=color_gains,
    )

    summary_parts = [
        f"MAD={noise_mad:.4f}",
        f"SNR={dynamic_snr:.1f}",
        f"Wavelets={detail_strength:.2f}",
        f"BP={black_point:.3f}",
        f"WP={white_point:.2f}",
        f"Gamma={gamma:.2f}",
    ]
    if is_rgb:
        summary_parts.append(
            f"RGB disp={max_rgb_disp_px:.2f} px ({'ON' if rgb_align else 'OFF'})"
        )
        if auto_neutralize_color:
            summary_parts.append(
                f"WB=({color_gains[0]:.2f},{color_gains[1]:.2f},{color_gains[2]:.2f})"
            )
    if highlight_protection > 0.0:
        summary_parts.append(f"HL={highlight_protection:.2f} (p99.5={p995:.3f})")

    diagnostics: dict[str, Any] = {
        "noise_mad_norm": round(noise_mad, 6),
        "structure_snr": round(structure_snr, 3),
        "dynamic_snr": round(dynamic_snr, 3),
        "p02_bg": round(p02, 5),
        "p95_lum": round(p95, 5),
        "p995_lum": round(p995, 5),
        "p995_effective": round(p995_eff, 5),
        "white_point": float(white_point),
        "near_saturation_fraction": round(near_sat_frac, 6),
        "rgb_dispersion_px": round(max_rgb_disp_px, 3),
        "rgb_shifts_px": rgb_shifts_px,
        "bg_cast_deviation": round(bg_cast_deviation, 5),
        "color_cast_deviation": round(color_cast_deviation, 4),
        "auto_neutralize_color": bool(auto_neutralize_color),
        "color_gains": list(color_gains),
        "summary": " · ".join(summary_parts),
    }
    return params, diagnostics


DEVELOP_PRESET_SCHEMA = "astra_develop_preset_v1"


def compute_rgb_histogram(
    image: np.ndarray,
    bins: int = 256,
    *,
    max_value: float | None = None,
) -> dict[str, Any]:
    """Calcula el histograma RGB + luminancia vectorizado en NumPy sobre ``[0, 1]``.

    Devuelve un diccionario con:
    - ``r``, ``g``, ``b``, ``l``: ``np.ndarray`` (``int64``) de longitud ``bins``
      (en monocromo ``r``, ``g``, ``b`` son copias de ``l``).
    - ``is_rgb``: ``bool`` indicando si la entrada es RGB 3 canales.
    - ``total_pixels``: número total de píxeles contabilizados.
    - ``clipped_low_pct``: porcentaje de píxeles en sombras recortadas (``<= 0.005``).
    - ``clipped_high_pct``: porcentaje de píxeles con recorte en altas luces (``>= 0.995``).
    """
    if bins < 2 or bins > 65536:
        raise ValueError(f"bins debe estar en [2, 65536], recibido: {bins}.")

    src = np.asarray(image)
    if src.ndim not in (2, 3) or (src.ndim == 3 and src.shape[2] != 3):
        raise ValueError(
            f"Forma de imagen no soportada para histograma: {src.shape} (esperado 2D o (H, W, 3))."
        )

    peak_ref = _infer_peak_value(src, max_value)
    inv_peak = np.float32(1.0 / max(peak_ref, 1e-6))
    norm = np.clip(src.astype(np.float32, copy=False) * inv_peak, np.float32(0.0), np.float32(1.0))

    scale = np.float32(bins - 1)
    total_pixels = int(norm.shape[0] * norm.shape[1])

    def _hist_1d(plane: np.ndarray) -> np.ndarray:
        idx = np.rint(plane.ravel() * scale).astype(np.int32, copy=False)
        np.clip(idx, 0, bins - 1, out=idx)
        return np.bincount(idx, minlength=bins).astype(np.int64, copy=False)

    if norm.ndim == 3:
        r_hist = _hist_1d(norm[:, :, 0])
        g_hist = _hist_1d(norm[:, :, 1])
        b_hist = _hist_1d(norm[:, :, 2])
        lum = _to_luminance_f32(norm)
        l_hist = _hist_1d(lum)
        low_mask = np.max(norm, axis=2) <= np.float32(0.005)
        high_mask = np.max(norm, axis=2) >= np.float32(0.995)
        is_rgb = True
    else:
        l_hist = _hist_1d(norm)
        r_hist = l_hist.copy()
        g_hist = l_hist.copy()
        b_hist = l_hist.copy()
        low_mask = norm <= np.float32(0.005)
        high_mask = norm >= np.float32(0.995)
        is_rgb = False

    clipped_low_pct = float(np.mean(low_mask, dtype=np.float64) * 100.0) if total_pixels > 0 else 0.0
    clipped_high_pct = float(np.mean(high_mask, dtype=np.float64) * 100.0) if total_pixels > 0 else 0.0

    return {
        "r": r_hist,
        "g": g_hist,
        "b": b_hist,
        "l": l_hist,
        "is_rgb": is_rgb,
        "total_pixels": total_pixels,
        "clipped_low_pct": round(clipped_low_pct, 4),
        "clipped_high_pct": round(clipped_high_pct, 4),
    }


def develop_params_to_preset_dict(
    params: DevelopParams,
    name: str = "",
) -> dict[str, Any]:
    """Serializa ``DevelopParams`` a un diccionario JSON auditable de preset de usuario."""
    from astra_core import __version__ as astra_version

    if not isinstance(params, DevelopParams):
        raise TypeError(f"Se esperaba DevelopParams, recibido: {type(params).__name__}.")

    return {
        "schema": DEVELOP_PRESET_SCHEMA,
        "astra_version": str(astra_version),
        "name": str(name).strip(),
        "parameters": {
            "rgb_align": bool(params.rgb_align),
            "max_rgb_shift": int(params.max_rgb_shift),
            "auto_neutralize_color": bool(params.auto_neutralize_color),
            "detail_strength": float(params.detail_strength),
            "fine_scale": float(params.fine_scale),
            "medium_scale": float(params.medium_scale),
            "denoise_strength": float(params.denoise_strength),
            "mineral_saturation": float(params.mineral_saturation),
            "black_point": float(params.black_point),
            "white_point": float(params.white_point),
            "gamma": float(params.gamma),
            "highlight_protection": float(params.highlight_protection),
            "color_gains": [float(g) for g in params.color_gains],
            "temperature": float(params.temperature),
            "tint": float(params.tint),
            "vibrance": float(params.vibrance),
            "sat_red_ochre": float(params.sat_red_ochre),
            "sat_yellow": float(params.sat_yellow),
            "sat_blue_cyan": float(params.sat_blue_cyan),
        },
    }


def develop_params_from_preset_dict(payload: dict[str, Any]) -> DevelopParams:
    """Valida, deserializa y acota un preset JSON a ``DevelopParams``.

    - Verifica ``schema == "astra_develop_preset_v1"`` y estructura ``parameters``.
    - Ignora campos desconocidos con seguridad y aplica valores por defecto para campos ausentes.
    - Acota todos los parámetros numéricos a su rango científico válido mediante ``clip``.
    - Lanza ``ValueError`` descriptivo si el archivo o los tipos son inválidos.
    """
    if not isinstance(payload, dict):
        raise ValueError("El preset debe ser un objeto JSON válido.")
    schema = payload.get("schema")
    if schema != DEVELOP_PRESET_SCHEMA:
        raise ValueError(
            f"Esquema de preset no soportado: {schema!r} (esperado {DEVELOP_PRESET_SCHEMA!r})."
        )
    raw = payload.get("parameters")
    if not isinstance(raw, dict):
        raise ValueError("El preset no contiene un bloque 'parameters' válido.")

    defaults = DevelopParams()

    def _as_bool(key: str, default: bool) -> bool:
        val = raw.get(key, default)
        if not isinstance(val, bool):
            raise ValueError(f"El campo '{key}' debe ser booleano, recibido: {val!r}.")
        return val

    def _as_int(key: str, default: int, lo: int, hi: int) -> int:
        val = raw.get(key, default)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"El campo '{key}' debe ser numérico, recibido: {val!r}.")
        if not math.isfinite(float(val)):
            raise ValueError(f"El campo '{key}' debe ser finito, recibido: {val!r}.")
        return int(np.clip(int(round(float(val))), lo, hi))

    def _as_float(key: str, default: float, lo: float, hi: float) -> float:
        val = raw.get(key, default)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"El campo '{key}' debe ser numérico, recibido: {val!r}.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"El campo '{key}' debe ser finito, recibido: {val!r}.")
        return float(np.clip(fval, lo, hi))

    gains_raw = raw.get("color_gains", defaults.color_gains)
    if (
        not isinstance(gains_raw, (list, tuple))
        or len(gains_raw) != 3
        or any(isinstance(g, bool) or not isinstance(g, (int, float)) or not math.isfinite(float(g)) for g in gains_raw)
    ):
        raise ValueError(
            f"El campo 'color_gains' debe ser una lista de 3 números finitos > 0, recibido: {gains_raw!r}."
        )
    gains = tuple(float(np.clip(float(g), 0.10, 10.0)) for g in gains_raw)

    black_point = _as_float("black_point", defaults.black_point, 0.0, 0.25)
    white_point = _as_float("white_point", defaults.white_point, 0.10, 1.00)
    if white_point <= black_point + 0.01:
        white_point = float(np.clip(black_point + 0.05, 0.10, 1.00))

    return DevelopParams(
        rgb_align=_as_bool("rgb_align", defaults.rgb_align),
        max_rgb_shift=_as_int("max_rgb_shift", defaults.max_rgb_shift, 0, 32),
        auto_neutralize_color=_as_bool("auto_neutralize_color", defaults.auto_neutralize_color),
        detail_strength=_as_float("detail_strength", defaults.detail_strength, 0.0, 2.0),
        fine_scale=_as_float("fine_scale", defaults.fine_scale, 0.0, 3.0),
        medium_scale=_as_float("medium_scale", defaults.medium_scale, 0.0, 3.0),
        denoise_strength=_as_float("denoise_strength", defaults.denoise_strength, 0.0, 2.0),
        mineral_saturation=_as_float("mineral_saturation", defaults.mineral_saturation, 0.0, 6.0),
        black_point=black_point,
        white_point=white_point,
        gamma=_as_float("gamma", defaults.gamma, 0.50, 2.00),
        highlight_protection=_as_float("highlight_protection", defaults.highlight_protection, 0.0, 1.0),
        color_gains=(gains[0], gains[1], gains[2]),
        temperature=_as_float("temperature", defaults.temperature, -100.0, 100.0),
        tint=_as_float("tint", defaults.tint, -100.0, 100.0),
        vibrance=_as_float("vibrance", defaults.vibrance, -100.0, 100.0),
        sat_red_ochre=_as_float("sat_red_ochre", defaults.sat_red_ochre, -100.0, 100.0),
        sat_yellow=_as_float("sat_yellow", defaults.sat_yellow, -100.0, 100.0),
        sat_blue_cyan=_as_float("sat_blue_cyan", defaults.sat_blue_cyan, -100.0, 100.0),
    )
