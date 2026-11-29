"""Motor de revelado no destructivo post-apilado (Wavelets À Trous, RGB Align, Luna Mineral).

Opera exclusivamente en memoria sobre la imagen ya apilada en ``float32``
vectorizado in-place (sin promociones innecesarias a ``float64`` por capa) sin
modificar jamás el archivo ``.SER`` original ni el apilado crudo guardado.
Cero dependencias externas adicionales (NumPy puro).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from astra_core.planetary.align import (
    apply_shift_with_mask,
    estimate_phase_shift_from_prepared,
    prepare_phase_reference,
)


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


def develop_planetary_image(
    stacked_image: np.ndarray,
    *,
    rgb_align: bool = False,
    max_rgb_shift: int = 8,
    detail_strength: float = 0.0,
    fine_scale: float = 1.0,
    medium_scale: float = 0.6,
    denoise_strength: float = 0.2,
    mineral_saturation: float = 1.0,
    highlight_protection: float = 0.0,
    max_value: float | None = None,
    output_dtype: np.dtype | type = np.float64,
) -> DevelopResult:
    """Ejecuta el revelado científico no destructivo sobre una imagen ya apilada.

    Etapas aplicadas en ``float32`` vectorizado:
    1. **RGB Align automático** (si ``rgb_align=True`` en RGB): alinea R y B
       respecto a G por correlación de fase FFT acotada a ``±max_rgb_shift``.
    2. **Wavelets À Trous 2D en luminancia** (3 escalas B3-spline) con umbral
       suave basado en MAD para no amplificar ruido del fondo oscuro.
    3. **Luna Mineral** (``mineral_saturation``): suaviza y escala la crominancia
       separada ``(RGB - Y)`` preservando la luminancia ``Y``.
    4. **Protección de altas luces** (``highlight_protection``): compresión suave
       en altas luces para evitar quemar cráteres brillantes.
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
    if not (0.0 <= highlight_protection <= 1.0):
        raise ValueError(
            f"highlight_protection debe estar en [0.0, 1.0], recibido: {highlight_protection}."
        )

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

    # 2. Separación Luminancia / Crominancia (solo si hay wavelets o saturación mineral)
    need_lum_chroma = detail_strength > 0.0 or (is_rgb and abs(mineral_saturation - 1.0) > 1e-6)
    if need_lum_chroma:
        if is_rgb:
            lum = work[:, :, 0] * np.float32(0.299)
            lum += work[:, :, 1] * np.float32(0.587)
            lum += work[:, :, 2] * np.float32(0.114)
            chroma = work - lum[:, :, np.newaxis]
        else:
            lum = work
            chroma = None

        # 3. Wavelets À Trous 2D en luminancia (3 escalas B3-spline en float32)
        if detail_strength > 0.0 and lum.shape[0] >= 8 and lum.shape[1] >= 8:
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

        # 4. Luna Mineral (realce de crominancia suavizada en float32 preservando luminancia Y)
        if is_rgb and chroma is not None:
            if abs(mineral_saturation - 1.0) > 1e-6:
                sat_f32 = np.float32(mineral_saturation)
                if chroma.shape[0] >= 8 and chroma.shape[1] >= 8:
                    for ch in range(3):
                        sm = _atrous_b3_smooth(chroma[:, :, ch], step=1)
                        if mineral_saturation > 2.5:
                            sm = _atrous_b3_smooth(sm, step=2)
                        sm *= sat_f32
                        chroma[:, :, ch] = sm
                else:
                    chroma *= sat_f32
            work = chroma
            work += lum[:, :, np.newaxis]
        else:
            work = lum

    # 5. Protección de altas luces (roll-off suave tipo tanh sobre hombro en float32)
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

    np.clip(work, np.float32(0.0), peak_ref, out=work)

    params: dict[str, Any] = {
        "rgb_align": bool(rgb_align),
        "max_rgb_shift": int(max_rgb_shift),
        "detail_strength": float(detail_strength),
        "fine_scale": float(fine_scale),
        "medium_scale": float(medium_scale),
        "denoise_strength": float(denoise_strength),
        "mineral_saturation": float(mineral_saturation),
        "highlight_protection": float(highlight_protection),
    }

    target_dtype = np.dtype(output_dtype)
    out_image = work if work.dtype == target_dtype else work.astype(target_dtype)

    return DevelopResult(
        image=out_image,
        parameters=params,
        rgb_align_shifts=rgb_shifts,
        warnings=warnings,
    )
