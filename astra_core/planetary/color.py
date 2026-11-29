"""Balance de canales / blancos lineal, opcional y científicamente trazable.

Por defecto (``color_balance="none"``) no altera los datos crudos apilados.
Cuando el usuario lo activa explícitamente:
- ``"auto_neutral"``: estima el pedestal de fondo oscuro por canal
  ``(bg_r, bg_g, bg_b)``, alinea los tres pedestales a un nivel base neutro
  común ``bg_ref`` y aplica ganancias lineales ``(gain_r, gain_g, gain_b)``
  sobre la señal por encima del fondo ``(img - bg_c) * gain_c + bg_ref``
  protegiendo altas luces frente a clipping. Así se neutraliza el objeto sin
  teñir el cielo oscuro.
- ``"manual"``: aplica ganancias explícitas ``(gain_r, gain_g, gain_b)``.

Todos los parámetros (modo, pedestales y ganancias exactas) se devuelven en
``ColorBalanceResult`` para su registro obligatorio en ``ProvenanceRecord``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

ColorBalanceMode = Literal["none", "auto_neutral", "manual"]
VALID_COLOR_BALANCE_MODES = frozenset({"none", "auto_neutral", "manual"})
_CHUNK_ROWS = 512


@dataclass(frozen=True, slots=True)
class ColorBalanceResult:
    """Resumen auditable del balance de canales aplicado."""

    mode: ColorBalanceMode
    applied: bool
    gains: tuple[float, float, float]
    background_pedestals: tuple[float, float, float] = (0.0, 0.0, 0.0)
    background_reference: float = 0.0
    warning: str | None = None

    @property
    def gain_r(self) -> float:
        return self.gains[0]

    @property
    def gain_g(self) -> float:
        return self.gains[1]

    @property
    def gain_b(self) -> float:
        return self.gains[2]

    def to_dict(self) -> dict[str, Any]:
        return {
            "color_balance_mode": self.mode,
            "applied": self.applied,
            "gain_r": self.gain_r,
            "gain_g": self.gain_g,
            "gain_b": self.gain_b,
            "background_pedestal_r": self.background_pedestals[0],
            "background_pedestal_g": self.background_pedestals[1],
            "background_pedestal_b": self.background_pedestals[2],
            "background_reference": self.background_reference,
            "warning": self.warning,
        }


def _validate_gains(gains: tuple[float, float, float]) -> tuple[float, float, float]:
    if len(gains) != 3:
        raise ValueError(f"Se esperan exactamente 3 ganancias (R, G, B), recibido: {gains}.")
    validated: list[float] = []
    for val in gains:
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(
                f"Las ganancias de color deben ser finitas y > 0, recibido: {gains}."
            )
        validated.append(fval)
    return (validated[0], validated[1], validated[2])


def estimate_auto_neutral_parameters(
    rgb_image: np.ndarray,
    *,
    max_value: float | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Estima ``(gains, bg_pedestals, bg_ref)`` para neutralizar objeto y fondo.

    1. Estima el pedestal de fondo ``bg_c`` por canal en el 15% más oscuro.
    2. Define el pedestal neutro común ``bg_ref = min(bg_r, bg_g, bg_b)``.
    3. Estima la señal sobre el fondo ``(med_signal_c - bg_c)`` en los píxeles
       iluminados (excluyendo fondo oscuro y picos > p99) y calcula ganancias
       lineales para igualar los tres canales sin amplificar el pedestal.
    4. Protege altas luces frente a clipping si ``max_value`` está definido.
    """
    arr = np.asarray(rgb_image)
    height, width = arr.shape[:2]
    sy = max(1, height // 256)
    sx = max(1, width // 256)
    sample = arr[::sy, ::sx, :].astype(np.float64, copy=False)

    lum = (sample[:, :, 0] + sample[:, :, 1] + sample[:, :, 2]) / 3.0
    p10 = float(np.percentile(lum, 10.0))
    p15 = float(np.percentile(lum, 15.0))
    p99 = float(np.percentile(lum, 99.0))

    bg_mask = lum <= p15
    if int(np.count_nonzero(bg_mask)) < 16:
        bg_mask = lum <= float(np.percentile(lum, 25.0))

    bg_r = float(np.median(sample[:, :, 0][bg_mask]))
    bg_g = float(np.median(sample[:, :, 1][bg_mask]))
    bg_b = float(np.median(sample[:, :, 2][bg_mask]))
    bg_pedestals = (bg_r, bg_g, bg_b)
    bg_ref = float(min(bg_r, bg_g, bg_b))

    bg_threshold = p10 + 0.15 * max(p99 - p10, 0.0)
    signal_mask = (lum >= bg_threshold) & (lum <= p99)
    if int(np.count_nonzero(signal_mask)) < 32:
        signal_mask = lum > p15
    if not np.any(signal_mask):
        return (1.0, 1.0, 1.0), bg_pedestals, bg_ref

    sig_r = float(np.median(sample[:, :, 0][signal_mask])) - bg_r
    sig_g = float(np.median(sample[:, :, 1][signal_mask])) - bg_g
    sig_b = float(np.median(sample[:, :, 2][signal_mask])) - bg_b

    if min(sig_r, sig_g, sig_b) <= 1e-6:
        return (1.0, 1.0, 1.0), bg_pedestals, bg_ref

    target_sig = (sig_r + sig_g + sig_b) / 3.0
    gains = [target_sig / sig_r, target_sig / sig_g, target_sig / sig_b]

    # Proteger altas luces frente a clipping si se conoce el techo del rango dinámico
    if max_value is not None and max_value > 0.0:
        peak_sig_after = max(
            max(float(np.percentile(sample[:, :, ch], 99.5)) - bg_pedestals[ch], 0.0)
            * gains[ch]
            for ch in range(3)
        )
        headroom = max(max_value * 0.99 - bg_ref, 1.0)
        if peak_sig_after > headroom and peak_sig_after > 0.0:
            scale = headroom / peak_sig_after
            gains = [g * scale for g in gains]

    return (float(gains[0]), float(gains[1]), float(gains[2])), bg_pedestals, bg_ref


def estimate_auto_neutral_gains(
    rgb_image: np.ndarray,
    *,
    max_value: float | None = None,
) -> tuple[float, float, float]:
    """Atajo retrocompatible que devuelve únicamente ``(gain_r, gain_g, gain_b)``."""
    gains, _, _ = estimate_auto_neutral_parameters(rgb_image, max_value=max_value)
    return gains


def apply_color_balance(
    image: np.ndarray,
    *,
    mode: ColorBalanceMode = "none",
    manual_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
    max_value: float | None = None,
) -> tuple[np.ndarray, ColorBalanceResult]:
    """Aplica balance de canales lineal solo si el usuario lo solicita explícitamente.

    En imágenes monocromas ignora limpiamente el balance devolviendo una
    advertencia auditable.
    """
    norm_mode = mode.strip().lower()
    if norm_mode not in VALID_COLOR_BALANCE_MODES:
        raise ValueError(
            f"color_balance inválido: {mode!r}. "
            f"Opciones válidas: {sorted(VALID_COLOR_BALANCE_MODES)}."
        )

    if norm_mode == "none":
        return image, ColorBalanceResult(
            mode="none",
            applied=False,
            gains=(1.0, 1.0, 1.0),
        )

    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        return arr, ColorBalanceResult(
            mode=norm_mode,  # type: ignore[arg-type]
            applied=False,
            gains=(1.0, 1.0, 1.0),
            warning=(
                f"Balance de color '{norm_mode}' omitido: la imagen de salida no es RGB "
                f"de 3 canales (forma={arr.shape})."
            ),
        )

    if norm_mode == "auto_neutral":
        gains, bg_pedestals, bg_ref = estimate_auto_neutral_parameters(
            arr,
            max_value=max_value,
        )
    else:
        gains = _validate_gains(manual_gains)
        bg_pedestals = (0.0, 0.0, 0.0)
        bg_ref = 0.0

    out = np.empty(arr.shape, dtype=np.float64)
    gain_vec = np.array(gains, dtype=np.float64)
    bg_vec = np.array(bg_pedestals, dtype=np.float64)
    has_bg_shift = norm_mode == "auto_neutral"

    height = arr.shape[0]
    for y0 in range(0, height, _CHUNK_ROWS):
        y1 = min(height, y0 + _CHUNK_ROWS)
        chunk = arr[y0:y1].astype(np.float64, copy=True)
        if has_bg_shift:
            chunk -= bg_vec
            chunk *= gain_vec
            chunk += bg_ref
        else:
            chunk *= gain_vec
        if max_value is not None:
            np.clip(chunk, 0.0, float(max_value), out=chunk)
        else:
            np.maximum(chunk, 0.0, out=chunk)
        out[y0:y1] = chunk

    return out, ColorBalanceResult(
        mode=norm_mode,  # type: ignore[arg-type]
        applied=True,
        gains=gains,
        background_pedestals=bg_pedestals,
        background_reference=bg_ref,
    )
