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

    dy: int | float
    dx: int | float
    response: float


@dataclass(frozen=True, slots=True)
class PreparedPhaseReference:
    """Estado precalculado en ``float32``/``complex64`` de la imagen de referencia."""

    shape: tuple[int, int]
    window_y: np.ndarray
    window_x: np.ndarray
    ref_fft: np.ndarray
    window_mode: str = "hann"


def _build_hann_1d(length: int) -> np.ndarray:
    if length <= 1:
        return np.ones(1, dtype=np.float32)
    return np.hanning(length).astype(np.float32)


def _build_tukey_1d(length: int, alpha: float = 0.2) -> np.ndarray:
    """Ventana Tukey 1D (plana en el interior, coseno suave en el borde)."""
    if length <= 1:
        return np.ones(1, dtype=np.float32)
    w = np.ones(length, dtype=np.float32)
    edge = max(1, int(round(alpha * (length - 1) / 2.0)))
    if edge * 2 >= length:
        return _build_hann_1d(length)
    idx = np.arange(edge, dtype=np.float64)
    taper = (0.5 * (1.0 - np.cos(np.pi * (idx + 0.5) / edge))).astype(np.float32)
    w[:edge] = taper
    w[-edge:] = taper[::-1]
    return w


def _border_median(lum: np.ndarray) -> np.float32:
    """Mediana robusta de los 4 bordes del frame para anular el fondo sin sesgo de ventana."""
    border = np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])
    return np.float32(np.median(border))


def _apply_centered_hann_inplace(
    lum: np.ndarray,
    window_y: np.ndarray,
    window_x: np.ndarray,
    *,
    window_mode: str = "hann",
) -> np.ndarray:
    """Resta el fondo/media y aplica ventana 2D separable in-place sin copias 2D extra."""
    if window_mode == "tukey":
        bg_val = _border_median(lum)
        lum -= bg_val
    else:
        mean_val = np.float32(np.mean(lum, dtype=np.float64))
        lum -= mean_val
    lum *= window_y[:, np.newaxis]
    lum *= window_x[np.newaxis, :]
    return lum


def prepare_phase_reference(
    reference_frame: np.ndarray,
    *,
    color_id: SerColorId | None = None,
    window: str = "hann",
) -> PreparedPhaseReference:
    """Precalcula los vectores de ventana 1D y la FFT real ``complex64`` de la referencia."""
    win_mode = window.strip().lower()
    if win_mode not in ("hann", "tukey"):
        raise ValueError(f"Ventana no soportada: {window!r} (use 'hann' o 'tukey').")

    ref_lum = to_luminance(reference_frame, color_id=color_id, dtype=np.float32).copy()
    height, width = ref_lum.shape
    if win_mode == "tukey":
        window_y = _build_tukey_1d(height)
        window_x = _build_tukey_1d(width)
    else:
        window_y = _build_hann_1d(height)
        window_x = _build_hann_1d(width)
    _apply_centered_hann_inplace(ref_lum, window_y, window_x, window_mode=win_mode)
    ref_fft = np.fft.rfft2(ref_lum).astype(np.complex64, copy=False)
    return PreparedPhaseReference(
        shape=(height, width),
        window_y=window_y,
        window_x=window_x,
        ref_fft=ref_fft,
        window_mode=win_mode,
    )


def _parabolic_peak_offset(v_prev: float, v_mid: float, v_next: float) -> float:
    """Ajuste parabólico 1D de 3 puntos alrededor de un máximo local.

    Devuelve un desplazamiento fraccional acotado en ``[-0.5, 0.5]``.
    """
    denom = v_prev - 2.0 * v_mid + v_next
    if denom >= -1e-12:
        return 0.0
    offset = 0.5 * (v_prev - v_next) / denom
    return float(np.clip(offset, -0.5, 0.5))


def _refine_phase_peak_subpixel(
    spec: np.ndarray,
    height: int,
    width: int,
    dy_int: int,
    dx_int: int,
    *,
    upsample_factor: int = 10,
) -> tuple[float, float, float]:
    """Refina un pico de correlación de fase con precisión subpíxel (< 0.01 px).

    Evalúa la DFT inversa exacta en una ventana local ``[-1, +1] px`` alrededor
    de ``(dy_int, dx_int)`` mediante producto matricial separable (Guizar-Sicairos
    et al., 2008) con paso ``1 / upsample_factor`` y aplica un ajuste parabólico
    final de 3 puntos en cada eje.
    """
    if upsample_factor < 2:
        raise ValueError(f"upsample_factor debe ser >= 2, recibido: {upsample_factor}")

    step = 1.0 / float(upsample_factor)
    grid_size = 2 * upsample_factor + 1
    offsets = np.linspace(-1.0, 1.0, grid_size, dtype=np.float64)
    y_grid = float(dy_int) + offsets
    x_grid = float(dx_int) + offsets

    ky = np.fft.fftfreq(height)
    kx = np.fft.rfftfreq(width)

    # Pesos de simetría Hermítica para reconstruir la DFT completa desde rfft2
    wx = np.full(kx.shape, 2.0, dtype=np.float64)
    wx[0] = 1.0
    if width % 2 == 0 and wx.size > 1:
        wx[-1] = 1.0

    ey = np.exp((2j * np.pi) * np.outer(y_grid, ky)).astype(np.complex64, copy=False)
    ex = (
        wx[:, np.newaxis] * np.exp((2j * np.pi) * np.outer(kx, x_grid))
    ).astype(np.complex64, copy=False)

    # Producto separable in-memory pequeño: (M, H) @ (H, W//2+1) @ (W//2+1, M)
    local_corr = np.real((ey @ spec) @ ex).astype(np.float64, copy=False)
    local_corr /= float(height * width)

    flat_idx = int(np.argmax(local_corr))
    my, mx = divmod(flat_idx, grid_size)
    peak_val = float(local_corr[my, mx])

    frac_y = 0.0
    if 0 < my < grid_size - 1:
        frac_y = _parabolic_peak_offset(
            float(local_corr[my - 1, mx]),
            float(local_corr[my, mx]),
            float(local_corr[my + 1, mx]),
        )

    frac_x = 0.0
    if 0 < mx < grid_size - 1:
        frac_x = _parabolic_peak_offset(
            float(local_corr[my, mx - 1]),
            float(local_corr[my, mx]),
            float(local_corr[my, mx + 1]),
        )

    dy_sub = float(y_grid[my] + frac_y * step)
    dx_sub = float(x_grid[mx] + frac_x * step)
    return dy_sub, dx_sub, peak_val


def estimate_phase_shift_from_prepared(
    prepared_ref: PreparedPhaseReference,
    target_frame: np.ndarray,
    *,
    color_id: SerColorId | None = None,
    subpixel: bool = False,
    upsample_factor: int = 10,
) -> ShiftEstimate:
    """Estima ``(dy, dx)`` de ``target_frame`` en ``float32``/``complex64`` in-place.

    Con ``subpixel=False`` (por defecto, compatible con v0.1.0) devuelve
    desplazamientos enteros ``(int, int)``. Con ``subpixel=True`` refina el pico
    mediante DFT local + ajuste parabólico (precisión < 0.01 px) y devuelve
    ``(float, float)``.
    """
    tgt_lum = to_luminance(target_frame, color_id=color_id, dtype=np.float32).copy()
    height, width = prepared_ref.shape
    if tgt_lum.shape != prepared_ref.shape:
        raise ValueError(
            f"Dimensiones incompatibles entre referencia {prepared_ref.shape} "
            f"y frame objetivo {tgt_lum.shape}."
        )

    _apply_centered_hann_inplace(
        tgt_lum,
        prepared_ref.window_y,
        prepared_ref.window_x,
        window_mode=prepared_ref.window_mode,
    )
    spec = np.fft.rfft2(tgt_lum).astype(np.complex64, copy=False)
    del tgt_lum

    # Espectro de potencia cruzado in-place: ref_fft * conj(tgt_fft)
    np.conj(spec, out=spec)
    spec *= prepared_ref.ref_fft

    magnitude = np.abs(spec)
    if float(np.max(magnitude)) <= float(_PHASE_EPS):
        return ShiftEstimate(
            dy=0.0 if subpixel else 0,
            dx=0.0 if subpixel else 0,
            response=0.0,
        )

    if not subpixel:
        magnitude += _PHASE_EPS
        spec /= magnitude
        del magnitude

        correlation = np.fft.irfft2(spec, s=(height, width))
        del spec

        flat_peak = int(np.argmax(correlation))
        peak_y, peak_x = divmod(flat_peak, width)
        response = float(correlation[peak_y, peak_x])
        del correlation

        dy = peak_y if peak_y <= height // 2 else peak_y - height
        dx = peak_x if peak_x <= width // 2 else peak_x - width
        return ShiftEstimate(dy=int(dy), dx=int(dx), response=response)

    # Pico grueso entero por correlación de fase blanqueada (robusto a gradientes)
    phase_spec = spec / (magnitude + _PHASE_EPS)
    del magnitude
    correlation = np.fft.irfft2(phase_spec, s=(height, width))
    del phase_spec

    flat_peak = int(np.argmax(correlation))
    peak_y, peak_x = divmod(flat_peak, width)
    response = float(correlation[peak_y, peak_x])
    del correlation

    dy = peak_y if peak_y <= height // 2 else peak_y - height
    dx = peak_x if peak_x <= width // 2 else peak_x - width

    # Refinamiento subpíxel sobre espectro cruzado ponderado paso-bajo (Guizar-Sicairos 2008)
    # para suprimir aliasing cerca de Nyquist manteniendo precisión < 0.02 px.
    ky = np.fft.fftfreq(height).astype(np.float32)
    kx = np.fft.rfftfreq(width).astype(np.float32)
    inv_2sig2 = np.float32(-0.5 / (0.18 * 0.18))
    lp_y = np.exp((ky * ky) * inv_2sig2)
    lp_x = np.exp((kx * kx) * inv_2sig2)
    spec *= lp_y[:, np.newaxis]
    spec *= lp_x[np.newaxis, :]

    dy_sub, dx_sub, _ = _refine_phase_peak_subpixel(
        spec,
        height,
        width,
        int(dy),
        int(dx),
        upsample_factor=upsample_factor,
    )
    del spec
    return ShiftEstimate(dy=dy_sub, dx=dx_sub, response=response)


def estimate_phase_shift(
    reference_frame: np.ndarray,
    target_frame: np.ndarray,
    *,
    color_id: SerColorId | None = None,
    subpixel: bool = False,
    upsample_factor: int = 10,
) -> ShiftEstimate:
    """Estima el desplazamiento correctivo ``(dy, dx)`` entre dos frames por correlación de fase."""
    win_mode = "tukey" if subpixel else "hann"
    prepared = prepare_phase_reference(reference_frame, color_id=color_id, window=win_mode)
    return estimate_phase_shift_from_prepared(
        prepared,
        target_frame,
        color_id=color_id,
        subpixel=subpixel,
        upsample_factor=upsample_factor,
    )


def estimate_subpixel_phase_shift(
    reference_frame: np.ndarray,
    target_frame: np.ndarray,
    *,
    color_id: SerColorId | None = None,
    upsample_factor: int = 10,
) -> ShiftEstimate:
    """Estima el desplazamiento correctivo subpíxel ``(dy, dx)`` entre dos frames."""
    return estimate_phase_shift(
        reference_frame,
        target_frame,
        color_id=color_id,
        subpixel=True,
        upsample_factor=upsample_factor,
    )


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
