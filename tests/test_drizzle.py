"""Pruebas científicas rigurosas para Drizzle multiframe subpíxel y mapas de confianza (v0.2.0)."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest
import tifffile

from astra_core import __version__ as ASTRA_VERSION
from astra_core.io.ser import SER_FILE_ID, SerColorId
from astra_core.planetary.align import estimate_subpixel_phase_shift
from astra_core.planetary.drizzle import (
    DrizzleAccumulator,
    compute_confidence_map,
    drizzle_accumulate,
    estimate_drizzle_memory_bytes,
    export_confidence_map,
)
from astra_core.planetary.pipeline import run_planetary_pipeline
from astra_core.planetary.stack import StreamingMeanStacker
from astra_core.provenance.record import compute_sha256

_HEADER_STRUCT = struct.Struct("<14siiiiiii40s40s40sqq")


def _encode_fixed_40(text: str) -> bytes:
    return text.encode("latin-1")[:40].ljust(40, b"\x00")


def _write_ser(
    path: Path,
    frames: list[np.ndarray],
    *,
    color_id: SerColorId = SerColorId.MONO,
    pixel_depth: int = 16,
) -> Path:
    height, width = frames[0].shape[:2]
    header = _HEADER_STRUCT.pack(
        SER_FILE_ID.encode("ascii"),
        1,
        int(color_id),
        1,
        width,
        height,
        pixel_depth,
        len(frames),
        _encode_fixed_40("ASTRA Drizzle Test"),
        _encode_fixed_40("Synthetic Sensor"),
        _encode_fixed_40("Synthetic Optics"),
        0,
        0,
    )
    dtype = np.dtype(np.uint8) if pixel_depth == 8 else np.dtype("<u2")
    with path.open("wb") as fh:
        fh.write(header)
        for frame in frames:
            fh.write(np.asarray(frame, dtype=dtype).tobytes())
    return path


def _make_highres_scene_4x(low_h: int = 64, low_w: int = 64) -> np.ndarray:
    """Escena de alta frecuencia en malla 4x (cráteres/anillos + doble estrella subpíxel)."""
    h4, w4 = low_h * 4, low_w * 4
    yy, xx = np.ogrid[:h4, :w4]
    cy, cx = h4 / 2.0, w4 / 2.0
    radius = min(h4, w4) * 0.32
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disk = r <= radius

    img = np.full((h4, w4), 2000.0, dtype=np.float64)
    r_norm = np.clip(r / radius, 0.0, 1.0)
    limb = np.sqrt(np.clip(1.0 - r_norm**2, 0.0, 1.0))

    # Anillos/cráteres finos cerca del límite de Nyquist del sensor 1x (periodo ~6.4 px en 4x = 1.6 px en 1x)
    rings = 0.5 + 0.5 * np.cos(2.0 * math.pi * r / 6.4)
    img[disk] = 8000.0 + 30000.0 * limb[disk] * (0.45 + 0.55 * rings[disk])

    # Doble estrella / doble pico subpíxel separado por 5.2 px en 4x (1.3 px en 1x, 2.6 px en 2x)
    sy = cy - radius * 0.35
    sx1 = cx - 2.6
    sx2 = cx + 2.6
    sigma = 1.4  # 0.35 px en 1x, 0.70 px en 2x
    star1 = np.exp(-0.5 * ((yy - sy) ** 2 + (xx - sx1) ** 2) / (sigma**2))
    star2 = np.exp(-0.5 * ((yy - sy) ** 2 + (xx - sx2) ** 2) / (sigma**2))
    img += 42000.0 * (star1 + star2)

    # Rille/borde fino brillante de 2.5 px de ancho en 4x
    rille = np.exp(-0.5 * ((yy - (cy + radius * 0.25)) / 1.2) ** 2) * disk
    img += 22000.0 * rille

    # PSF óptica realista (difracción Airy aproximada, sigma = 1.4 px en 4x = 0.35 px en 1x)
    ky4 = np.fft.fftfreq(h4)[:, np.newaxis]
    kx4 = np.fft.rfftfreq(w4)[np.newaxis, :]
    psf4 = np.exp(-2.0 * (math.pi**2) * (1.4**2) * (ky4**2 + kx4**2))
    img_opt = np.fft.irfft2(np.fft.rfft2(img) * psf4, s=(h4, w4))
    return np.clip(img_opt, 0.0, 65535.0)


def _shift_4x_grid(
    scene_4x: np.ndarray,
    disp_y_low: float,
    disp_x_low: float,
    *,
    bg_level: float = 2000.0,
) -> np.ndarray:
    """Traslada exactamente una escena 4x por ``(disp_y_low, disp_x_low)`` píxeles 1x."""
    dy4 = int(round(disp_y_low * 4.0))
    dx4 = int(round(disp_x_low * 4.0))
    h4, w4 = scene_4x.shape
    shifted = np.full((h4, w4), bg_level, dtype=np.float64)

    src_y = slice(max(0, -dy4), min(h4, h4 - dy4))
    dst_y = slice(max(0, dy4), min(h4, h4 + dy4))
    src_x = slice(max(0, -dx4), min(w4, w4 - dx4))
    dst_x = slice(max(0, dx4), min(w4, w4 + dx4))
    shifted[dst_y, dst_x] = scene_4x[src_y, src_x]
    return shifted


def _downsample_block_mean(arr: np.ndarray, factor: int) -> np.ndarray:
    """Integración exacta por área de píxel (bloque factor x factor)."""
    h, w = arr.shape[:2]
    return arr.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def _sample_shifted_lowres_frame(
    scene_4x: np.ndarray,
    disp_y_low: float,
    disp_x_low: float,
    *,
    bg_level: float = 2000.0,
) -> np.ndarray:
    """Genera un frame 1x con desplazamiento fraccional exacto (múltiplo de 0.25 px)."""
    return _downsample_block_mean(
        _shift_4x_grid(scene_4x, disp_y_low, disp_x_low, bg_level=bg_level),
        4,
    )


def _upscale_bilinear_2x(img: np.ndarray) -> np.ndarray:
    """Reescalado bilineal 2x alineado al centro de píxel (NumPy puro)."""
    h, w = img.shape
    y_coords = np.clip((np.arange(h * 2, dtype=np.float64) + 0.5) / 2.0 - 0.5, 0.0, h - 1.0)
    x_coords = np.clip((np.arange(w * 2, dtype=np.float64) + 0.5) / 2.0 - 0.5, 0.0, w - 1.0)

    y0 = np.floor(y_coords).astype(np.int64)
    x0 = np.floor(x_coords).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y_coords - y0)[:, np.newaxis]
    wx = (x_coords - x0)[np.newaxis, :]

    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _cubic_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pesos bicúbicos de Keys / Catmull-Rom (a = -0.5) para distancia fraccional t en [0, 1]."""
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    return w0, w1, w2, w3


def _upscale_bicubic_2x(img: np.ndarray) -> np.ndarray:
    """Reescalado bicúbico 2x (Catmull-Rom) alineado al centro de píxel (NumPy puro)."""
    h, w = img.shape
    y_coords = (np.arange(h * 2, dtype=np.float64) + 0.5) / 2.0 - 0.5
    x_coords = (np.arange(w * 2, dtype=np.float64) + 0.5) / 2.0 - 0.5

    y_base = np.floor(y_coords).astype(np.int64)
    x_base = np.floor(x_coords).astype(np.int64)
    ty = y_coords - y_base
    tx = x_coords - x_base

    wy = _cubic_weights(ty)
    wx = _cubic_weights(tx)

    # Paso separable en X
    temp = np.zeros((h, w * 2), dtype=np.float64)
    for k, w_k in zip((-1, 0, 1, 2), wx, strict=True):
        xi = np.clip(x_base + k, 0, w - 1)
        temp += img[:, xi] * w_k[np.newaxis, :]

    # Paso separable en Y
    out = np.zeros((h * 2, w * 2), dtype=np.float64)
    for k, w_k in zip((-1, 0, 1, 2), wy, strict=True):
        yi = np.clip(y_base + k, 0, h - 1)
        out += temp[yi, :] * w_k[:, np.newaxis]

    return out


def _psnr_and_rmse(reference: np.ndarray, candidate: np.ndarray, peak: float = 65535.0) -> tuple[float, float]:
    diff = candidate.astype(np.float64) - reference.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    if rmse == 0.0:
        return float("inf"), 0.0
    psnr = 20.0 * math.log10(peak / rmse)
    return psnr, rmse


def test_subpixel_phase_correlation_accuracy() -> None:
    """Verifica que el estimador subpíxel FFT alcanza error < 0.05 px en desplazamientos fraccionales."""
    scene_4x = _make_highres_scene_4x(64, 64)
    ref = _sample_shifted_lowres_frame(scene_4x, 0.0, 0.0)

    test_displacements = [
        (0.25, 0.50),
        (-0.75, 0.25),
        (2.50, -1.75),
        (-3.25, -2.50),
        (1.75, 2.25),
    ]
    for disp_y, disp_x in test_displacements:
        tgt = _sample_shifted_lowres_frame(scene_4x, disp_y, disp_x)
        est = estimate_subpixel_phase_shift(ref, tgt)
        err_y = abs(float(est.dy) - (-disp_y))
        err_x = abs(float(est.dx) - (-disp_x))
        assert err_y < 0.05, f"Error Y excesivo ({err_y:.4f} px) para disp=({disp_y}, {disp_x})"
        assert err_x < 0.05, f"Error X excesivo ({err_x:.4f} px) para disp=({disp_y}, {disp_x})"


def test_drizzle_2x_recovers_subpixel_resolution_over_classical_upscaling(tmp_path: Path) -> None:
    """Demuestra cuantitativamente que Drizzle 2.0x supera a bilineal y bicúbico sobre 1.0x."""
    rng = np.random.default_rng(20261129)
    low_h, low_w = 64, 64
    scene_4x = _make_highres_scene_4x(low_h, low_w)
    gt_2x = _downsample_block_mean(scene_4x, 2)

    # 16 frames cubriendo malla subpíxel 4x4 {0.0, 0.25, 0.50, 0.75}^2 con deriva entera moderada
    displacements: list[tuple[float, float]] = []
    frames_u16: list[np.ndarray] = []
    for gy in range(4):
        for gx in range(4):
            int_y = (gy - 1) if (gy + gx) % 2 == 0 else (1 - gy)
            int_x = (gx - 1) if (gy % 2 == 0) else (1 - gx)
            if gy == 0 and gx == 0:
                int_y, int_x = 0, 0
            disp_y = float(int_y) + 0.25 * gy
            disp_x = float(int_x) + 0.25 * gx
            displacements.append((disp_y, disp_x))
            clean_low = _sample_shifted_lowres_frame(scene_4x, disp_y, disp_x)
            noisy_low = clean_low + rng.normal(0.0, 220.0, size=clean_low.shape)
            frames_u16.append(np.clip(np.rint(noisy_low), 0, 65535).astype(np.uint16))

    # 1) Drizzle 2.0x directo con desplazamientos conocidos
    corrective_shifts = [(-dy, -dx) for dy, dx in displacements]
    drizzle_direct = drizzle_accumulate(
        frames_u16,
        corrective_shifts,
        scale=2.0,
        pixfrac=0.6,
    )

    # 2) Pipeline completo Drizzle 2.0x con estimación FFT subpíxel automática
    ser_path = _write_ser(tmp_path / "subpixel_craters.ser", frames_u16, pixel_depth=16)
    drizzle_pipe = run_planetary_pipeline(
        ser_path,
        tmp_path / "out_drizzle_2x.tiff",
        keep_percent=100.0,
        drizzle_scale=2.0,
        drizzle_pixfrac=0.6,
    )

    # 3) Baseline clásico 1.0x apilado + reescalado bilineal y bicúbico 2.0x
    stacker_1x = StreamingMeanStacker((low_h, low_w))
    for frame, (dy, dx) in zip(frames_u16, corrective_shifts, strict=True):
        stacker_1x.add_shifted_frame(frame, dy, dx)
    stacked_1x, _ = stacker_1x.finalize()
    upscaled_bilinear = _upscale_bilinear_2x(stacked_1x)
    upscaled_bicubic = _upscale_bicubic_2x(stacked_1x)

    # Evaluar en ROI interior (evitando bordes con cobertura parcial por deriva).
    # Para drizzle_pipe, comparamos frente al ground truth alineado al frame de referencia elegido.
    ref_dy, ref_dx = displacements[drizzle_pipe.selection.reference_index]
    gt_2x_ref = _downsample_block_mean(_shift_4x_grid(scene_4x, ref_dy, ref_dx), 2)

    roi = (slice(16, 112), slice(16, 112))
    psnr_d_direct, rmse_d_direct = _psnr_and_rmse(gt_2x[roi], drizzle_direct.image[roi])
    psnr_d_pipe, rmse_d_pipe = _psnr_and_rmse(gt_2x_ref[roi], drizzle_pipe.stacked_image[roi])
    psnr_bilin, rmse_bilin = _psnr_and_rmse(gt_2x[roi], upscaled_bilinear[roi])
    psnr_bicub, rmse_bicub = _psnr_and_rmse(gt_2x[roi], upscaled_bicubic[roi])

    # Contraste recuperado (desviación estándar en la zona de anillos y doble estrella)
    contrast_gt = float(np.std(gt_2x[roi]))
    contrast_drizzle = float(np.std(drizzle_direct.image[roi]))
    contrast_bicubic = float(np.std(upscaled_bicubic[roi]))

    assert psnr_d_direct > psnr_bicub + 2.0
    assert psnr_d_direct > psnr_bilin + 2.5
    assert rmse_d_direct < rmse_bicub * 0.80
    assert psnr_d_pipe > psnr_bicub + 1.5
    assert rmse_d_pipe < rmse_bicub * 0.85
    assert abs(contrast_drizzle - contrast_gt) < abs(contrast_bicubic - contrast_gt)


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("pixfrac", [0.6, 0.8, 1.0])
def test_drizzle_photometric_flux_conservation(scale: float, pixfrac: float) -> None:
    """Verifica conservación exacta de brillo superficial y flujo integrado tras Drizzle."""
    # Imagen uniforme + fuente compacta central sobre fondo constante
    h, w = 32, 32
    uniform_val = 12345.0
    uniform_frames = [np.full((h, w), uniform_val, dtype=np.float64) for _ in range(9)]
    shifts = [
        (0.0, 0.0),
        (0.33, 0.0),
        (0.66, 0.0),
        (0.0, 0.33),
        (0.33, 0.33),
        (0.66, 0.33),
        (0.0, 0.66),
        (0.33, 0.66),
        (0.66, 0.66),
    ]
    res_uniform = drizzle_accumulate(uniform_frames, shifts, scale=scale, pixfrac=pixfrac)
    valid = res_uniform.weight_map > 0.0
    assert np.allclose(res_uniform.image[valid], uniform_val, rtol=1e-12, atol=1e-9)

    # Conservación de flujo total en una fuente gaussiana centrada con desplazamiento nulo y pixfrac=1.0
    if pixfrac == 1.0:
        yy, xx = np.ogrid[:h, :w]
        source = 5000.0 * np.exp(-0.5 * ((yy - 15.5) ** 2 + (xx - 15.5) ** 2) / (3.0**2))
        res_src = drizzle_accumulate([source], [(0.0, 0.0)], scale=scale, pixfrac=1.0)
        flux_in = float(np.sum(source))
        flux_out_per_input_area = float(np.sum(res_src.image)) / (scale * scale)
        assert flux_out_per_input_area == pytest.approx(flux_in, rel=1e-12)


def test_coverage_borders_holes_and_confidence_map() -> None:
    """Verifica bordes con menor confianza, reporte de zero_weight_fraction y fill_holes explícito."""
    h, w = 24, 24
    # 1) Bordes desplazados: centro tiene 100% de frames, esquinas tienen menos cobertura -> menor confianza
    frames = [np.full((h, w), 10000.0, dtype=np.float64) for _ in range(5)]
    shifts = [(0.0, 0.0), (3.0, 2.0), (-3.0, -2.0), (2.0, -3.0), (-2.0, 3.0)]
    res_shifted = drizzle_accumulate(frames, shifts, scale=2.0, pixfrac=0.8)

    center_conf = float(np.mean(res_shifted.confidence_map[18:30, 18:30]))
    corner_conf = float(np.mean(res_shifted.confidence_map[:6, :6]))
    assert center_conf > 0.95
    assert corner_conf < center_conf * 0.75

    # 2) Protección contra huecos (1 solo frame con pixfrac=0.3 y shift=(0.25, 0.25) a escala 2.0x ->
    # cada gota cae dentro de 1 solo píxel de salida dejando huecos exactos weight==0 en los adyacentes)
    single_frame = [np.full((16, 16), 20000.0, dtype=np.float64)]
    res_holes = drizzle_accumulate(single_frame, [(0.25, 0.25)], scale=2.0, pixfrac=0.3, fill_holes=False)
    assert res_holes.metrics.zero_weight_pixels > 0
    assert res_holes.metrics.zero_weight_fraction > 0.0
    assert res_holes.metrics.holes_filled is False
    holes_mask = res_holes.weight_map == 0.0
    assert np.all(res_holes.confidence_map[holes_mask] == 0.0)
    assert np.all(res_holes.image[holes_mask] == 0.0)
    assert any("weight==0" in msg for msg in res_holes.warnings)

    # Con fill_holes=True se rellena la señal pero weight_map y confidence_map siguen marcando 0.0
    res_filled = drizzle_accumulate(single_frame, [(0.25, 0.25)], scale=2.0, pixfrac=0.3, fill_holes=True)
    assert res_filled.metrics.holes_filled is True
    assert res_filled.metrics.holes_filled_count > 0
    assert np.all(res_filled.confidence_map[holes_mask] == 0.0)
    assert np.all(res_filled.weight_map[holes_mask] == 0.0)
    assert float(np.mean(res_filled.image[holes_mask])) > 19000.0

    # 3) Penalización por varianza temporal anómala
    w_map = np.full((16, 16), 10.0, dtype=np.float64)
    v_map = np.full((16, 16), 100.0, dtype=np.float64)
    v_map[8, 8] = 500000.0  # Artefacto/seeing extremo puntual
    conf = compute_confidence_map(w_map, v_map)
    assert conf[2, 2] == pytest.approx(1.0, abs=1e-5)
    assert conf[8, 8] < 0.2


def test_drizzle_pipeline_reproducibility_provenance_and_confidence_export(tmp_path: Path) -> None:
    """Verifica determinismo exacto, trazabilidad completa en .provenance.json y exportación de confianza."""
    rng = np.random.default_rng(12345)
    scene_4x = _make_highres_scene_4x(32, 32)
    frames_rgb: list[np.ndarray] = []
    for dy, dx in [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (1.0, -0.5), (-0.5, 1.0)]:
        gray = _sample_shifted_lowres_frame(scene_4x, dy, dx)
        rgb = np.stack(
            [
                np.clip(gray + rng.normal(0.0, 150.0, size=gray.shape), 0, 65535),
                np.clip(gray * 0.9 + rng.normal(0.0, 150.0, size=gray.shape), 0, 65535),
                np.clip(gray * 0.8 + rng.normal(0.0, 150.0, size=gray.shape), 0, 65535),
            ],
            axis=-1,
        ).astype(np.uint16)
        frames_rgb.append(rgb)

    ser_path = _write_ser(
        tmp_path / "moon_rgb.ser",
        frames_rgb,
        color_id=SerColorId.RGB,
        pixel_depth=16,
    )
    original_sha256 = compute_sha256(ser_path)

    conf_tiff = tmp_path / "out1_confidence.tiff"
    conf_png = tmp_path / "out2_confidence.png"

    res1 = run_planetary_pipeline(
        ser_path,
        tmp_path / "out1.tiff",
        keep_percent=100.0,
        drizzle_scale=1.5,
        drizzle_pixfrac=0.75,
        export_confidence_path=conf_tiff,
        confidence_colormap="grayscale",
    )
    res2 = run_planetary_pipeline(
        ser_path,
        tmp_path / "out2.tiff",
        keep_percent=100.0,
        drizzle_scale=1.5,
        drizzle_pixfrac=0.75,
        export_confidence_path=conf_png,
        confidence_colormap="heatmap",
    )

    # Reproducibilidad bit a bit
    assert np.array_equal(res1.stacked_image, res2.stacked_image)
    assert np.array_equal(res1.coverage_map, res2.coverage_map)
    assert res1.confidence_map is not None and res2.confidence_map is not None
    assert np.array_equal(res1.confidence_map, res2.confidence_map)
    assert res1.stacked_image.shape == (48, 48, 3)
    assert res1.confidence_map.shape == (48, 48)
    assert res1.confidence_map.dtype == np.float32

    # Exportación de mapas de confianza (TIFF 16-bit y PNG heatmap RGB)
    assert conf_tiff.exists()
    loaded_conf_tiff = tifffile.imread(conf_tiff)
    assert loaded_conf_tiff.shape == (48, 48)
    assert loaded_conf_tiff.dtype == np.uint16
    assert conf_png.exists()
    assert conf_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    # Metadatos Drizzle completos en .provenance.json
    prov = json.loads(res1.provenance_path.read_text(encoding="utf-8"))
    assert prov["astra_version"] == ASTRA_VERSION
    assert prov["input"]["sha256"] == original_sha256
    ops = {op["algorithm"]: op for op in prov["operations"]}
    assert "planetary_align_phase_correlation_subpixel_fft" in ops
    assert "planetary_stack_drizzle_float64" in ops

    drizzle_metrics = ops["planetary_stack_drizzle_float64"]["metrics"]
    for key in (
        "drizzle_scale",
        "drizzle_pixfrac",
        "min_coverage",
        "median_coverage",
        "zero_weight_fraction",
        "mean_confidence",
    ):
        assert key in drizzle_metrics
    assert drizzle_metrics["drizzle_scale"] == pytest.approx(1.5)
    assert drizzle_metrics["drizzle_pixfrac"] == pytest.approx(0.75)
    assert 0.0 <= drizzle_metrics["mean_confidence"] <= 1.0

    # Inmutabilidad del .SER original
    assert compute_sha256(ser_path) == original_sha256


def test_drizzle_memory_estimate_and_local_patch_support() -> None:
    """Verifica estimación de memoria para 24.7 MP y acumulación por parches locales (APs)."""
    mem_24mp_2x = estimate_drizzle_memory_bytes((4051, 6096, 3), 2.0)
    # 8102 * 12192 * (3*8 + 28) bytes ~= 4.78 GiB
    assert mem_24mp_2x > 4 * 1024**3

    acc = DrizzleAccumulator((32, 32), scale=2.0, pixfrac=0.8)
    patch = np.full((16, 16), 5000.0, dtype=np.float64)
    sw = np.ones((16, 16), dtype=np.float64)
    assert acc.add_frame(patch, dy=0.5, dx=-0.25, region_offset=(8, 8), spatial_weight=sw)
    res = acc.finalize()
    assert res.image.shape == (64, 64)
    assert res.image[32, 32] == pytest.approx(5000.0, rel=1e-12)
    assert res.weight_map[0, 0] == 0.0
    assert res.confidence_map[0, 0] == 0.0
