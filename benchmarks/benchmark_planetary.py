"""Laboratorio reproducible de benchmarks Planetaria/Lunar para ASTRA v0.1.

Soporta dos modos de ejecución:
1. Modo sintético reproducible (``--synthetic``):
   Genera un archivo ``.SER`` en streaming con imagen de referencia limpia
   (*ground truth*), seeing/desenfoque variable, desplazamientos ``(dy, dx)``
   conocidos y ruido gaussiano. Mide tiempos por etapa, FPS, pico de memoria
   Python (``tracemalloc``), PSNR frente al *ground truth* y reducción de ruido.
2. Modo dataset real y comparación contra baseline externo
   (``--input <archivo.ser> [--baseline <imagen_autostakkert.tif>]``):
   Ejecuta ASTRA sobre un ``.SER`` real y, opcionalmente, compara de forma
   objetiva la salida de ASTRA frente a una imagen baseline externa (p. ej.
   AutoStakkert!).

Los reportes se guardan en JSON y Markdown dentro de ``benchmarks/results/``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import struct
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

# Permitir ejecución directa con `python benchmarks/benchmark_planetary.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from astra_core import __version__ as ASTRA_VERSION
from astra_core.io.ser import SER_FILE_ID, EndianMode, SerColorId, SerReader
from astra_core.planetary.align import apply_shift_with_mask
from astra_core.planetary.quality import score_frame_sharpness, to_luminance
from astra_core.planetary.stack import AlignmentMode, run_planetary_pipeline

_HEADER_STRUCT = struct.Struct("<14siiiiiii40s40s40sqq")
_METRIC_ALIASES = {
    "sobel": "sobel_gradient_energy",
    "laplacian": "laplacian_variance",
}
_BACKGROUND_LEVEL_16B = 2000.0
_MAX_16B = 65535.0


def _encode_fixed_40(text: str) -> bytes:
    return text.encode("latin-1")[:40].ljust(40, b"\x00")


def _box_blur(image: np.ndarray, passes: int) -> np.ndarray:
    """Desenfoque 2D determinista en NumPy puro para simular seeing variable."""
    out = image.astype(np.float64, copy=True)
    for _ in range(passes):
        padded = np.pad(out, 1, mode="edge")
        out = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 1:-1]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        ) / 9.0
    return out


def make_synthetic_planet_ground_truth(height: int, width: int) -> tuple[np.ndarray, float]:
    """Construye una escena planetaria 16-bit de referencia con detalles finos."""
    yy, xx = np.ogrid[:height, :width]
    cy, cx = height / 2.0, width / 2.0
    radius = max(14.0, min(height, width) * 0.24)
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    disk = r2 <= radius**2

    img = np.full((height, width), _BACKGROUND_LEVEL_16B, dtype=np.float64)

    r_norm = np.sqrt(np.clip(r2 / (radius**2), 0.0, 1.0))
    limb = np.sqrt(np.clip(1.0 - r_norm**2, 0.0, 1.0))

    freq_y = 2.0 * math.pi / max(radius * 0.45, 4.0)
    freq_x = 2.0 * math.pi / max(radius * 0.70, 5.0)
    bands = 1.0 + 0.30 * np.sin((yy - cy) * freq_y) + 0.18 * np.cos((xx - cx) * freq_x)
    img[disk] = 9000.0 + 34000.0 * limb[disk] * bands[disk]

    # Mancha ovalada brillante (análoga a Gran Mancha Roja)
    spot_r = max(3.0, radius * 0.19)
    spot = ((yy - (cy + radius * 0.28)) ** 2 + (xx - (cx - radius * 0.30)) ** 2) <= spot_r**2
    img[spot] = 56000.0

    # Anillo/cráter fino de alto contraste
    crater_r2 = (yy - (cy - radius * 0.34)) ** 2 + (xx - (cx + radius * 0.26)) ** 2
    inner = max(1.5, radius * 0.10)
    outer = max(2.8, radius * 0.16)
    img[(crater_r2 >= inner**2) & (crater_r2 <= outer**2)] = 58000.0

    return np.clip(img, 0.0, _MAX_16B), radius


def generate_synthetic_ser_streaming(
    ser_path: Path,
    *,
    num_frames: int,
    width: int,
    height: int,
    seed: int,
    noise_sigma: float = 1200.0,
    max_shift: int = 8,
) -> dict[str, Any]:
    """Genera un archivo ``.SER`` 16-bit mono en streaming frame a frame."""
    rng = np.random.default_rng(seed)
    ground_truth, radius = make_synthetic_planet_ground_truth(height, width)

    # Precalcular pocos niveles discretos de desenfoque para generar cientos de frames rápido
    blur_levels = {
        0: ground_truth,
        1: _box_blur(ground_truth, 1),
        3: _box_blur(ground_truth, 3),
        6: _box_blur(ground_truth, 6),
        9: _box_blur(ground_truth, 9),
    }

    sharp_count = max(1, int(round(num_frames * 0.30)))
    medium_count = max(0, int(round(num_frames * 0.35)))
    blurry_count = max(0, num_frames - sharp_count - medium_count)

    frame_blur_passes = (
        [0] * sharp_count
        + list(rng.choice([1, 3], size=medium_count))
        + list(rng.choice([6, 9], size=blurry_count))
    )
    frame_blur_passes = [int(p) for p in frame_blur_passes[:num_frames]]
    rng.shuffle(frame_blur_passes)

    effective_max_shift = min(max_shift, max(1, min(height, width) // 16))
    displacements: list[tuple[int, int]] = [
        (
            int(rng.integers(-effective_max_shift, effective_max_shift + 1)),
            int(rng.integers(-effective_max_shift, effective_max_shift + 1)),
        )
        for _ in range(num_frames)
    ]

    header = _HEADER_STRUCT.pack(
        SER_FILE_ID.encode("ascii"),
        1,
        int(SerColorId.MONO),
        1,
        width,
        height,
        16,
        num_frames,
        _encode_fixed_40("ASTRA Benchmark"),
        _encode_fixed_40("Synthetic Sensor 16-bit"),
        _encode_fixed_40("Synthetic Planetary Optics"),
        0,
        0,
    )

    with ser_path.open("wb") as fh:
        fh.write(header)
        for idx in range(num_frames):
            base = blur_levels[frame_blur_passes[idx]]
            dy, dx = displacements[idx]
            shifted, mask = apply_shift_with_mask(base, dy, dx)
            shifted[~mask] = _BACKGROUND_LEVEL_16B
            noisy = shifted + rng.normal(0.0, noise_sigma, size=(height, width))
            frame_u16 = np.clip(np.rint(noisy), 0.0, _MAX_16B).astype(np.dtype("<u2"))
            fh.write(frame_u16.tobytes())

    return {
        "ground_truth": ground_truth,
        "planet_radius": radius,
        "displacements": displacements,
        "blur_passes": frame_blur_passes,
        "noise_sigma": noise_sigma,
        "max_shift": effective_max_shift,
    }


def compute_psnr(reference: np.ndarray, candidate: np.ndarray, *, data_range: float = _MAX_16B) -> float:
    """Calcula el PSNR en dB entre una referencia limpia y una imagen candidata."""
    diff = reference.astype(np.float64) - candidate.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * math.log10((data_range * data_range) / mse))


def _load_image_for_comparison(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        return np.asarray(tifffile.imread(path))
    if suffix in (".fit", ".fits", ".fts"):
        from astropy.io import fits

        with fits.open(path) as hdul:
            data = np.asarray(hdul[0].data)
        if data.ndim == 3 and data.shape[0] == 3:
            data = np.moveaxis(data, 0, -1)
        return data
    raise ValueError(
        f"Formato de imagen baseline no soportado: {path.suffix} (use TIFF o FITS)."
    )


def extract_interior_roi(
    image: np.ndarray,
    *,
    common_shape: tuple[int, int] | None = None,
    roi_margin: float = 0.05,
) -> np.ndarray:
    """Recorta la región interior común excluyendo bordes expandidos o negros.

    Si ``common_shape=(H, W)`` se especifica y la imagen es más grande (p. ej.
    por ``expand=True`` en AutoStakkert!), primero centra al tamaño común y luego
    recorta ``roi_margin`` en cada uno de los cuatro lados.
    """
    if roi_margin < 0.0 or roi_margin >= 0.45:
        raise ValueError(
            f"roi_margin debe estar en [0.0, 0.45), recibido: {roi_margin}."
        )
    arr = np.asarray(image)
    height, width = arr.shape[:2]

    if common_shape is not None:
        target_h = min(height, common_shape[0])
        target_w = min(width, common_shape[1])
        y0 = (height - target_h) // 2
        x0 = (width - target_w) // 2
        arr = arr[y0 : y0 + target_h, x0 : x0 + target_w]
        height, width = arr.shape[:2]

    margin_y = int(round(height * roi_margin))
    margin_x = int(round(width * roi_margin))
    if height - 2 * margin_y < 3 or width - 2 * margin_x < 3:
        return arr
    return arr[margin_y : height - margin_y, margin_x : width - margin_x]


def analyze_image_metrics(image: np.ndarray) -> dict[str, Any]:
    """Calcula métricas objetivas de calidad para comparación entre salidas."""
    arr = np.asarray(image)
    lum = to_luminance(arr)
    dtype = arr.dtype

    if np.issubdtype(dtype, np.integer):
        scale_max = float(np.iinfo(dtype).max)
    else:
        max_val = float(np.max(lum)) if lum.size else 1.0
        scale_max = 65535.0 if max_val > 255.0 else (255.0 if max_val > 1.0 else 1.0)

    lum_norm = np.clip(lum / scale_max, 0.0, 1.0) if scale_max > 0 else lum
    sobel_norm = score_frame_sharpness(lum_norm, method="sobel_gradient_energy")
    lap_norm = score_frame_sharpness(lum_norm, method="laplacian_variance")

    # Estimación robusta de ruido de fondo en el 15% de píxeles más oscuros (vía MAD)
    p15 = float(np.percentile(lum_norm, 15.0))
    bg_pixels = lum_norm[lum_norm <= p15]
    if bg_pixels.size > 1:
        bg_med = float(np.median(bg_pixels))
        mad = float(np.median(np.abs(bg_pixels - bg_med)))
        bg_noise_sigma_norm = 1.4826 * mad
        bg_std_norm = float(np.std(bg_pixels))
    else:
        bg_noise_sigma_norm = 0.0
        bg_std_norm = 0.0

    # Clipping / saturación
    if np.issubdtype(dtype, np.integer):
        black_clip_pct = float(np.mean(arr <= 0) * 100.0)
        white_clip_pct = float(np.mean(arr >= np.iinfo(dtype).max) * 100.0)
    else:
        black_clip_pct = float(np.mean(lum_norm <= 0.0) * 100.0)
        white_clip_pct = float(np.mean(lum_norm >= 1.0 - 1e-6) * 100.0)

    return {
        "shape": list(arr.shape),
        "dtype": str(dtype),
        "min": float(np.min(lum)),
        "max": float(np.max(lum)),
        "p01": float(np.percentile(lum, 1.0)),
        "p99": float(np.percentile(lum, 99.0)),
        "mean": float(np.mean(lum)),
        "dynamic_range_norm": float(np.percentile(lum_norm, 99.9) - np.percentile(lum_norm, 0.1)),
        "sobel_sharpness_norm": sobel_norm,
        "laplacian_sharpness_norm": lap_norm,
        "bg_noise_mad_norm": bg_noise_sigma_norm,
        "bg_noise_std_norm": bg_std_norm,
        "black_clip_percent": black_clip_pct,
        "white_clip_percent": white_clip_pct,
    }


def _collect_hardware_context() -> dict[str, str]:
    return {
        "astra_version": ASTRA_VERSION,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }


def run_synthetic_benchmark(
    *,
    num_frames: int = 200,
    width: int = 640,
    height: int = 480,
    seed: int = 20261128,
    keep_percent: float = 25.0,
    metric: str = "sobel",
    output_format: str = "tiff",
    bit_depth: int = 16,
    alignment_mode: AlignmentMode = "global",
    ap_size: int = 128,
    ap_overlap: float = 0.5,
    output_dir: Path | str = _REPO_ROOT / "benchmarks" / "results",
) -> tuple[dict[str, Any], Path, Path]:
    """Ejecuta el benchmark sintético reproducible y guarda reportes JSON y Markdown."""
    results_dir = Path(output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    quality_method = _METRIC_ALIASES[metric]

    with tempfile.TemporaryDirectory(prefix="astra_bench_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        ser_path = tmp_dir / f"synthetic_{num_frames}f_{width}x{height}_s{seed}.ser"
        out_ext = "tiff" if output_format == "tiff" else "fits"
        out_path = tmp_dir / f"stacked_output.{out_ext}"

        t_gen = time.perf_counter()
        synth = generate_synthetic_ser_streaming(
            ser_path,
            num_frames=num_frames,
            width=width,
            height=height,
            seed=seed,
        )
        gen_time_s = time.perf_counter() - t_gen
        ser_size_bytes = ser_path.stat().st_size

        # Medición de rendimiento y pico de memoria Python (solo ejecución del pipeline)
        tracemalloc.start()
        try:
            t_start = time.perf_counter()
            result = run_planetary_pipeline(
                ser_path=ser_path,
                output_path=out_path,
                keep_percent=keep_percent,
                output_format=output_format,
                quality_method=quality_method,
                bit_depth=bit_depth,
                alignment_mode=alignment_mode,
                ap_size=ap_size,
                ap_overlap=ap_overlap,
            )
            total_wall_s = time.perf_counter() - t_start
            _, peak_mem_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        # Cargar el frame de referencia individual para comparar PSNR y ruido
        with SerReader(ser_path) as reader:
            ref_idx = result.selection.reference_index
            best_single_frame = reader.get_frame(ref_idx).astype(np.float64)

        ref_dy, ref_dx = synth["displacements"][ref_idx]
        gt_aligned, gt_mask = apply_shift_with_mask(synth["ground_truth"], ref_dy, ref_dx)
        gt_aligned[~gt_mask] = _BACKGROUND_LEVEL_16B

        # ROI de evaluación: región interior con cobertura completa (sin artefactos de borde)
        full_cov_mask = (result.coverage_map == result.selection.selected_count) & gt_mask
        if not np.any(full_cov_mask):
            full_cov_mask = result.coverage_map > 0

        psnr_single = compute_psnr(gt_aligned[full_cov_mask], best_single_frame[full_cov_mask])
        psnr_stacked = compute_psnr(gt_aligned[full_cov_mask], result.stacked_image[full_cov_mask])

        # Región de fondo puro dentro de cobertura completa (lejos del disco planetario)
        yy, xx = np.ogrid[:height, :width]
        cy = height / 2.0 + ref_dy
        cx = width / 2.0 + ref_dx
        bg_mask = full_cov_mask & (((yy - cy) ** 2 + (xx - cx) ** 2) > (synth["planet_radius"] + 12.0) ** 2)
        if not np.any(bg_mask):
            bg_mask = full_cov_mask

        bg_std_single = float(np.std(best_single_frame[bg_mask]))
        bg_std_stacked = float(np.std(result.stacked_image[bg_mask]))
        noise_reduction_factor = (
            bg_std_single / bg_std_stacked if bg_std_stacked > 0 else float("inf")
        )
        snr_gain_db = (
            20.0 * math.log10(noise_reduction_factor)
            if math.isfinite(noise_reduction_factor) and noise_reduction_factor > 0
            else 0.0
        )

        # Error de recuperación de desplazamientos en frames seleccionados
        shift_errors: list[float] = []
        for idx, est in result.shifts.items():
            dy_i, dx_i = synth["displacements"][idx]
            expected_dy = ref_dy - dy_i
            expected_dx = ref_dx - dx_i
            err = math.hypot(est.dy - expected_dy, est.dx - expected_dx)
            shift_errors.append(err)

    timings = dict(result.stage_timings)
    fps_total = num_frames / total_wall_s if total_wall_s > 0 else 0.0
    fps_quality = num_frames / timings["quality"] if timings.get("quality", 0.0) > 0 else 0.0
    fps_align_stack = (
        result.selection.selected_count / timings["align_stack"]
        if timings.get("align_stack", 0.0) > 0
        else 0.0
    )

    timestamp = datetime.now(timezone.utc)
    report: dict[str, Any] = {
        "mode": "synthetic",
        "timestamp_utc": timestamp.isoformat(),
        "environment": _collect_hardware_context(),
        "config": {
            "frames": num_frames,
            "width": width,
            "height": height,
            "seed": seed,
            "keep_percent": keep_percent,
            "quality_method": quality_method,
            "output_format": output_format,
            "bit_depth": bit_depth,
            "noise_sigma_adu": synth["noise_sigma"],
            "max_shift_px": synth["max_shift"],
        },
        "performance": {
            "ser_generation_s": gen_time_s,
            "ser_size_bytes": ser_size_bytes,
            "ser_size_mib": ser_size_bytes / (1024 * 1024),
            "peak_python_ram_bytes": peak_mem_bytes,
            "peak_python_ram_mib": peak_mem_bytes / (1024 * 1024),
            "ram_to_file_ratio": peak_mem_bytes / ser_size_bytes if ser_size_bytes > 0 else 0.0,
            "total_time_s": total_wall_s,
            "stage_timings_s": {
                "hash": timings.get("hash", 0.0),
                "quality": timings.get("quality", 0.0),
                "align_stack": timings.get("align_stack", 0.0),
                "export": timings.get("export", 0.0),
            },
            "frames_per_second_total": fps_total,
            "frames_per_second_quality": fps_quality,
            "frames_per_second_align_stack": fps_align_stack,
        },
        "quality": {
            "selected_frames": result.selection.selected_count,
            "discarded_frames": result.selection.discarded_count,
            "reference_index": result.selection.reference_index,
            "psnr_best_single_db": psnr_single,
            "psnr_stacked_db": psnr_stacked,
            "psnr_gain_db": psnr_stacked - psnr_single,
            "bg_std_best_single_adu": bg_std_single,
            "bg_std_stacked_adu": bg_std_stacked,
            "bg_noise_reduction_factor": noise_reduction_factor,
            "bg_snr_gain_db": snr_gain_db,
            "shift_recovery_mae_px": float(np.mean(shift_errors)) if shift_errors else 0.0,
            "shift_recovery_max_err_px": float(np.max(shift_errors)) if shift_errors else 0.0,
        },
    }

    run_slug = f"benchmark_synthetic_{num_frames}f_{width}x{height}_{timestamp.strftime('%Y%m%dT%H%M%SZ')}"
    json_path = results_dir / f"{run_slug}.json"
    md_path = results_dir / f"{run_slug}.md"

    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_synthetic_markdown(report), encoding="utf-8")
    return report, json_path, md_path


def _render_synthetic_markdown(report: dict[str, Any]) -> str:
    cfg = report["config"]
    perf = report["performance"]
    qual = report["quality"]
    stages = perf["stage_timings_s"]
    env = report["environment"]

    lines = [
        f"# ASTRA Benchmark Sintético — {env['astra_version']}",
        "",
        f"- **Fecha UTC:** {report['timestamp_utc']}",
        f"- **Entorno:** Python {env['python_version']} | NumPy {env['numpy_version']} | {env['platform']}",
        f"- **Dataset sintético:** {cfg['frames']} frames a {cfg['width']}x{cfg['height']} (16-bit mono, seed={cfg['seed']})",
        f"- **Configuración:** keep={cfg['keep_percent']}% | métrica=`{cfg['quality_method']}` | salida={cfg['output_format']} {cfg['bit_depth']}-bit",
        "",
        "## Rendimiento y memoria",
        "",
        "| Métrica | Valor |",
        "|---|---:|",
        f"| Tamaño del archivo `.SER` | {perf['ser_size_mib']:.2f} MiB |",
        f"| Pico de memoria Python (`tracemalloc`) | {perf['peak_python_ram_mib']:.2f} MiB ({perf['ram_to_file_ratio']:.2f}x archivo) |",
        f"| Tiempo total del pipeline | {perf['total_time_s']:.3f} s |",
        f"| Velocidad global | {perf['frames_per_second_total']:.2f} fps |",
        f"| Etapa: SHA-256 streaming | {stages['hash']:.3f} s |",
        f"| Etapa: Calidad ({cfg['frames']} frames) | {stages['quality']:.3f} s ({perf['frames_per_second_quality']:.2f} fps) |",
        f"| Etapa: Alineación + Apilado ({qual['selected_frames']} frames) | {stages['align_stack']:.3f} s ({perf['frames_per_second_align_stack']:.2f} fps) |",
        f"| Etapa: Exportación + Provenance | {stages['export']:.3f} s |",
        "",
        "## Calidad cuantitativa (vs. Ground Truth)",
        "",
        "| Métrica | Mejor frame individual | Apilado ASTRA | Ganancia |",
        "|---|---:|---:|---:|",
        f"| PSNR (dB) | {qual['psnr_best_single_db']:.2f} dB | {qual['psnr_stacked_db']:.2f} dB | +{qual['psnr_gain_db']:.2f} dB |",
        f"| Ruido de fondo (std ADU) | {qual['bg_std_best_single_adu']:.2f} | {qual['bg_std_stacked_adu']:.2f} | {qual['bg_noise_reduction_factor']:.2f}x (+{qual['bg_snr_gain_db']:.2f} dB SNR) |",
        "",
        f"- **Error de recuperación `(dy, dx)`:** MAE = {qual['shift_recovery_mae_px']:.3f} px | Máx = {qual['shift_recovery_max_err_px']:.3f} px",
        "",
    ]
    return "\n".join(lines)


def run_real_benchmark(
    *,
    input_ser: Path | str,
    baseline_image: Path | str | None = None,
    keep_percent: float = 25.0,
    metric: str = "sobel",
    output_format: str = "tiff",
    bit_depth: int = 16,
    endian_mode: EndianMode = "auto",
    alignment_mode: AlignmentMode = "global",
    ap_size: int = 128,
    ap_overlap: float = 0.5,
    roi_margin: float = 0.05,
    output_dir: Path | str = _REPO_ROOT / "benchmarks" / "results",
) -> tuple[dict[str, Any], Path, Path]:
    """Ejecuta ASTRA sobre un `.SER` real y compara opcionalmente contra un baseline externo."""
    ser_path = Path(input_ser)
    if not ser_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo SER: {ser_path}")

    results_dir = Path(output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    quality_method = _METRIC_ALIASES[metric]

    timestamp = datetime.now(timezone.utc)
    run_slug = f"benchmark_real_{ser_path.stem}_{timestamp.strftime('%Y%m%dT%H%M%SZ')}"
    out_ext = "tiff" if output_format == "tiff" else "fits"
    astra_output_path = results_dir / f"{run_slug}_astra.{out_ext}"
    ser_size_bytes = ser_path.stat().st_size

    tracemalloc.start()
    try:
        t_start = time.perf_counter()
        result = run_planetary_pipeline(
            ser_path=ser_path,
            output_path=astra_output_path,
            keep_percent=keep_percent,
            output_format=output_format,
            quality_method=quality_method,
            bit_depth=bit_depth,
            endian_mode=endian_mode,
            alignment_mode=alignment_mode,
            ap_size=ap_size,
            ap_overlap=ap_overlap,
        )
        total_wall_s = time.perf_counter() - t_start
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    astra_loaded = _load_image_for_comparison(result.output_path)
    astra_metrics = analyze_image_metrics(astra_loaded)

    baseline_metrics: dict[str, Any] | None = None
    baseline_roi_metrics: dict[str, Any] | None = None
    baseline_path_str: str | None = None
    common_shape: tuple[int, int] = (astra_loaded.shape[0], astra_loaded.shape[1])

    if baseline_image is not None:
        base_path = Path(baseline_image)
        if not base_path.is_file():
            raise FileNotFoundError(f"No se encontró la imagen baseline: {base_path}")
        baseline_path_str = base_path.as_posix()
        baseline_loaded = _load_image_for_comparison(base_path)
        baseline_metrics = analyze_image_metrics(baseline_loaded)
        common_shape = (
            min(astra_loaded.shape[0], baseline_loaded.shape[0]),
            min(astra_loaded.shape[1], baseline_loaded.shape[1]),
        )
        baseline_roi = extract_interior_roi(
            baseline_loaded,
            common_shape=common_shape,
            roi_margin=roi_margin,
        )
        baseline_roi_metrics = analyze_image_metrics(baseline_roi)
        del baseline_loaded, baseline_roi

    astra_roi = extract_interior_roi(
        astra_loaded,
        common_shape=common_shape,
        roi_margin=roi_margin,
    )
    astra_roi_metrics = analyze_image_metrics(astra_roi)
    del astra_loaded, astra_roi

    timings = dict(result.stage_timings)
    total_frames = result.selection.total_frames
    report: dict[str, Any] = {
        "mode": "real",
        "timestamp_utc": timestamp.isoformat(),
        "environment": _collect_hardware_context(),
        "input": {
            "ser_path": ser_path.as_posix(),
            "ser_name": ser_path.name,
            "ser_sha256": result.provenance.input_sha256,
            "ser_size_bytes": ser_size_bytes,
            "ser_size_mib": ser_size_bytes / (1024 * 1024),
            "frames": total_frames,
        },
        "config": {
            "keep_percent": keep_percent,
            "quality_method": quality_method,
            "output_format": output_format,
            "bit_depth": bit_depth,
            "endian_mode": endian_mode,
            "alignment_mode": alignment_mode,
            "ap_size": ap_size if alignment_mode == "multipoint" else None,
            "ap_overlap": ap_overlap if alignment_mode == "multipoint" else None,
            "multipoint_diagnostics": (
                result.multipoint_diagnostics.to_dict()
                if result.multipoint_diagnostics is not None
                else None
            ),
            "effective_endianness": result.effective_endianness,
            "endianness_warning": result.endianness_warning,
            "channel_order_converted": result.channel_order_converted,
            "baseline_path": baseline_path_str,
        },
        "outputs": {
            "astra_image": result.output_path.as_posix(),
            "provenance_json": result.provenance_path.as_posix(),
        },
        "performance": {
            "peak_python_ram_bytes": peak_mem_bytes,
            "peak_python_ram_mib": peak_mem_bytes / (1024 * 1024),
            "total_time_s": total_wall_s,
            "frames_per_second_total": total_frames / total_wall_s if total_wall_s > 0 else 0.0,
            "stage_timings_s": {
                "hash": timings.get("hash", 0.0),
                "quality": timings.get("quality", 0.0),
                "align_stack": timings.get("align_stack", 0.0),
                "export": timings.get("export", 0.0),
            },
        },
        "comparison": {
            "astra": astra_metrics,
            "baseline": baseline_metrics,
            "roi_margin": roi_margin,
            "roi_common_shape": list(common_shape),
            "astra_roi": astra_roi_metrics,
            "baseline_roi": baseline_roi_metrics,
        },
    }

    json_path = results_dir / f"{run_slug}.json"
    md_path = results_dir / f"{run_slug}.md"
    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_real_markdown(report), encoding="utf-8")
    return report, json_path, md_path


def _render_real_markdown(report: dict[str, Any]) -> str:
    inp = report["input"]
    perf = report["performance"]
    stages = perf["stage_timings_s"]
    astra_m = report["comparison"]["astra"]
    base_m = report["comparison"]["baseline"]
    astra_roi = report["comparison"]["astra_roi"]
    base_roi = report["comparison"]["baseline_roi"]
    roi_margin_pct = report["comparison"].get("roi_margin", 0.05) * 100.0
    env = report["environment"]

    lines = [
        f"# ASTRA Benchmark Real — {inp['ser_name']}",
        "",
        f"- **Fecha UTC:** {report['timestamp_utc']}",
        f"- **Entorno:** ASTRA {env['astra_version']} | Python {env['python_version']} | NumPy {env['numpy_version']}",
        f"- **Archivo `.SER`:** `{inp['ser_name']}` ({inp['ser_size_mib']:.2f} MiB, {inp['frames']} frames)",
        f"- **SHA-256 original:** `{inp['ser_sha256']}`",
        "",
        "## Rendimiento ASTRA",
        "",
        "| Métrica | Valor |",
        "|---|---:|",
        f"| Tiempo total | {perf['total_time_s']:.3f} s ({perf['frames_per_second_total']:.2f} fps) |",
        f"| Pico memoria Python (`tracemalloc`) | {perf['peak_python_ram_mib']:.2f} MiB |",
        f"| Hash / Calidad / Alineación+Apilado / Exportación (s) | {stages['hash']:.3f} / {stages['quality']:.3f} / {stages['align_stack']:.3f} / {stages['export']:.3f} |",
        "",
        "## Comparativa objetiva de salida",
        "",
    ]

    if base_m is not None and base_roi is not None:
        lines.extend(
            [
                f"### ROI Interior común (margen {roi_margin_pct:.1f}% excluido, sin sesgo de bordes expandidos)",
                "",
                "| Métrica (ROI interior) | ASTRA | Baseline externo |",
                "|---|---:|---:|",
                f"| Resolución ROI | `{astra_roi['shape']}` | `{base_roi['shape']}` |",
                f"| Rango dinámico norm. (p99.9 - p0.1) | {astra_roi['dynamic_range_norm']:.5f} | {base_roi['dynamic_range_norm']:.5f} |",
                f"| Nitidez Sobel (norm.) | {astra_roi['sobel_sharpness_norm']:.6e} | {base_roi['sobel_sharpness_norm']:.6e} |",
                f"| Nitidez Laplaciano (norm.) | {astra_roi['laplacian_sharpness_norm']:.6e} | {base_roi['laplacian_sharpness_norm']:.6e} |",
                f"| Ruido fondo estimado MAD (norm.) | {astra_roi['bg_noise_mad_norm']:.6e} | {base_roi['bg_noise_mad_norm']:.6e} |",
                f"| Clipping negro (%) | {astra_roi['black_clip_percent']:.3f}% | {base_roi['black_clip_percent']:.3f}% |",
                "",
                "### Lienzo completo (global)",
                "",
                "| Métrica (global) | ASTRA | Baseline externo |",
                "|---|---:|---:|",
                f"| Resolución | `{astra_m['shape']}` (`{astra_m['dtype']}`) | `{base_m['shape']}` (`{base_m['dtype']}`) |",
                f"| Rango dinámico norm. (p99.9 - p0.1) | {astra_m['dynamic_range_norm']:.5f} | {base_m['dynamic_range_norm']:.5f} |",
                f"| Nitidez Sobel (norm.) | {astra_m['sobel_sharpness_norm']:.6e} | {base_m['sobel_sharpness_norm']:.6e} |",
                f"| Nitidez Laplaciano (norm.) | {astra_m['laplacian_sharpness_norm']:.6e} | {base_m['laplacian_sharpness_norm']:.6e} |",
                f"| Ruido fondo estimado MAD (norm.) | {astra_m['bg_noise_mad_norm']:.6e} | {base_m['bg_noise_mad_norm']:.6e} |",
                f"| Clipping negro (%) | {astra_m['black_clip_percent']:.3f}% | {base_m['black_clip_percent']:.3f}% |",
                f"| Saturación / clipping blanco (%) | {astra_m['white_clip_percent']:.3f}% | {base_m['white_clip_percent']:.3f}% |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                f"### ROI Interior (margen {roi_margin_pct:.1f}% excluido)",
                "",
                "| Métrica (ROI interior) | ASTRA |",
                "|---|---:|",
                f"| Resolución ROI | `{astra_roi['shape']}` |",
                f"| Rango dinámico norm. (p99.9 - p0.1) | {astra_roi['dynamic_range_norm']:.5f} |",
                f"| Nitidez Sobel (norm.) | {astra_roi['sobel_sharpness_norm']:.6e} |",
                f"| Nitidez Laplaciano (norm.) | {astra_roi['laplacian_sharpness_norm']:.6e} |",
                f"| Ruido fondo estimado MAD (norm.) | {astra_roi['bg_noise_mad_norm']:.6e} |",
                "",
                "### Lienzo completo (global)",
                "",
                "| Métrica (global) | ASTRA |",
                "|---|---:|",
                f"| Resolución | `{astra_m['shape']}` (`{astra_m['dtype']}`) |",
                f"| Rango dinámico norm. (p99.9 - p0.1) | {astra_m['dynamic_range_norm']:.5f} |",
                f"| Nitidez Sobel (norm.) | {astra_m['sobel_sharpness_norm']:.6e} |",
                f"| Nitidez Laplaciano (norm.) | {astra_m['laplacian_sharpness_norm']:.6e} |",
                f"| Ruido fondo estimado MAD (norm.) | {astra_m['bg_noise_mad_norm']:.6e} |",
                f"| Clipping negro (%) | {astra_m['black_clip_percent']:.3f}% |",
                f"| Saturación / clipping blanco (%) | {astra_m['white_clip_percent']:.3f}% |",
                "",
            ]
        )

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ASTRA — Laboratorio reproducible de benchmarks Planetaria/Lunar v0.1.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--synthetic",
        action="store_true",
        help="Ejecuta el benchmark sintético reproducible con ground truth.",
    )
    mode.add_argument(
        "--input",
        help="Ruta a un archivo .SER real para benchmark y comparación.",
    )

    parser.add_argument(
        "--baseline",
        default=None,
        help="Imagen baseline externa (p. ej. salida de AutoStakkert! en TIFF/FITS) para comparación.",
    )
    parser.add_argument("--frames", type=int, default=200, help="Frames sintéticos (defecto: 200).")
    parser.add_argument("--width", type=int, default=640, help="Ancho sintético (defecto: 640).")
    parser.add_argument("--height", type=int, default=480, help="Alto sintético (defecto: 480).")
    parser.add_argument("--seed", type=int, default=20261128, help="Semilla RNG reproducible.")
    parser.add_argument("--keep", type=float, default=25.0, help="Porcentaje de frames a apilar.")
    parser.add_argument(
        "--metric",
        choices=("sobel", "laplacian"),
        default="sobel",
        help="Métrica de calidad (defecto: sobel).",
    )
    parser.add_argument(
        "--format",
        choices=("tiff", "fits"),
        default="tiff",
        help="Formato de exportación (defecto: tiff).",
    )
    parser.add_argument(
        "--bit-depth",
        type=int,
        choices=(16, 32),
        default=16,
        help="Profundidad de exportación en bits (defecto: 16).",
    )
    parser.add_argument(
        "--endian",
        choices=("auto", "header", "little", "big"),
        default="auto",
        help="Política de endianness 16-bit para modo real (defecto: auto).",
    )
    parser.add_argument(
        "--align",
        choices=("global", "multipoint"),
        default="global",
        help="Modo de alineación: global FFT o multipunto por APs (defecto: global).",
    )
    parser.add_argument(
        "--ap-size",
        type=int,
        default=128,
        help="Tamaño del parche AP en píxeles para modo multipoint (defecto: 128).",
    )
    parser.add_argument(
        "--ap-overlap",
        type=float,
        default=0.5,
        help="Solapamiento entre APs en [0.0, 0.9) para modo multipoint (defecto: 0.5).",
    )
    parser.add_argument(
        "--roi-margin",
        type=float,
        default=0.05,
        help="Margen fraccional [0, 0.45) excluido por lado para métricas ROI interior (defecto: 0.05).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(_REPO_ROOT / "benchmarks" / "results"),
        help="Directorio donde guardar reportes JSON y Markdown.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.synthetic:
        report, json_path, md_path = run_synthetic_benchmark(
            num_frames=args.frames,
            width=args.width,
            height=args.height,
            seed=args.seed,
            keep_percent=args.keep,
            metric=args.metric,
            output_format=args.format,
            bit_depth=args.bit_depth,
            alignment_mode=args.align,
            ap_size=args.ap_size,
            ap_overlap=args.ap_overlap,
            output_dir=Path(args.output_dir),
        )
        perf = report["performance"]
        qual = report["quality"]
        print(
            f"Benchmark sintético completado ({args.frames} frames {args.width}x{args.height})\n"
            f"  Tamaño .SER:      {perf['ser_size_mib']:.2f} MiB\n"
            f"  Pico RAM Python:  {perf['peak_python_ram_mib']:.2f} MiB\n"
            f"  Tiempo total:     {perf['total_time_s']:.3f} s ({perf['frames_per_second_total']:.2f} fps)\n"
            f"  Etapas (s):       hash={perf['stage_timings_s']['hash']:.3f}, "
            f"calidad={perf['stage_timings_s']['quality']:.3f}, "
            f"alineación+apilado={perf['stage_timings_s']['align_stack']:.3f}, "
            f"export={perf['stage_timings_s']['export']:.3f}\n"
            f"  PSNR:             single={qual['psnr_best_single_db']:.2f} dB -> "
            f"apilado={qual['psnr_stacked_db']:.2f} dB (+{qual['psnr_gain_db']:.2f} dB)\n"
            f"  Ruido fondo std:  {qual['bg_std_best_single_adu']:.2f} -> "
            f"{qual['bg_std_stacked_adu']:.2f} ({qual['bg_noise_reduction_factor']:.2f}x, "
            f"+{qual['bg_snr_gain_db']:.2f} dB SNR)\n"
            f"  Reporte JSON:     {json_path}\n"
            f"  Reporte Markdown: {md_path}"
        )
        return 0

    report, json_path, md_path = run_real_benchmark(
        input_ser=Path(args.input),
        baseline_image=Path(args.baseline) if args.baseline else None,
        keep_percent=args.keep,
        metric=args.metric,
        output_format=args.format,
        bit_depth=args.bit_depth,
        endian_mode=args.endian,
        alignment_mode=args.align,
        ap_size=args.ap_size,
        ap_overlap=args.ap_overlap,
        roi_margin=args.roi_margin,
        output_dir=Path(args.output_dir),
    )
    perf = report["performance"]
    print(
        f"Benchmark real completado ({report['input']['ser_name']})\n"
        f"  Tiempo total:     {perf['total_time_s']:.3f} s ({perf['frames_per_second_total']:.2f} fps)\n"
        f"  Pico RAM Python:  {perf['peak_python_ram_mib']:.2f} MiB\n"
        f"  Reporte JSON:     {json_path}\n"
        f"  Reporte Markdown: {md_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
