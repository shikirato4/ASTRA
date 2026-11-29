"""Benchmark comparativo v0.2.0 (Drizzle 1.5x/2.0x) vs v0.1.0 (1.0x + reescalado clásico).

Genera una secuencia sintética reproducible en streaming de alta frecuencia
(anillos/cráteres lunares + doble estrella subpíxel) con desplazamientos
fraccionales conocidos y mide:
- PSNR, RMSE y contraste frente al ground truth 2.0x.
- Tiempo total y por etapa en streaming.
- Pico de memoria Python (``tracemalloc``).
- Métricas de cobertura y confianza de Drizzle.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from astra_core import __version__ as ASTRA_VERSION
from astra_core.io.ser import SER_FILE_ID, SerColorId
from astra_core.planetary.pipeline import run_planetary_pipeline

_HEADER_STRUCT = struct.Struct("<14siiiiiii40s40s40sqq")


def _encode_fixed_40(text: str) -> bytes:
    return text.encode("latin-1")[:40].ljust(40, b"\x00")


def _write_ser(path: Path, frames: list[np.ndarray]) -> Path:
    height, width = frames[0].shape[:2]
    header = _HEADER_STRUCT.pack(
        SER_FILE_ID.encode("ascii"),
        1,
        int(SerColorId.MONO),
        1,
        width,
        height,
        16,
        len(frames),
        _encode_fixed_40("ASTRA Benchmark v0.2"),
        _encode_fixed_40("Synthetic Cam"),
        _encode_fixed_40("Synthetic Optics"),
        0,
        0,
    )
    with path.open("wb") as fh:
        fh.write(header)
        for frame in frames:
            fh.write(np.asarray(frame, dtype="<u2").tobytes())
    return path


def _make_scene_4x(low_h: int, low_w: int) -> np.ndarray:
    h4, w4 = low_h * 4, low_w * 4
    yy, xx = np.ogrid[:h4, :w4]
    cy, cx = h4 / 2.0, w4 / 2.0
    radius = min(h4, w4) * 0.34
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disk = r <= radius

    img = np.full((h4, w4), 2000.0, dtype=np.float64)
    limb = np.sqrt(np.clip(1.0 - np.clip(r / radius, 0.0, 1.0) ** 2, 0.0, 1.0))
    rings = 0.5 + 0.5 * np.cos(2.0 * math.pi * r / 6.4)
    img[disk] = 8000.0 + 30000.0 * limb[disk] * (0.45 + 0.55 * rings[disk])

    sy = cy - radius * 0.35
    sigma = 1.4
    star1 = np.exp(-0.5 * ((yy - sy) ** 2 + (xx - (cx - 2.6)) ** 2) / (sigma**2))
    star2 = np.exp(-0.5 * ((yy - sy) ** 2 + (xx - (cx + 2.6)) ** 2) / (sigma**2))
    img += 42000.0 * (star1 + star2)

    rille = np.exp(-0.5 * ((yy - (cy + radius * 0.25)) / 1.2) ** 2) * disk
    img += 22000.0 * rille

    ky4 = np.fft.fftfreq(h4)[:, None]
    kx4 = np.fft.rfftfreq(w4)[None, :]
    psf4 = np.exp(-2.0 * (math.pi**2) * (1.4**2) * (ky4**2 + kx4**2))
    img_opt = np.fft.irfft2(np.fft.rfft2(img) * psf4, s=(h4, w4))
    return np.clip(img_opt, 0.0, 65535.0)


def _shift_4x(scene_4x: np.ndarray, disp_y: float, disp_x: float) -> np.ndarray:
    dy4 = int(round(disp_y * 4.0))
    dx4 = int(round(disp_x * 4.0))
    h4, w4 = scene_4x.shape
    shifted = np.full((h4, w4), 2000.0, dtype=np.float64)
    src_y = slice(max(0, -dy4), min(h4, h4 - dy4))
    dst_y = slice(max(0, dy4), min(h4, h4 + dy4))
    src_x = slice(max(0, -dx4), min(w4, w4 - dx4))
    dst_x = slice(max(0, dx4), min(w4, w4 + dx4))
    shifted[dst_y, dst_x] = scene_4x[src_y, src_x]
    return shifted


def _downsample(arr: np.ndarray, factor: int) -> np.ndarray:
    h, w = arr.shape
    return arr.reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def _sample_lowres(scene_4x: np.ndarray, disp_y: float, disp_x: float) -> np.ndarray:
    return _downsample(_shift_4x(scene_4x, disp_y, disp_x), 4)


def _upscale_bilinear_2x(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    y_c = np.clip((np.arange(h * 2, dtype=np.float64) + 0.5) / 2.0 - 0.5, 0.0, h - 1.0)
    x_c = np.clip((np.arange(w * 2, dtype=np.float64) + 0.5) / 2.0 - 0.5, 0.0, w - 1.0)
    y0, x0 = np.floor(y_c).astype(np.int64), np.floor(x_c).astype(np.int64)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (y_c - y0)[:, None], (x_c - x0)[None, :]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


def _upscale_bicubic_2x(img: np.ndarray) -> np.ndarray:
    h, w = img.shape
    y_c = (np.arange(h * 2, dtype=np.float64) + 0.5) / 2.0 - 0.5
    x_c = (np.arange(w * 2, dtype=np.float64) + 0.5) / 2.0 - 0.5
    yb, xb = np.floor(y_c).astype(np.int64), np.floor(x_c).astype(np.int64)
    ty, tx = y_c - yb, x_c - xb

    def _w(t: np.ndarray) -> tuple[np.ndarray, ...]:
        t2, t3 = t * t, t * t * t
        return (
            -0.5 * t3 + t2 - 0.5 * t,
            1.5 * t3 - 2.5 * t2 + 1.0,
            -1.5 * t3 + 2.0 * t2 + 0.5 * t,
            0.5 * t3 - 0.5 * t2,
        )

    temp = np.zeros((h, w * 2), dtype=np.float64)
    for k, wk in zip((-1, 0, 1, 2), _w(tx), strict=True):
        temp += img[:, np.clip(xb + k, 0, w - 1)] * wk[None, :]

    out = np.zeros((h * 2, w * 2), dtype=np.float64)
    for k, wk in zip((-1, 0, 1, 2), _w(ty), strict=True):
        out += temp[np.clip(yb + k, 0, h - 1), :] * wk[:, None]
    return out


def _metrics(gt: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    diff = cand - gt
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    psnr = 20.0 * math.log10(65535.0 / rmse) if rmse > 0 else float("inf")
    return {
        "psnr_db": round(psnr, 3),
        "rmse_adu": round(rmse, 2),
        "mae_adu": round(mae, 2),
        "contrast_std": round(float(np.std(cand)), 2),
    }


def run_drizzle_benchmark(low_h: int = 128, low_w: int = 128, pixfrac: float = 0.65) -> dict[str, Any]:
    rng = np.random.default_rng(20261129)
    scene_4x = _make_scene_4x(low_h, low_w)
    gt_2x = _downsample(scene_4x, 2)

    displacements: list[tuple[float, float]] = []
    frames: list[np.ndarray] = []
    for gy in range(4):
        for gx in range(4):
            int_y = 0 if (gy == 0 and gx == 0) else ((gy - 1) if (gy + gx) % 2 == 0 else (1 - gy))
            int_x = 0 if (gy == 0 and gx == 0) else ((gx - 1) if (gy % 2 == 0) else (1 - gx))
            dy_f = float(int_y) + 0.25 * gy
            dx_f = float(int_x) + 0.25 * gx
            displacements.append((dy_f, dx_f))
            low = _sample_lowres(scene_4x, dy_f, dx_f)
            noisy = low + rng.normal(0.0, 220.0, size=low.shape)
            frames.append(np.clip(np.rint(noisy), 0, 65535).astype(np.uint16))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ser_path = _write_ser(tmp / "drizzle_bench.ser", frames)

        # Baseline v0.1.0 (1.0x)
        tracemalloc.start()
        t0 = time.perf_counter()
        res_1x = run_planetary_pipeline(ser_path, tmp / "stack_1x.tiff", keep_percent=100.0)
        t_1x = time.perf_counter() - t0
        _, peak_1x = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        bilin_2x = _upscale_bilinear_2x(res_1x.stacked_image)
        bicub_2x = _upscale_bicubic_2x(res_1x.stacked_image)

        # Drizzle v0.2.0 (2.0x)
        tracemalloc.start()
        t0 = time.perf_counter()
        res_2x = run_planetary_pipeline(
            ser_path,
            tmp / "stack_drizzle_2x.tiff",
            keep_percent=100.0,
            drizzle_scale=2.0,
            drizzle_pixfrac=pixfrac,
        )
        t_2x = time.perf_counter() - t0
        _, peak_2x = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    # Alinear el ground truth al frame de referencia seleccionado por el pipeline
    ref_dy, ref_dx = displacements[res_2x.selection.reference_index]
    gt_2x_ref = _downsample(_shift_4x(scene_4x, ref_dy, ref_dx), 2)

    margin = 20
    roi = (slice(margin, gt_2x_ref.shape[0] - margin), slice(margin, gt_2x_ref.shape[1] - margin))
    gt_roi = gt_2x_ref[roi]

    report: dict[str, Any] = {
        "astra_version": ASTRA_VERSION,
        "input_shape": [low_h, low_w],
        "output_shape_2x": list(gt_2x.shape),
        "frames": len(frames),
        "pixfrac": pixfrac,
        "gt_contrast_std": round(float(np.std(gt_roi)), 2),
        "classical_1x_bilinear_2x": _metrics(gt_roi, bilin_2x[roi]),
        "classical_1x_bicubic_2x": _metrics(gt_roi, bicub_2x[roi]),
        "drizzle_2x": _metrics(gt_roi, res_2x.stacked_image[roi]),
        "timings_sec": {
            "baseline_1x_total": round(t_1x, 4),
            "drizzle_2x_total": round(t_2x, 4),
            "drizzle_2x_align_stack": round(res_2x.stage_timings.get("align_stack", 0.0), 4),
        },
        "peak_ram_mib": {
            "baseline_1x": round(peak_1x / (1024**2), 2),
            "drizzle_2x": round(peak_2x / (1024**2), 2),
        },
        "drizzle_metrics": res_2x.drizzle_metrics.to_dict() if res_2x.drizzle_metrics else {},
    }
    return report


def main() -> None:
    report = run_drizzle_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
