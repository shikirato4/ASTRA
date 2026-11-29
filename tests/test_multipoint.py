"""Pruebas unitarias y validación científica de la alineación multipunto (APs)."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from astra_core.io.ser import SER_FILE_ID, SerColorId
from astra_core.planetary.align import apply_shift_with_mask
from astra_core.planetary.multipoint import (
    MultipointStreamingStacker,
    estimate_local_ap_shifts,
    generate_ap_grid,
)
from astra_core.planetary.quality import PipelineCancelledError, score_frame_sharpness
from astra_core.planetary.stack import run_planetary_pipeline
from astra_core.provenance.record import compute_sha256

_HEADER_STRUCT = struct.Struct("<14siiiiiii40s40s40sqq")
_BG_LEVEL = 2000.0


def _write_mono16_ser(path: Path, frames: list[np.ndarray]) -> Path:
    height, width = frames[0].shape
    header = _HEADER_STRUCT.pack(
        SER_FILE_ID.encode("ascii"),
        1,
        int(SerColorId.MONO),
        1,
        width,
        height,
        16,
        len(frames),
        b"ASTRA MP".ljust(40, b"\x00"),
        b"Synthetic".ljust(40, b"\x00"),
        b"Optics".ljust(40, b"\x00"),
        0,
        0,
    )
    with path.open("wb") as fh:
        fh.write(header)
        for frame in frames:
            fh.write(np.asarray(frame, dtype=np.dtype("<u2")).tobytes())
    return path


def _make_dual_region_ground_truth(height: int = 256, width: int = 256) -> np.ndarray:
    """Escena 16-bit con dos regiones de alto contraste bien separadas sobre cielo oscuro."""
    yy, xx = np.mgrid[0:height, 0:width]
    img = np.full((height, width), _BG_LEVEL, dtype=np.float64)

    # Región izquierda: disco con anillos y bandas finas centrado en (128, 68)
    r_left = np.sqrt((yy - 128.0) ** 2 + (xx - 68.0) ** 2)
    mask_l = r_left <= 34.0
    img[mask_l] = (
        16000.0
        + 22000.0 * np.cos(r_left[mask_l] * 0.55) ** 2
        + 12000.0 * np.sin((yy[mask_l] - 128.0) * 0.45)
    )
    # Cráter puntual de alto contraste en región izquierda
    img[((yy - 118.0) ** 2 + (xx - 60.0) ** 2) <= 5.0**2] = 58000.0

    # Región derecha: estructura lunar/planetaria con bandas ortogonales centrada en (128, 188)
    r_right = np.sqrt((yy - 128.0) ** 2 + (xx - 188.0) ** 2)
    mask_r = r_right <= 34.0
    img[mask_r] = (
        16000.0
        + 22000.0 * np.sin(r_right[mask_r] * 0.55) ** 2
        + 12000.0 * np.cos((xx[mask_r] - 188.0) * 0.45)
    )
    img[((yy - 138.0) ** 2 + (xx - 196.0) ** 2) <= 5.0**2] = 58000.0

    return np.clip(img, 0.0, 65535.0)


def _compute_psnr(gt: np.ndarray, candidate: np.ndarray) -> float:
    diff = gt.astype(np.float64) - candidate.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return float("inf")
    return float(10.0 * math.log10((65535.0**2) / mse))


def test_multipoint_beats_global_on_non_rigid_turbulence(tmp_path: Path) -> None:
    """Simula distorsión diferencial no rígida (regiones desplazadas en sentidos opuestos)."""
    rng = np.random.default_rng(20261128)
    gt = _make_dual_region_ground_truth(256, 256)
    noise_sigma = 250.0

    # Separar señal izquierda y derecha para aplicar desplazamientos diferenciales opuestos
    left_only = np.full_like(gt, _BG_LEVEL)
    left_only[:, :128] = gt[:, :128]
    right_only = np.full_like(gt, _BG_LEVEL)
    right_only[:, 128:] = gt[:, 128:]

    # Frame 0 = referencia limpia (+ ruido); frames 1..7 con deriva global + turbulencia opuesta
    local_warps = [
        (0, 0),
        (4, -3),
        (-4, 3),
        (3, 4),
        (-3, -4),
        (4, 2),
        (-4, -2),
        (2, -4),
    ]
    global_drifts = [(0, 0), (2, -2), (-2, 1), (1, 2), (-1, -2), (2, 1), (-2, -1), (1, -1)]

    frames: list[np.ndarray] = []
    for idx, ((ly, lx), (gy, gx)) in enumerate(zip(local_warps, global_drifts, strict=True)):
        if idx == 0:
            composed = gt.copy()
        else:
            # Mitad izquierda desplazada (+ly, +lx) y mitad derecha desplazada (-ly, -lx)
            l_shift, l_mask = apply_shift_with_mask(left_only, gy + ly, gx + lx)
            r_shift, r_mask = apply_shift_with_mask(right_only, gy - ly, gx - lx)
            composed = np.full_like(gt, _BG_LEVEL)
            composed[:, :128] = np.where(l_mask[:, :128], l_shift[:, :128], _BG_LEVEL)
            composed[:, 128:] = np.where(r_mask[:, 128:], r_shift[:, 128:], _BG_LEVEL)
        noisy = composed + rng.normal(0.0, noise_sigma, size=gt.shape)
        frames.append(np.clip(np.rint(noisy), 0, 65535).astype(np.uint16))

    ser_path = _write_mono16_ser(tmp_path / "non_rigid_turbulence.ser", frames)
    original_sha256 = compute_sha256(ser_path)

    global_res = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=tmp_path / "global_stack.tiff",
        keep_percent=100.0,
        alignment_mode="global",
    )
    mp_res = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=tmp_path / "multipoint_stack.tiff",
        keep_percent=100.0,
        alignment_mode="multipoint",
        ap_size=64,
        ap_overlap=0.5,
    )

    # Sin NaN / Inf en ningún píxel
    assert np.all(np.isfinite(mp_res.stacked_image))
    assert mp_res.multipoint_diagnostics is not None
    diag = mp_res.multipoint_diagnostics
    # Los parches de fondo oscuro fueron filtrados correctamente
    assert diag.active_ap_count > 0
    assert diag.active_ap_count < diag.total_grid_aps
    assert diag.filtered_ap_count > 0
    assert diag.mean_local_shift_px > 0.5

    # Evaluar en el sistema de referencia del frame elegido (alineado al GT)
    ref_idx = mp_res.selection.reference_index
    gy_ref, gx_ref = global_drifts[ref_idx]
    ly_ref, lx_ref = local_warps[ref_idx]
    gt_ref = np.full_like(gt, _BG_LEVEL)
    l_ref, l_m = apply_shift_with_mask(left_only, gy_ref + ly_ref, gx_ref + lx_ref)
    r_ref, r_m = apply_shift_with_mask(right_only, gy_ref - ly_ref, gx_ref - lx_ref)
    gt_ref[:, :128] = np.where(l_m[:, :128], l_ref[:, :128], _BG_LEVEL)
    gt_ref[:, 128:] = np.where(r_m[:, 128:], r_ref[:, 128:], _BG_LEVEL)

    roi = (slice(24, 232), slice(24, 232))
    psnr_global = _compute_psnr(gt_ref[roi], global_res.stacked_image[roi])
    psnr_mp = _compute_psnr(gt_ref[roi], mp_res.stacked_image[roi])
    sharp_global = score_frame_sharpness(global_res.stacked_image[roi])
    sharp_mp = score_frame_sharpness(mp_res.stacked_image[roi])

    # Multipunto supera claramente a global en PSNR y nitidez bajo distorsión no rígida
    assert psnr_mp > psnr_global + 2.0
    assert sharp_mp > sharp_global * 1.15

    # Trazabilidad multipunto completa en .provenance.json
    prov = json.loads(mp_res.provenance_path.read_text(encoding="utf-8"))
    ops = {op["algorithm"]: op for op in prov["operations"]}
    assert "planetary_align_multipoint_fft" in ops
    align_op = ops["planetary_align_multipoint_fft"]
    assert align_op["parameters"]["alignment_mode"] == "multipoint"
    assert align_op["parameters"]["ap_size"] == 64
    assert align_op["parameters"]["ap_overlap"] == 0.5
    assert align_op["metrics"]["active_ap_count"] == diag.active_ap_count
    assert "rejected_local_shifts" in align_op["metrics"]
    assert "mean_local_shift_px" in align_op["metrics"]
    assert "max_local_shift_px" in align_op["metrics"]

    # Integridad absoluta del archivo .SER original
    assert compute_sha256(ser_path) == original_sha256


def test_multipoint_rejection_limit_and_clean_cancellation(tmp_path: Path) -> None:
    gt = _make_dual_region_ground_truth(128, 128).astype(np.uint16)
    aps, total_grid = generate_ap_grid(gt.astype(np.float32), ap_size=64, ap_overlap=0.5)
    assert aps and total_grid >= len(aps)

    # Desplazar 10 px pero fijar max_local_shift=3 -> todos los APs con señal deben rechazarse
    shifted, mask = apply_shift_with_mask(gt, 10, -10)
    shifted[~mask] = int(_BG_LEVEL)
    local_shifts, rejected = estimate_local_ap_shifts(
        gt.astype(np.float32),
        shifted.astype(np.float32),
        aps,
        max_local_shift=3,
    )
    assert rejected > 0
    assert all(abs(dy) <= 3 and abs(dx) <= 3 for dy, dx in local_shifts)

    # Cancelación limpia en pipeline multipunto
    ser_path = _write_mono16_ser(tmp_path / "cancel_mp.ser", [gt, gt, gt, gt])
    out_tiff = tmp_path / "should_not_exist_mp.tiff"
    cancel_flag = False

    def _on_progress(stage: str, current: int, total: int, message: str) -> None:
        nonlocal cancel_flag
        if stage == "align_stack" and current >= 1:
            cancel_flag = True

    with pytest.raises(PipelineCancelledError):
        run_planetary_pipeline(
            ser_path=ser_path,
            output_path=out_tiff,
            keep_percent=100.0,
            alignment_mode="multipoint",
            ap_size=64,
            progress_callback=_on_progress,
            cancel_check=lambda: cancel_flag,
        )
    assert not out_tiff.exists()
    assert not out_tiff.with_name("should_not_exist_mp.provenance.json").exists()

    # Verificar stacker multipunto directo sin NaN/Inf en imagen plana
    flat = np.full((64, 64), 1000, dtype=np.uint16)
    mp_stacker = MultipointStreamingStacker(flat, ap_size=32, ap_overlap=0.5)
    assert len(mp_stacker.active_aps) == 0
    mp_stacker.add_frame(flat, dy_global=0, dx_global=0, is_reference=True)
    stacked, cov, diag = mp_stacker.finalize()
    assert np.all(np.isfinite(stacked))
    assert np.allclose(stacked, 1000.0)
    assert int(np.min(cov)) == 1
    assert diag.active_ap_count == 0
