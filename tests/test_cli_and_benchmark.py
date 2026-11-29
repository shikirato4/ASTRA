"""Pruebas unitarias para CLI, progreso/cancelación y laboratorio de benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from astra_core.cli import main as cli_main
from astra_core.io.ser import SerReader
from astra_core.planetary.quality import PipelineCancelledError, evaluate_ser_quality
from astra_core.planetary.stack import run_planetary_pipeline
from astra_core.provenance.record import compute_sha256
from benchmarks.benchmark_planetary import (
    analyze_image_metrics,
    extract_interior_roi,
    generate_synthetic_ser_streaming,
    make_synthetic_planet_ground_truth,
    run_real_benchmark,
    run_synthetic_benchmark,
)


def test_cli_inspect_and_stack_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ser_path = tmp_path / "planet_cli.ser"
    generate_synthetic_ser_streaming(
        ser_path,
        num_frames=12,
        width=64,
        height=64,
        seed=101,
        noise_sigma=600.0,
    )
    original_hash = compute_sha256(ser_path)

    # 1) astra inspect --hash
    rc_inspect = cli_main(["inspect", str(ser_path), "--hash"])
    assert rc_inspect == 0
    out_inspect = capsys.readouterr().out
    assert "64 x 64 px" in out_inspect
    assert original_hash in out_inspect

    # 2) astra stack
    out_tiff = tmp_path / "out" / "stacked_cli.tiff"
    rc_stack = cli_main(
        [
            "stack",
            str(ser_path),
            "-o",
            str(out_tiff),
            "--keep",
            "50",
            "--metric",
            "sobel",
            "--format",
            "tiff",
            "--bit-depth",
            "16",
        ]
    )
    assert rc_stack == 0
    out_stack = capsys.readouterr().out
    assert "Resumen de ejecución" in out_stack
    assert out_tiff.exists()

    prov_path = out_tiff.with_name("stacked_cli.provenance.json")
    assert prov_path.exists()
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    assert prov["input"]["sha256"] == original_hash

    # Integridad del archivo original
    assert compute_sha256(ser_path) == original_hash


def test_progress_callback_and_clean_cancellation(tmp_path: Path) -> None:
    ser_path = tmp_path / "cancel_test.ser"
    generate_synthetic_ser_streaming(
        ser_path,
        num_frames=10,
        width=48,
        height=48,
        seed=7,
    )
    original_hash = compute_sha256(ser_path)

    # Cancelación durante evaluación de calidad en streaming
    calls = 0

    def _cancel_after_3() -> bool:
        nonlocal calls
        calls += 1
        return calls > 3

    with SerReader(ser_path) as reader:
        with pytest.raises(PipelineCancelledError):
            evaluate_ser_quality(reader, cancel_check=_cancel_after_3)

    # Cancelación durante alineación/apilado dentro de run_planetary_pipeline
    out_tiff = tmp_path / "should_not_exist.tiff"
    prov_json = tmp_path / "should_not_exist.provenance.json"
    stages_seen: list[str] = []
    should_cancel = False

    def _on_progress(stage: str, current: int, total: int, message: str) -> None:
        nonlocal should_cancel
        stages_seen.append(stage)
        if stage == "align_stack" and current >= 1:
            should_cancel = True

    with pytest.raises(PipelineCancelledError):
        run_planetary_pipeline(
            ser_path=ser_path,
            output_path=out_tiff,
            keep_percent=50.0,
            progress_callback=_on_progress,
            cancel_check=lambda: should_cancel,
        )

    assert "hash" in stages_seen
    assert "quality" in stages_seen
    assert "align_stack" in stages_seen
    # Ningún archivo corrupto o parcial debe quedar escrito
    assert not out_tiff.exists()
    assert not prov_json.exists()
    # Original intacto
    assert compute_sha256(ser_path) == original_hash


def test_synthetic_and_real_benchmark_reports(tmp_path: Path) -> None:
    bench_dir = tmp_path / "results"
    report, json_path, md_path = run_synthetic_benchmark(
        num_frames=24,
        width=96,
        height=96,
        seed=2026,
        keep_percent=25.0,
        output_dir=bench_dir,
    )

    assert json_path.exists()
    assert md_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    md_text = md_path.read_text(encoding="utf-8")

    assert loaded["mode"] == "synthetic"
    assert loaded["performance"]["total_time_s"] > 0.0
    assert loaded["performance"]["frames_per_second_total"] > 0.0
    assert loaded["performance"]["peak_python_ram_bytes"] > 0
    for stage_key in ("hash", "quality", "align_stack", "export"):
        assert loaded["performance"]["stage_timings_s"][stage_key] >= 0.0

    # Validación científica: el apilado mejora PSNR y reduce ruido de fondo vs frame individual
    qual = loaded["quality"]
    assert qual["psnr_stacked_db"] > qual["psnr_best_single_db"]
    assert qual["bg_std_stacked_adu"] < qual["bg_std_best_single_adu"]
    assert "PSNR (dB)" in md_text

    # Probar modo real + comparación contra baseline externo
    real_ser = tmp_path / "real_sample.ser"
    generate_synthetic_ser_streaming(
        real_ser,
        num_frames=10,
        width=64,
        height=64,
        seed=99,
    )
    baseline_tif = tmp_path / "autostakkert_baseline.tif"
    tifffile.imwrite(baseline_tif, np.full((64, 64), 12000, dtype=np.uint16), compression=None)

    real_report, real_json, real_md = run_real_benchmark(
        input_ser=real_ser,
        baseline_image=baseline_tif,
        keep_percent=50.0,
        output_dir=bench_dir,
    )
    assert real_json.exists()
    assert real_md.exists()
    assert real_report["comparison"]["baseline"] is not None
    assert real_report["comparison"]["astra_roi"] is not None
    assert real_report["comparison"]["baseline_roi"] is not None
    assert "Baseline externo" in real_md.read_text(encoding="utf-8")


def test_interior_roi_metrics_immune_to_expanded_black_borders() -> None:
    """Añade 5 filas negras artificiales en el borde (como expand=True) y valida que ROI interior no se infla."""
    clean_f64, _ = make_synthetic_planet_ground_truth(160, 160)
    # Fondo elevado (~25,000 ADU) para reproducir el escalón 0 -> 25k ADU al expandir bordes
    clean_u16 = np.clip(np.rint(clean_f64 * 0.4 + 24000.0), 0, 65535).astype(np.uint16)

    # Simular expansión de 5 filas negras en el borde superior (como AutoStakkert! expand=True)
    black_border = np.zeros((5, 160), dtype=np.uint16)
    expanded_u16 = np.vstack([black_border, clean_u16])

    global_clean = analyze_image_metrics(clean_u16)
    global_expanded = analyze_image_metrics(expanded_u16)
    # En global, el escalón artificial de borde infla drásticamente Sobel y Laplaciano
    assert global_expanded["sobel_sharpness_norm"] > global_clean["sobel_sharpness_norm"] * 5.0
    assert global_expanded["laplacian_sharpness_norm"] > global_clean["laplacian_sharpness_norm"] * 5.0

    # En ROI interior (margen 5% sobre tamaño común 160x160 = 8 px por lado > 5 filas), no hay sesgo
    common_shape = (160, 160)
    roi_clean = analyze_image_metrics(
        extract_interior_roi(clean_u16, common_shape=common_shape, roi_margin=0.05)
    )
    roi_expanded = analyze_image_metrics(
        extract_interior_roi(expanded_u16, common_shape=common_shape, roi_margin=0.05)
    )
    assert roi_expanded["black_clip_percent"] == 0.0
    assert roi_expanded["sobel_sharpness_norm"] == pytest.approx(
        roi_clean["sobel_sharpness_norm"],
        rel=0.05,
    )
    assert roi_expanded["laplacian_sharpness_norm"] == pytest.approx(
        roi_clean["laplacian_sharpness_norm"],
        rel=0.05,
    )

