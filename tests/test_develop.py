"""Pruebas unitarias para el motor de revelado post-apilado y exportación PNG."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from astra_core.io.export import export_png, export_tiff
from astra_core.planetary.align import apply_shift
from astra_core.planetary.develop import develop_planetary_image
from astra_core.planetary.quality import score_frame_sharpness
from astra_core.provenance.record import compute_sha256


def _make_textured_lunar_rgb(size: int = 128) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disk = r <= 40.0

    # Fondo oscuro plano + disco lunar con relieve fino + mares ligeramente azulados/ocres
    img = np.full((size, size, 3), 1200.0, dtype=np.float64)
    relief = 24000.0 + 9000.0 * np.cos(r * 0.45) + 5000.0 * np.sin((yy - cy) * 0.5)
    img[disk, 0] = relief[disk]
    img[disk, 1] = relief[disk]
    img[disk, 2] = relief[disk]

    # Región rica en titanio (sutilmente azulada) y región rica en hierro (sutilmente ocre)
    blue_mare = ((yy - (cy - 10)) ** 2 + (xx - (cx - 12)) ** 2) <= 12.0**2
    ochre_region = ((yy - (cy + 12)) ** 2 + (xx - (cx + 12)) ** 2) <= 12.0**2
    img[blue_mare, 2] += 1800.0
    img[blue_mare, 0] -= 900.0
    img[ochre_region, 0] += 1800.0
    img[ochre_region, 2] -= 900.0
    return np.clip(img, 0.0, 65535.0)


def test_rgb_align_corrects_known_dispersion_and_logs_shifts() -> None:
    clean = _make_textured_lunar_rgb(128)
    dispersed = clean.copy()
    # Simular dispersión atmosférica: R desplazado (+3, -2), B desplazado (-2, +3)
    dispersed[:, :, 0] = apply_shift(clean[:, :, 0], dy=3, dx=-2)
    dispersed[:, :, 2] = apply_shift(clean[:, :, 2], dy=-2, dx=3)

    res = develop_planetary_image(dispersed, rgb_align=True, max_rgb_shift=8)
    assert res.rgb_align_shifts is not None
    assert abs(res.rgb_align_shifts["red"]["dy"] - (-3)) <= 1
    assert abs(res.rgb_align_shifts["red"]["dx"] - 2) <= 1
    assert abs(res.rgb_align_shifts["blue"]["dy"] - 2) <= 1
    assert abs(res.rgb_align_shifts["blue"]["dx"] - (-3)) <= 1

    # El error respecto a la imagen sin dispersión debe bajar drásticamente en el interior
    roi = (slice(16, 112), slice(16, 112))
    err_before = float(np.mean(np.abs(dispersed[roi] - clean[roi])))
    err_after = float(np.mean(np.abs(res.image[roi] - clean[roi])))
    assert err_after < err_before * 0.25


def test_wavelets_mineral_saturation_and_highlight_protection() -> None:
    rng = np.random.default_rng(123)
    clean = _make_textured_lunar_rgb(128)
    noisy = np.clip(clean + rng.normal(0.0, 80.0, size=clean.shape), 0.0, 65535.0)

    # 1) Wavelets aumenta la nitidez Sobel del disco sin NaN/Inf ni amplificar cielo negro
    dev_w = develop_planetary_image(
        noisy,
        detail_strength=1.2,
        denoise_strength=0.4,
    )
    assert np.all(np.isfinite(dev_w.image))
    disk_roi = (slice(32, 96), slice(32, 96))
    sky_roi = (slice(2, 18), slice(2, 18))
    assert score_frame_sharpness(dev_w.image[disk_roi]) > score_frame_sharpness(noisy[disk_roi]) * 1.2
    assert float(np.std(dev_w.image[sky_roi])) <= float(np.std(noisy[sky_roi])) * 1.15

    # 2) Luna Mineral incrementa separación cromática manteniendo fondo neutro
    dev_m = develop_planetary_image(clean, mineral_saturation=3.5)
    # Separación (B - R) en el mare azulado (54, 52)
    sep_before = float(clean[54, 52, 2] - clean[54, 52, 0])
    sep_after = float(dev_m.image[54, 52, 2] - dev_m.image[54, 52, 0])
    assert sep_after > sep_before * 2.0
    # Cielo oscuro en (4, 4) sigue neutro
    assert float(dev_m.image[4, 4, 0]) == pytest.approx(float(dev_m.image[4, 4, 1]), abs=5.0)
    assert float(dev_m.image[4, 4, 2]) == pytest.approx(float(dev_m.image[4, 4, 1]), abs=5.0)

    # 3) Protección de altas luces evita clipping duro en cráteres muy brillantes
    bright = clean.copy()
    bright[60:68, 60:68, :] = 64500.0
    dev_no_hl = develop_planetary_image(bright, detail_strength=1.5, highlight_protection=0.0)
    dev_hl = develop_planetary_image(bright, detail_strength=1.5, highlight_protection=0.8)
    clipped_no_hl = int(np.count_nonzero(dev_no_hl.image >= 65534.5))
    clipped_hl = int(np.count_nonzero(dev_hl.image >= 65534.5))
    assert clipped_hl <= clipped_no_hl
    assert float(np.max(dev_hl.image)) < 65535.0


def test_png_and_tiff_export_preserve_original_file(tmp_path: Path) -> None:
    fake_ser = tmp_path / "source.ser"
    fake_ser.write_bytes(b"original-immutable-ser-content")
    original_hash = compute_sha256(fake_ser)

    img = _make_textured_lunar_rgb(64)
    png_8 = export_png(img, tmp_path / "share_8bit.png", bit_depth=8, input_bit_depth=16, source_path=fake_ser)
    png_16 = export_png(img, tmp_path / "share_16bit.png", bit_depth=16, input_bit_depth=16, source_path=fake_ser)
    tiff_16 = export_tiff(img, tmp_path / "sci_16bit.tiff", bit_depth=16, input_bit_depth=16, source_path=fake_ser)

    assert png_8.exists() and png_8.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png_16.exists() and png_16.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert tiff_16.exists() and tifffile.imread(tiff_16).shape == (64, 64, 3)

    # Verificar que bloquear sobrescritura del .SER original funciona también en PNG
    with pytest.raises(ValueError):
        export_png(img, fake_ser, source_path=fake_ser)

    assert compute_sha256(fake_ser) == original_hash


def test_develop_preview_1400px_float32_is_fast() -> None:
    """Valida que el revelado vectorizado en float32 sobre vista previa 1400x930 es ágil."""
    import time

    preview = np.full((930, 1400, 3), 24000.0, dtype=np.float32)
    preview[200:700, 400:1000, 0] += 12000.0
    preview[200:700, 400:1000, 1] += 10000.0
    preview[200:700, 400:1000, 2] += 14000.0

    # Warm-up
    develop_planetary_image(
        preview,
        detail_strength=1.0,
        mineral_saturation=2.5,
        highlight_protection=0.3,
        output_dtype=np.float32,
    )

    t0 = time.perf_counter()
    res = develop_planetary_image(
        preview,
        detail_strength=1.0,
        mineral_saturation=2.5,
        highlight_protection=0.3,
        output_dtype=np.float32,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.image.dtype == np.float32
    assert res.image.shape == preview.shape
    # Umbral holgado para CI/laptop (< 250 ms), con objetivo real ~15-60 ms
    assert elapsed_ms < 250.0
