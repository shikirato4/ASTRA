"""Pruebas unitarias para el motor de revelado post-apilado y exportación PNG."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile

from astra_core.io.export import export_fits, export_png, export_tiff
from astra_core.io.load import load_stacked_image
from astra_core.planetary.align import apply_shift
from astra_core.planetary.develop import (
    DEVELOP_PRESET_SCHEMA,
    DevelopParams,
    compute_rgb_histogram,
    develop_params_from_preset_dict,
    develop_params_to_preset_dict,
    develop_planetary_image,
    suggest_develop_params,
)
from astra_core.planetary.quality import score_frame_sharpness
from astra_core.provenance.record import ProvenanceRecord, compute_sha256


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


def test_black_point_gamma_determinism_and_provenance(tmp_path: Path) -> None:
    """Verifica rango válido, determinismo exacto y registro en .provenance.json de black_point y gamma."""
    img = _make_textured_lunar_rgb(128)
    # Elevar el fondo gris a ~6000 ADU (~0.091)
    gray_sky = np.clip(img + 4800.0, 0.0, 65535.0)

    r1 = develop_planetary_image(gray_sky, black_point=0.08, gamma=1.35, highlight_protection=0.2)
    r2 = develop_planetary_image(gray_sky, black_point=0.08, gamma=1.35, highlight_protection=0.2)
    assert np.array_equal(r1.image, r2.image)
    assert float(np.min(r1.image)) >= 0.0
    assert float(np.max(r1.image)) <= 65535.0
    # El cielo gris (esquina) se oscurece notablemente con black_point=0.08
    assert float(np.mean(r1.image[:10, :10])) < float(np.mean(gray_sky[:10, :10])) * 0.45

    # Gamma > 1 aclara los tonos medios respecto a gamma = 1
    r_lin = develop_planetary_image(img, black_point=0.0, gamma=1.0)
    r_gam = develop_planetary_image(img, black_point=0.0, gamma=1.5)
    assert float(np.mean(r_gam.image[48:80, 48:80])) > float(np.mean(r_lin.image[48:80, 48:80]))

    # Validación estricta de rangos
    with pytest.raises(ValueError):
        develop_planetary_image(img, black_point=-0.01)
    with pytest.raises(ValueError):
        develop_planetary_image(img, black_point=0.30)
    with pytest.raises(ValueError):
        develop_planetary_image(img, gamma=0.40)
    with pytest.raises(ValueError):
        develop_planetary_image(img, gamma=2.50)

    # Registro en .provenance.json
    prov_dict = r1.to_provenance_dict()
    assert prov_dict["black_point"] == pytest.approx(0.08)
    assert prov_dict["gamma"] == pytest.approx(1.35)

    src_file = tmp_path / "dummy.tiff"
    export_tiff(gray_sky, src_file, bit_depth=16, input_bit_depth=16)
    prov = ProvenanceRecord.from_input_file(src_file)
    prov.add_operation("planetary_develop", "0.2.0", parameters=prov_dict)
    saved_prov = prov.save_json(tmp_path / "dummy.provenance.json")
    assert '"black_point": 0.08' in saved_prov.read_text(encoding="utf-8")
    assert '"gamma": 1.35' in saved_prov.read_text(encoding="utf-8")


def test_suggest_develop_params_color_cast_rgb_dispersion_and_pure_noise() -> None:
    """Valida auto-revelado científico: dominante magenta, dispersión RGB y protección en ruido puro."""
    rng = np.random.default_rng(20261129)
    clean = _make_textured_lunar_rgb(128)

    # 1) Escena con dominante magenta (R y B elevados, G bajo) + dispersión RGB de 2 px + fondo gris
    tinted = clean.copy()
    tinted[:, :, 0] = np.clip(tinted[:, :, 0] * 1.25 + 3500.0, 0.0, 65535.0)
    tinted[:, :, 1] = np.clip(tinted[:, :, 1] * 0.72 + 3000.0, 0.0, 65535.0)
    tinted[:, :, 2] = np.clip(tinted[:, :, 2] * 1.20 + 3500.0, 0.0, 65535.0)
    tinted[:, :, 0] = apply_shift(tinted[:, :, 0], dy=2, dx=-1)
    tinted[:, :, 2] = apply_shift(tinted[:, :, 2], dy=-1, dx=2)

    params, diag = suggest_develop_params(tinted)
    assert isinstance(params, DevelopParams)
    assert params.rgb_align is True
    assert params.auto_neutralize_color is True
    assert diag["rgb_dispersion_px"] > 1.0
    assert params.detail_strength > 0.3
    # Las ganancias sugeridas deben impulsar G respecto a R/B para corregir la dominante magenta
    assert params.color_gains[1] > params.color_gains[0]
    assert params.color_gains[1] > params.color_gains[2]

    # En monocromo con cielo gris elevado (sin neutralización RGB), sí sugiere black_point > 0
    gray_sky_mono = np.clip(clean[:, :, 1] + 5000.0, 0.0, 65535.0)
    mono_params, _ = suggest_develop_params(gray_sky_mono)
    assert mono_params.black_point > 0.0

    # Aplicar parámetros sugeridos reduce drásticamente la dominante magenta en el disco
    dev = develop_planetary_image(tinted, **params.to_kwargs())
    disk = (slice(48, 80), slice(48, 80))
    cast_before = abs(float(np.mean(tinted[disk][:, :, 0])) - float(np.mean(tinted[disk][:, :, 1])))
    cast_after = abs(float(np.mean(dev.image[disk][:, :, 0])) - float(np.mean(dev.image[disk][:, :, 1])))
    assert cast_after < cast_before * 0.35

    # Determinismo exacto
    params2, diag2 = suggest_develop_params(tinted)
    assert params == params2
    assert diag == diag2

    # 2) Imagen puramente ruidosa: NO debe sobre-enfocar (detail_strength == 0.0)
    pure_noise = np.clip(rng.normal(20000.0, 4000.0, size=(128, 128)), 0.0, 65535.0)
    noise_params, noise_diag = suggest_develop_params(pure_noise)
    assert noise_params.detail_strength == 0.0
    assert noise_diag["structure_snr"] < 0.70


def test_load_stacked_image_tiff16_and_fits_roundtrip(tmp_path: Path) -> None:
    """Verifica carga fiel y sin modificación en disco de TIFF 16-bit y FITS exportados por ASTRA."""
    rgb = _make_textured_lunar_rgb(64)
    tiff_path = export_tiff(rgb, tmp_path / "moon_stack.tiff", bit_depth=16, input_bit_depth=16)
    fits_path = export_fits(rgb, tmp_path / "moon_stack.fits", bit_depth=32, input_bit_depth=16)

    sha_tiff_before = compute_sha256(tiff_path)
    sha_fits_before = compute_sha256(fits_path)

    loaded_tiff = load_stacked_image(tiff_path)
    assert loaded_tiff.format == "tiff"
    assert loaded_tiff.bit_depth == 16
    assert loaded_tiff.image.dtype == np.uint16
    assert loaded_tiff.image.shape == (64, 64, 3)
    assert loaded_tiff.sha256 == sha_tiff_before
    assert np.allclose(loaded_tiff.image.astype(np.float64), np.rint(rgb), atol=1.0)

    loaded_fits = load_stacked_image(fits_path)
    assert loaded_fits.format == "fits"
    assert loaded_fits.bit_depth == 32
    assert loaded_fits.image.dtype == np.float32
    assert loaded_fits.image.shape == (64, 64, 3)
    assert loaded_fits.sha256 == sha_fits_before
    assert np.allclose(loaded_fits.image.astype(np.float64), rgb, atol=1e-2)

    # Inmutabilidad absoluta de los archivos originales en disco
    assert compute_sha256(tiff_path) == sha_tiff_before
    assert compute_sha256(fits_path) == sha_fits_before


def test_magenta_raw_neutralization_and_mineral_sky_protection() -> None:
    """Verifica eliminación total de tinte magenta PIPP/RAW en cielo + disco y protección de cielo en Luna Mineral."""
    clean = _make_textured_lunar_rgb(128)
    # Simular TIFF 16-bit PIPP/RAW sin balancear: pedestal magenta en cielo + dominante magenta fuerte en la Luna
    raw_magenta = np.empty_like(clean)
    raw_magenta[:, :, 0] = np.clip((clean[:, :, 0] - 1200.0) * 1.35 + 4800.0, 0.0, 65535.0)
    raw_magenta[:, :, 1] = np.clip((clean[:, :, 1] - 1200.0) * 0.70 + 1800.0, 0.0, 65535.0)
    raw_magenta[:, :, 2] = np.clip((clean[:, :, 2] - 1200.0) * 1.25 + 4400.0, 0.0, 65535.0)

    sky = (slice(2, 18), slice(2, 18))
    disk = (slice(48, 80), slice(48, 80))

    # 1) Preset Luna Mineral completo con auto_neutralize_color=True
    res = develop_planetary_image(
        raw_magenta,
        auto_neutralize_color=True,
        detail_strength=0.9,
        mineral_saturation=3.5,
        highlight_protection=0.35,
    )
    sky_r = float(np.mean(res.image[sky][:, :, 0]))
    sky_g = float(np.mean(res.image[sky][:, :, 1]))
    sky_b = float(np.mean(res.image[sky][:, :, 2]))
    # El cielo oscuro queda estrictamente neutro (antes tenía ~3000 ADU de exceso magenta)
    assert abs(sky_r - sky_g) < 60.0
    assert abs(sky_b - sky_g) < 60.0

    # El disco lunar queda balanceado (sin dominante magenta global)
    disk_r = float(np.mean(res.image[disk][:, :, 0]))
    disk_g = float(np.mean(res.image[disk][:, :, 1]))
    disk_b = float(np.mean(res.image[disk][:, :, 2]))
    assert abs(disk_r - disk_g) < disk_g * 0.08
    assert abs(disk_b - disk_g) < disk_g * 0.08

    # Diferencia mineral real preservada (mare azulado más azul que región ocre)
    mare_br = float(res.image[54, 52, 2] - res.image[54, 52, 0])
    ochre_br = float(res.image[76, 76, 2] - res.image[76, 76, 0])
    assert mare_br > ochre_br + 1000.0

    # Trazabilidad en provenance
    prov = res.to_provenance_dict()
    assert prov["auto_neutralize_color"] is True
    assert "color_gains" in prov
    assert "neutralize_bg_pedestal" in prov

    # 2) Incluso con auto_neutralize_color=False, Luna Mineral NO amplifica el tinte del cielo oscuro
    res_no_neut = develop_planetary_image(
        raw_magenta,
        auto_neutralize_color=False,
        mineral_saturation=4.0,
    )
    sky_cast_before = abs(
        float(np.mean(raw_magenta[sky][:, :, 0])) - float(np.mean(raw_magenta[sky][:, :, 1]))
    )
    sky_cast_after = abs(
        float(np.mean(res_no_neut.image[sky][:, :, 0])) - float(np.mean(res_no_neut.image[sky][:, :, 1]))
    )
    assert sky_cast_after <= sky_cast_before * 1.05


def test_bright_magenta_sky_no_green_cast_after_neutralization() -> None:
    """Regresión: cielo magenta brillante (R=0.35, G=0.15, B=0.35) nunca debe volverse verde."""
    size = 128
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disk = r <= 36.0

    # Escena normalizada [0, 1] llevada a rango 16-bit [0, 65535]:
    # Cielo con pedestal magenta alto distinto de cero en los 3 canales (R=0.35, G=0.15, B=0.35)
    # + borde negro 0 de alineación en 2 px exteriores (caso real PIPP/AutoStakkert)
    # + Luna con G más bajo que R y B
    rng = np.random.default_rng(20261129)
    img_norm = np.zeros((size, size, 3), dtype=np.float64)
    img_norm[:, :, 0] = 0.35 + rng.normal(0.0, 0.002, size=(size, size))
    img_norm[:, :, 1] = 0.15 + rng.normal(0.0, 0.002, size=(size, size))
    img_norm[:, :, 2] = 0.35 + rng.normal(0.0, 0.002, size=(size, size))

    lunar_relief = 0.34 + 0.08 * np.cos(r * 0.45) + 0.05 * np.sin((yy - cy) * 0.5)
    img_norm[disk, 0] += lunar_relief[disk] * 1.15
    img_norm[disk, 1] += lunar_relief[disk] * 0.65
    img_norm[disk, 2] += lunar_relief[disk] * 1.10

    # Borde negro exacto de 2 px (como padding de apilado)
    img_norm[:2, :, :] = 0.0
    img_norm[-2:, :, :] = 0.0
    img_norm[:, :2, :] = 0.0
    img_norm[:, -2:, :] = 0.0

    img_16 = np.clip(img_norm * 65535.0, 0.0, 65535.0)
    sky_roi = (slice(4, 22), slice(4, 22))
    moon_roi = (slice(48, 80), slice(48, 80))

    # Dominante inicial en la Luna (en unidades normalizadas [0, 1])
    moon_before = np.mean(img_16[moon_roi] / 65535.0, axis=(0, 1))
    moon_rg_before = abs(float(moon_before[0] - moon_before[1]))
    moon_bg_before = abs(float(moon_before[2] - moon_before[1]))

    # Probar los 3 modos reales: Equilibrado, Luna Mineral y Auto-revelado
    auto_params, _ = suggest_develop_params(img_16)
    configs = {
        "balanced": {
            "auto_neutralize_color": True,
            "detail_strength": 0.75,
            "highlight_protection": 0.25,
        },
        "mineral_moon": {
            "auto_neutralize_color": True,
            "detail_strength": 0.90,
            "mineral_saturation": 3.50,
            "highlight_protection": 0.35,
        },
        "auto_develop": auto_params.to_kwargs(),
    }

    for mode_name, kwargs in configs.items():
        res = develop_planetary_image(img_16, **kwargs)
        out_norm = res.image / 65535.0

        sky_rgb = np.mean(out_norm[sky_roi], axis=(0, 1))
        moon_rgb = np.mean(out_norm[moon_roi], axis=(0, 1))

        # 1) Cielo oscuro y estrictamente neutro (cero tinte verde, cero tinte magenta)
        assert float(np.mean(sky_rgb)) < 0.02, f"{mode_name}: cielo demasiado brillante ({sky_rgb})"
        assert abs(float(sky_rgb[1] - sky_rgb[0])) < 0.005, f"{mode_name}: tinte G-R en cielo ({sky_rgb})"
        assert abs(float(sky_rgb[1] - sky_rgb[2])) < 0.005, f"{mode_name}: tinte G-B en cielo ({sky_rgb})"

        # 2) Luna neutra (>85% reducción de dominante) y señal preservada
        moon_rg_after = abs(float(moon_rgb[0] - moon_rgb[1]))
        moon_bg_after = abs(float(moon_rgb[2] - moon_rgb[1]))
        assert moon_rg_after < moon_rg_before * 0.15, (
            f"{mode_name}: dominante R-G no reducida >85% ({moon_rg_before:.4f} -> {moon_rg_after:.4f})"
        )
        assert moon_bg_after < moon_bg_before * 0.15, (
            f"{mode_name}: dominante B-G no reducida >85% ({moon_bg_before:.4f} -> {moon_bg_after:.4f})"
        )
        assert float(np.mean(moon_rgb)) > 0.20, f"{mode_name}: señal lunar aplastada ({moon_rgb})"


def test_extreme_raw_pipp_magenta_3_8x_neutralized_across_all_profiles() -> None:
    """Regresión extrema: cielo magenta (0.30, 0.05, 0.30) + Luna con desfase 3.8x entre R/B y G."""
    size = 128
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disk = r <= 36.0

    rng = np.random.default_rng(20261130)
    img_norm = np.zeros((size, size, 3), dtype=np.float64)
    # Cielo magenta extremo (R=0.30, G=0.05, B=0.30) con ruido suave
    img_norm[:, :, 0] = 0.30 + rng.normal(0.0, 0.0015, size=(size, size))
    img_norm[:, :, 1] = 0.05 + rng.normal(0.0, 0.0015, size=(size, size))
    img_norm[:, :, 2] = 0.30 + rng.normal(0.0, 0.0015, size=(size, size))

    # Señal lunar neta con desfase ~3.8x (R=+0.42, G=+0.11, B=+0.40) + relieve fino
    relief_mod = 1.0 + 0.18 * np.cos(r * 0.45) + 0.10 * np.sin((yy - cy) * 0.5)
    img_norm[disk, 0] += 0.42 * relief_mod[disk]
    img_norm[disk, 1] += 0.11 * relief_mod[disk]
    img_norm[disk, 2] += 0.40 * relief_mod[disk]

    img_16 = np.clip(img_norm * 65535.0, 0.0, 65535.0)
    sky_roi = (slice(4, 22), slice(4, 22))
    moon_roi = (slice(48, 80), slice(48, 80))

    auto_params, _ = suggest_develop_params(img_16)
    profiles = {
        "balanced": {
            "auto_neutralize_color": True,
            "detail_strength": 0.75,
            "highlight_protection": 0.25,
        },
        "max_detail": {
            "auto_neutralize_color": True,
            "detail_strength": 1.50,
            "highlight_protection": 0.45,
        },
        "mineral_moon": {
            "auto_neutralize_color": True,
            "detail_strength": 0.90,
            "mineral_saturation": 3.50,
            "highlight_protection": 0.35,
        },
        "auto_develop": auto_params.to_kwargs(),
    }

    for name, kwargs in profiles.items():
        res = develop_planetary_image(img_16, **kwargs)
        out_norm = res.image / 65535.0

        sky_rgb = np.mean(out_norm[sky_roi], axis=(0, 1))
        moon_med = np.median(out_norm[moon_roi], axis=(0, 1))

        # 1) Cielo estrictamente negro neutro
        assert float(np.mean(sky_rgb)) < 0.01, f"{name}: cielo brillante ({sky_rgb})"
        assert abs(float(sky_rgb[0] - sky_rgb[1])) < 0.005, f"{name}: cielo R-G ({sky_rgb})"
        assert abs(float(sky_rgb[2] - sky_rgb[1])) < 0.005, f"{name}: cielo B-G ({sky_rgb})"

        # 2) Luna estrictamente neutra (< 3% desviación relativa incluso con Luna Mineral 3.5x)
        med_r, med_g, med_b = float(moon_med[0]), float(moon_med[1]), float(moon_med[2])
        assert med_g > 0.15, f"{name}: señal lunar demasiado baja ({moon_med})"
        assert abs(med_r - med_g) / med_g < 0.03, (
            f"{name}: morado residual R vs G ({med_r:.4f} vs {med_g:.4f})"
        )
        assert abs(med_b - med_g) / med_g < 0.03, (
            f"{name}: morado residual B vs G ({med_b:.4f} vs {med_g:.4f})"
        )


def test_dark_14bit_in_16bit_with_hot_pixels_and_near_saturation_moon() -> None:
    """Regresión para 2 casos borde reales que rompían object_mask y devolvían (1,1,1):
    1) TIFF lineal oscuro (14-bit en contenedor 16-bit) + hot pixels aislados en 1.0.
    2) Luna muy brillante cerca de saturación (R/B ~ 0.96, G ~ 0.25) + cielo magenta.
    """
    size = 128
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disk = r <= 36.0
    sky_roi = (slice(4, 22), slice(4, 22))
    moon_roi = (slice(48, 80), slice(48, 80))

    # --- Caso 1: TIFF lineal oscuro (14-bit sin escalar en 16-bit) + hot pixels en 1.0 ---
    rng = np.random.default_rng(20261201)
    dark_norm = np.zeros((size, size, 3), dtype=np.float64)
    dark_norm[:, :, 0] = 0.015 + rng.normal(0.0, 0.0005, size=(size, size))
    dark_norm[:, :, 1] = 0.004 + rng.normal(0.0, 0.0005, size=(size, size))
    dark_norm[:, :, 2] = 0.014 + rng.normal(0.0, 0.0005, size=(size, size))
    relief = 1.0 + 0.15 * np.cos(r * 0.4)
    dark_norm[disk, 0] += 0.065 * relief[disk]  # R total ~ 0.08
    dark_norm[disk, 1] += 0.016 * relief[disk]  # G total ~ 0.02
    dark_norm[disk, 2] += 0.066 * relief[disk]  # B total ~ 0.08

    # Inyectar 25 hot pixels aislados en 1.0 (65535 ADU)
    for hy, hx in zip(rng.integers(0, size, 25), rng.integers(0, size, 25), strict=True):
        dark_norm[hy, hx, :] = 1.0

    dark_16 = np.clip(dark_norm * 65535.0, 0.0, 65535.0).astype(np.uint16)
    res_dark = develop_planetary_image(dark_16, auto_neutralize_color=True, max_value=65535.0)
    assert res_dark.parameters["color_gains"] != [1.0, 1.0, 1.0]
    assert res_dark.parameters["neutralize_mask_fraction"] > 0.0
    out_dark = res_dark.image / 65535.0
    sky_dark = np.mean(out_dark[sky_roi], axis=(0, 1))
    moon_dark = np.median(out_dark[moon_roi], axis=(0, 1))
    assert float(np.mean(sky_dark)) < 0.01
    assert abs(float(sky_dark[0] - sky_dark[1])) < 0.005
    assert abs(float(moon_dark[0] - moon_dark[1])) / float(moon_dark[1]) < 0.05
    assert abs(float(moon_dark[2] - moon_dark[1])) / float(moon_dark[1]) < 0.05

    # --- Caso 2: Luna muy brillante con R/B cerca de saturación (0.965) y G bajo (0.25) ---
    bright_norm = np.zeros((size, size, 3), dtype=np.float64)
    bright_norm[:, :, 0] = 0.22 + rng.normal(0.0, 0.001, size=(size, size))
    bright_norm[:, :, 1] = 0.06 + rng.normal(0.0, 0.001, size=(size, size))
    bright_norm[:, :, 2] = 0.21 + rng.normal(0.0, 0.001, size=(size, size))
    bright_norm[disk, 0] = np.clip(0.965 + 0.010 * np.cos(r[disk] * 0.4), 0.0, 0.99)
    bright_norm[disk, 1] = np.clip(0.250 + 0.008 * np.cos(r[disk] * 0.4), 0.0, 0.99)
    bright_norm[disk, 2] = np.clip(0.965 + 0.010 * np.cos(r[disk] * 0.4), 0.0, 0.99)

    bright_16 = np.clip(bright_norm * 65535.0, 0.0, 65535.0).astype(np.uint16)
    res_bright = develop_planetary_image(
        bright_16,
        auto_neutralize_color=True,
        mineral_saturation=3.5,
        max_value=65535.0,
    )
    assert res_bright.parameters["color_gains"] != [1.0, 1.0, 1.0]
    assert res_bright.parameters["neutralize_mask_tier"] == "relaxed_995"
    out_bright = res_bright.image / 65535.0
    sky_bright = np.mean(out_bright[sky_roi], axis=(0, 1))
    moon_bright = np.median(out_bright[moon_roi], axis=(0, 1))
    assert float(np.mean(sky_bright)) < 0.01
    assert abs(float(sky_bright[0] - sky_bright[1])) < 0.005
    assert abs(float(moon_bright[0] - moon_bright[1])) / float(moon_bright[1]) < 0.05
    assert abs(float(moon_bright[2] - moon_bright[1])) / float(moon_bright[1]) < 0.05


def test_real_pipp_high_pedestal_sky_low_contrast_moon_neutralization() -> None:
    """Regresión exacta de TIFF lunar real PIPP/RAW: cielo alto (~30k/21.7k/31.9k) y Luna +6.5k/+2.8k/+6.8k.

    En este caso ``p15_lum / p95_lum ≈ 0.86 > 0.78``, pero el cielo forma una meseta plana
    (``dark_mad << span``) que debe detectarse y restarse por canal antes de balancear la Luna.
    """
    size = 128
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disk = r <= 32.0  # ~20% del frame, igual que la captura lunar real

    rng = np.random.default_rng(20261202)
    img = np.zeros((size, size, 3), dtype=np.float64)
    img[:, :, 0] = 30400.0 + rng.normal(0.0, 45.0, size=(size, size))
    img[:, :, 1] = 21768.0 + rng.normal(0.0, 35.0, size=(size, size))
    img[:, :, 2] = 31902.0 + rng.normal(0.0, 45.0, size=(size, size))

    relief = 1.0 + 0.25 * np.cos(r * 0.45) + 0.15 * np.sin((yy - cy) * 0.5)
    img[disk, 0] += 7000.0 * relief[disk]
    img[disk, 1] += 3000.0 * relief[disk]
    img[disk, 2] += 7200.0 * relief[disk]
    img_16 = np.clip(img, 0.0, 65535.0).astype(np.uint16)

    sky_roi = (slice(4, 22), slice(4, 22))
    moon_roi = (slice(50, 78), slice(50, 78))

    res = develop_planetary_image(
        img_16,
        auto_neutralize_color=True,
        detail_strength=0.75,
        highlight_protection=0.25,
        max_value=65535.0,
    )
    # Debe detectar el cielo alto (bg_pedestal > 20000 ADU, no [0, 0, 0]) y aplicar ganancias ~2.3x en G/R
    bg = res.parameters["neutralize_bg_pedestal"]
    gains = res.parameters["color_gains"]
    assert bg[0] > 29000.0 and bg[1] > 20000.0 and bg[2] > 30000.0
    assert gains[1] / gains[0] > 2.0

    sky_med = np.median(res.image[sky_roi], axis=(0, 1))
    moon_med = np.median(res.image[moon_roi], axis=(0, 1))
    assert float(np.max(sky_med)) < 200.0
    assert abs(float(moon_med[0] - moon_med[1])) / float(moon_med[1]) < 0.05
    assert abs(float(moon_med[2] - moon_med[1])) / float(moon_med[1]) < 0.05


def test_white_point_compressed_moon_mineral_mask_and_provenance(tmp_path: Path) -> None:
    """Regresión: Luna comprimida (~0.08 tras restar cielo alto) con mares azulados y tierras ocres 3%."""
    size = 128
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size / 2.0, size / 2.0
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    disk = r <= 34.0
    blue_mare = ((yy - (cy - 10)) ** 2 + (xx - (cx - 10)) ** 2) <= 10.0**2
    ochre_highland = ((yy - (cy + 10)) ** 2 + (xx - (cx + 10)) ** 2) <= 10.0**2

    rng = np.random.default_rng(20261203)
    img_norm = np.zeros((size, size, 3), dtype=np.float64)
    # Cielo con pedestal alto (~0.48) + ruido fino
    img_norm[:, :, 0] = 0.48 + rng.normal(0.0, 0.0005, size=(size, size))
    img_norm[:, :, 1] = 0.34 + rng.normal(0.0, 0.0005, size=(size, size))
    img_norm[:, :, 2] = 0.49 + rng.normal(0.0, 0.0005, size=(size, size))

    # Señal lunar neta comprimida (~0.08 sobre el cielo) con sutil contraste mineral del 3%
    relief = 0.08 * (1.0 + 0.18 * np.cos(r * 0.45))
    img_norm[disk, 0] += relief[disk] * 1.10
    img_norm[disk, 1] += relief[disk] * 0.65
    img_norm[disk, 2] += relief[disk] * 1.08

    # Mares azulados (+3% B, -3% R) y tierras altas ocres (+3% R, -3% B)
    img_norm[blue_mare, 2] += 0.0024
    img_norm[blue_mare, 0] -= 0.0024
    img_norm[ochre_highland, 0] += 0.0024
    img_norm[ochre_highland, 2] -= 0.0024

    img_16 = np.clip(img_norm * 65535.0, 0.0, 65535.0).astype(np.uint16)
    sky_roi = (slice(4, 20), slice(4, 20))

    # 1) suggest_develop_params sugiere white_point < 0.5 sobre señal comprimida
    sug_params, sug_diag = suggest_develop_params(img_16, max_value=65535.0)
    assert sug_params.white_point < 0.50
    assert sug_diag["white_point"] == pytest.approx(sug_params.white_point)
    assert sug_diag["p995_effective"] < 0.25

    # Sobre una imagen bien expuesta (p99.5 > 0.75), suggest_develop_params mantiene white_point == 1.0
    well_exposed = _make_textured_lunar_rgb(128)
    well_exposed = np.clip(well_exposed * 1.5, 0.0, 65535.0)
    well_params, _ = suggest_develop_params(well_exposed, max_value=65535.0)
    assert well_params.white_point == pytest.approx(1.0)

    # 2) Aplicar white_point + Luna Mineral recupera brillo real sin recortar altas luces ni colorear el cielo
    res_raw_neut = develop_planetary_image(
        img_16,
        auto_neutralize_color=True,
        white_point=1.0,
        mineral_saturation=1.0,
        max_value=65535.0,
    )
    res_wp_mineral = develop_planetary_image(
        img_16,
        auto_neutralize_color=True,
        white_point=sug_params.white_point,
        mineral_saturation=3.5,
        highlight_protection=0.25,
        max_value=65535.0,
    )
    out_raw = res_raw_neut.image / 65535.0
    out_wp = res_wp_mineral.image / 65535.0

    # Brillo lunar real recuperado (> 3x más brillante) sin saturar cráteres (< 0.99)
    assert float(np.median(out_wp[disk])) > float(np.median(out_raw[disk])) * 3.0
    assert float(np.max(out_wp)) < 0.99

    # Cielo negro sigue estrictamente neutro sin ruido de color amplificado
    sky_rgb = np.mean(out_wp[sky_roi], axis=(0, 1))
    assert float(np.mean(sky_rgb)) < 0.02
    assert abs(float(sky_rgb[0] - sky_rgb[1])) < 0.005
    assert abs(float(sky_rgb[2] - sky_rgb[1])) < 0.005

    # Contraste mineral (B - R) en mare azulado vs tierra alta ocre claramente realzado
    mare_br_base = float(np.mean(out_raw[blue_mare, 2] - out_raw[blue_mare, 0]))
    ochre_br_base = float(np.mean(out_raw[ochre_highland, 2] - out_raw[ochre_highland, 0]))
    mare_br_min = float(np.mean(out_wp[blue_mare, 2] - out_wp[blue_mare, 0]))
    ochre_br_min = float(np.mean(out_wp[ochre_highland, 2] - out_wp[ochre_highland, 0]))
    assert (mare_br_min - ochre_br_min) > (mare_br_base - ochre_br_base) * 5.0

    # 3) Trazabilidad de white_point en .provenance.json
    prov_dict = res_wp_mineral.to_provenance_dict()
    assert prov_dict["white_point"] == pytest.approx(sug_params.white_point)
    src_tiff = export_tiff(img_16, tmp_path / "compressed_moon.tiff", bit_depth=16, input_bit_depth=16)
    prov = ProvenanceRecord.from_input_file(src_tiff)
    prov.add_operation("planetary_develop", "0.2.0", parameters=prov_dict)
    saved_prov = prov.save_json(tmp_path / "compressed_moon.provenance.json")
    assert f'"white_point": {sug_params.white_point}' in saved_prov.read_text(encoding="utf-8")


def test_advanced_color_zero_params_exact_neutrality() -> None:
    """Con todos los nuevos parámetros de color en 0.0, la salida es bit a bit idéntica."""
    img = _make_textured_lunar_rgb(96)
    base = develop_planetary_image(
        img,
        detail_strength=0.75,
        mineral_saturation=2.0,
        black_point=0.02,
        white_point=0.95,
        gamma=1.10,
        highlight_protection=0.25,
        max_value=65535.0,
    )
    with_zeros = develop_planetary_image(
        img,
        detail_strength=0.75,
        mineral_saturation=2.0,
        black_point=0.02,
        white_point=0.95,
        gamma=1.10,
        highlight_protection=0.25,
        temperature=0.0,
        tint=0.0,
        vibrance=0.0,
        sat_red_ochre=0.0,
        sat_yellow=0.0,
        sat_blue_cyan=0.0,
        max_value=65535.0,
    )
    assert np.array_equal(base.image, with_zeros.image)
    assert with_zeros.parameters["selective_color_applied"] is False


def test_temperature_and_tint_preserve_black_sky_and_direction() -> None:
    """Temperatura (+50/-50) y Matiz (+50/-50) desplazan R/B y G en dirección correcta dejando el cielo en 0."""
    size = 96
    yy, xx = np.mgrid[0:size, 0:size]
    disk = ((yy - 48.0) ** 2 + (xx - 48.0) ** 2) <= 24.0**2
    img = np.zeros((size, size, 3), dtype=np.float64)
    img[disk, :] = 32000.0
    sky_roi = (slice(2, 16), slice(2, 16))

    warm = develop_planetary_image(img, temperature=50.0, max_value=65535.0)
    cool = develop_planetary_image(img, temperature=-50.0, max_value=65535.0)
    assert float(np.max(warm.image[sky_roi])) == 0.0
    assert float(np.max(cool.image[sky_roi])) == 0.0
    warm_rb = float(np.mean(warm.image[disk, 0]) / np.mean(warm.image[disk, 2]))
    cool_rb = float(np.mean(cool.image[disk, 0]) / np.mean(cool.image[disk, 2]))
    assert warm_rb > 1.20
    assert cool_rb < 0.85

    magenta = develop_planetary_image(img, tint=50.0, max_value=65535.0)
    green = develop_planetary_image(img, tint=-50.0, max_value=65535.0)
    assert float(np.max(magenta.image[sky_roi])) == 0.0
    assert float(np.max(green.image[sky_roi])) == 0.0
    # tint=+50 baja G respecto a R/B (magenta); tint=-50 sube G respecto a R/B (verde)
    assert float(np.mean(magenta.image[disk, 1])) < float(np.mean(magenta.image[disk, 0]))
    assert float(np.mean(green.image[disk, 1])) > float(np.mean(green.image[disk, 0]))


def test_vibrance_boosts_subtle_colors_more_than_saturated_without_coloring_sky() -> None:
    """Vibrance realza más un parche poco saturado que uno ya muy saturado, con cielo negro protegido."""
    size = 96
    img = np.zeros((size, size, 3), dtype=np.float64)
    # Cielo con leve ruido de color cerca de negro
    rng = np.random.default_rng(20261210)
    img[:, :, 0] = np.clip(rng.normal(25.0, 8.0, (size, size)), 0.0, 65535.0)
    img[:, :, 1] = np.clip(rng.normal(20.0, 8.0, (size, size)), 0.0, 65535.0)
    img[:, :, 2] = np.clip(rng.normal(30.0, 8.0, (size, size)), 0.0, 65535.0)

    # Parche 1: azul sutil (baja saturación ~0.10)
    subtle_roi = (slice(24, 48), slice(20, 44))
    img[subtle_roi] = [28000.0, 29000.0, 31500.0]

    # Parche 2: azul ya muy saturado (~0.80)
    vivid_roi = (slice(24, 48), slice(52, 76))
    img[vivid_roi] = [8000.0, 12000.0, 40000.0]

    sky_roi = (slice(2, 16), slice(2, 16))
    res = develop_planetary_image(img, vibrance=70.0, max_value=65535.0)

    def _sat_mean(arr: np.ndarray, roi: tuple[slice, slice]) -> float:
        p = arr[roi]
        cmax = np.max(p, axis=2)
        cmin = np.min(p, axis=2)
        return float(np.mean((cmax - cmin) / np.maximum(cmax, 1e-6)))

    sat_subtle_before = _sat_mean(img, subtle_roi)
    sat_subtle_after = _sat_mean(res.image, subtle_roi)
    sat_vivid_before = _sat_mean(img, vivid_roi)
    sat_vivid_after = _sat_mean(res.image, vivid_roi)

    gain_subtle = sat_subtle_after / sat_subtle_before
    gain_vivid = sat_vivid_after / sat_vivid_before
    assert gain_subtle > 1.35
    assert gain_subtle > gain_vivid * 1.25

    # Cielo negro sin amplificación de ruido cromático
    sky_diff_before = float(np.mean(np.abs(img[sky_roi][:, :, 2] - img[sky_roi][:, :, 1])))
    sky_diff_after = float(np.mean(np.abs(res.image[sky_roi][:, :, 2] - res.image[sky_roi][:, :, 1])))
    assert sky_diff_after <= sky_diff_before + 1.0


def test_selective_saturation_band_isolation_and_provenance(tmp_path: Path) -> None:
    """Subir sat_blue_cyan refuerza un mar azulado sin alterar un parche rojo/ocre ni teñir el cielo."""
    size = 96
    img = np.zeros((size, size, 3), dtype=np.float64)
    # Cielo negro
    sky_roi = (slice(2, 16), slice(2, 16))
    # Mar lunar azulado (~210°)
    blue_roi = (slice(28, 52), slice(18, 42))
    img[blue_roi] = [26000.0, 30000.0, 35000.0]
    # Parche rojo/ocre (~15°)
    ochre_roi = (slice(28, 52), slice(54, 78))
    img[ochre_roi] = [36000.0, 29000.0, 24000.0]

    res = develop_planetary_image(img, sat_blue_cyan=80.0, max_value=65535.0)

    # Mar azulado aumenta claramente su contraste (B - R)
    blue_br_before = float(np.mean(img[blue_roi][:, :, 2] - img[blue_roi][:, :, 0]))
    blue_br_after = float(np.mean(res.image[blue_roi][:, :, 2] - res.image[blue_roi][:, :, 0]))
    assert blue_br_after > blue_br_before * 1.8

    # Parche rojo/ocre permanece prácticamente inalterado (< 1% de variación)
    ochre_diff = float(np.max(np.abs(res.image[ochre_roi] - img[ochre_roi])))
    assert ochre_diff < 5.0

    # Cielo negro intacto en 0.0
    assert float(np.max(res.image[sky_roi])) == 0.0

    # Trazabilidad completa en .provenance.json
    prov_dict = res.to_provenance_dict()
    assert prov_dict["sat_blue_cyan"] == pytest.approx(80.0)
    assert prov_dict["selective_color_applied"] is True
    src_tiff = export_tiff(
        img.astype(np.uint16),
        tmp_path / "selective_src.tiff",
        bit_depth=16,
        input_bit_depth=16,
    )
    prov = ProvenanceRecord.from_input_file(src_tiff)
    prov.add_operation("planetary_develop", "0.2.1", parameters=prov_dict)
    saved = prov.save_json(tmp_path / "selective_src.provenance.json")
    raw_json = saved.read_text(encoding="utf-8")
    assert '"sat_blue_cyan": 80.0' in raw_json
    assert '"selective_color_applied": true' in raw_json


def test_compute_rgb_histogram_bins_counts_and_highlight_clipping() -> None:
    """Verifica bins, suma exacta de píxeles, detección de clipping en altas luces y monocromo."""
    img = np.zeros((100, 100, 3), dtype=np.uint16)
    # 20% de píxeles en tono medio (50%), 5% quemados en 65535 (100%)
    img[0:20, :, :] = 32768
    img[20:25, :, 0] = 65535
    img[20:25, :, 1] = 30000
    img[20:25, :, 2] = 25000

    hist = compute_rgb_histogram(img, bins=256, max_value=65535.0)
    assert hist["is_rgb"] is True
    assert hist["total_pixels"] == 10000
    for key in ("r", "g", "b", "l"):
        assert len(hist[key]) == 256
        assert int(np.sum(hist[key])) == 10000
    assert hist["clipped_high_pct"] == pytest.approx(5.0, abs=0.05)
    assert hist["clipped_low_pct"] == pytest.approx(75.0, abs=0.05)

    # Monocromo 2D
    mono = img[:, :, 1]
    hist_m = compute_rgb_histogram(mono, bins=128, max_value=65535.0)
    assert hist_m["is_rgb"] is False
    assert len(hist_m["l"]) == 128
    assert np.array_equal(hist_m["r"], hist_m["l"])
    assert int(np.sum(hist_m["l"])) == 10000
    assert hist_m["clipped_high_pct"] == pytest.approx(0.0)


def test_develop_preset_json_roundtrip_clamping_and_validation() -> None:
    """Verifica serialización, round-trip, defaults, clamping y rechazo de presets inválidos."""
    original = DevelopParams(
        rgb_align=True,
        max_rgb_shift=10,
        auto_neutralize_color=True,
        detail_strength=1.15,
        fine_scale=1.1,
        medium_scale=0.55,
        denoise_strength=0.35,
        mineral_saturation=3.25,
        black_point=0.03,
        white_point=0.72,
        gamma=1.18,
        highlight_protection=0.40,
        color_gains=(0.95, 1.12, 0.98),
        temperature=18.0,
        tint=-9.0,
        vibrance=35.0,
        sat_red_ochre=22.0,
        sat_yellow=-10.0,
        sat_blue_cyan=45.0,
    )
    payload = develop_params_to_preset_dict(original, name="Luna Mineral Pro")
    assert payload["schema"] == DEVELOP_PRESET_SCHEMA
    assert payload["name"] == "Luna Mineral Pro"
    assert "astra_version" in payload

    restored = develop_params_from_preset_dict(payload)
    assert restored == original

    # Campos desconocidos ignorados, campos ausentes usan defaults, y fuera de rango se acotan
    noisy_payload = {
        "schema": DEVELOP_PRESET_SCHEMA,
        "parameters": {
            "detail_strength": 9.9,
            "temperature": -500.0,
            "sat_blue_cyan": 250.0,
            "black_point": -0.5,
            "white_point": 0.01,
            "unknown_future_field": "ignored",
        },
    }
    clamped = develop_params_from_preset_dict(noisy_payload)
    assert clamped.detail_strength == pytest.approx(2.0)
    assert clamped.temperature == pytest.approx(-100.0)
    assert clamped.sat_blue_cyan == pytest.approx(100.0)
    assert clamped.black_point == pytest.approx(0.0)
    assert clamped.white_point == pytest.approx(0.10)
    assert clamped.gamma == pytest.approx(1.0)  # default

    # Esquema o tipos inválidos -> ValueError descriptivo
    with pytest.raises(ValueError, match="Esquema"):
        develop_params_from_preset_dict({"schema": "otro", "parameters": {}})
    with pytest.raises(ValueError, match="parameters"):
        develop_params_from_preset_dict({"schema": DEVELOP_PRESET_SCHEMA, "parameters": "bad"})
    with pytest.raises(ValueError, match="booleano"):
        develop_params_from_preset_dict(
            {"schema": DEVELOP_PRESET_SCHEMA, "parameters": {"rgb_align": "yes"}}
        )
