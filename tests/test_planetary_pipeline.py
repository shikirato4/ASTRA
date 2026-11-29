"""Pruebas unitarias y de validación científica del pipeline Planetaria/Lunar v0.1."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import tifffile

from astra_core import __version__ as ASTRA_VERSION
from astra_core.io.export import export_fits, export_tiff
from astra_core.io.ser import SER_FILE_ID, SerColorId, SerReader
from astra_core.planetary.align import apply_shift, apply_shift_with_mask, estimate_phase_shift
from astra_core.planetary.quality import evaluate_ser_quality, select_best_frames
from astra_core.planetary.stack import StreamingMeanStacker, run_planetary_pipeline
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
        _encode_fixed_40("ASTRA Validator"),
        _encode_fixed_40("Synthetic Cam"),
        _encode_fixed_40("Synthetic C11"),
        0,
        0,
    )
    dtype = np.dtype(np.uint8) if pixel_depth == 8 else np.dtype("<u2")
    with path.open("wb") as fh:
        fh.write(header)
        for frame in frames:
            fh.write(np.asarray(frame, dtype=dtype).tobytes())
    return path


def _make_synthetic_planet(height: int = 128, width: int = 128) -> np.ndarray:
    """Genera un disco planetario sintético con bandas ecuatoriales y cráter/mancha de alto contraste."""
    yy, xx = np.ogrid[:height, :width]
    cy, cx = height / 2.0, width / 2.0
    radius = 28.0
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    disk = r2 <= radius**2

    # Fondo espacial bajo (~2000 ADU en 16-bit) para poder medir ruido sin recorte en 0
    img = np.full((height, width), 2000.0, dtype=np.float64)

    # Perfil de oscurecimiento al limbo + bandas de alto contraste
    r_norm = np.sqrt(np.clip(r2 / (radius**2), 0.0, 1.0))
    limb = np.sqrt(np.clip(1.0 - r_norm**2, 0.0, 1.0))
    bands = 1.0 + 0.35 * np.sin((yy - cy) * 0.45) + 0.25 * np.cos((xx - cx) * 0.35)
    img[disk] = 10000.0 + 30000.0 * limb[disk] * bands[disk]

    # Mancha de alto contraste (tipo GRS) para anclar correlación de fase inequívoca
    spot = ((yy - (cy + 8.0)) ** 2 + (xx - (cx - 10.0)) ** 2) <= 5.5**2
    img[spot] = 56000.0

    # Borde fino brillante en un pequeño cráter/detalle
    ring_r2 = (yy - (cy - 11.0)) ** 2 + (xx - (cx + 9.0)) ** 2
    img[(ring_r2 >= 3.0**2) & (ring_r2 <= 4.8**2)] = 58000.0
    return img


def _box_blur(image: np.ndarray, passes: int = 6) -> np.ndarray:
    """Desenfoque 2D determinista en NumPy puro para simular mal seeing."""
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


def test_planetary_pipeline_scientific_validation_and_integrity(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261128)
    clean_sharp = _make_synthetic_planet(128, 128)
    clean_blurry = _box_blur(clean_sharp, passes=8)

    # 12 frames: 6 nítidos con desplazamientos conocidos + 6 desenfocados, todos con ruido gaussiano
    known_displacements = [
        (0, 0),
        (5, -4),
        (-6, 7),
        (4, 6),
        (-5, -5),
        (7, 3),
        (2, -2),
        (-3, 4),
        (6, -3),
        (-4, -6),
        (3, 5),
        (-2, 2),
    ]
    sharp_indices = {0, 1, 2, 3, 4, 5}
    blurry_indices = {6, 7, 8, 9, 10, 11}
    noise_sigma = 900.0

    frames_16bit: list[np.ndarray] = []
    for idx, (disp_y, disp_x) in enumerate(known_displacements):
        base = clean_sharp if idx in sharp_indices else clean_blurry
        # Desplazamos la señal limpia preservando fondo ~2000 fuera de borde antes de sumar ruido
        shifted, mask = apply_shift_with_mask(base, disp_y, disp_x)
        shifted[~mask] = 2000.0
        noisy = shifted + rng.normal(0.0, noise_sigma, size=base.shape)
        frames_16bit.append(np.clip(np.rint(noisy), 0, 65535).astype(np.uint16))

    ser_path = _write_ser(tmp_path / "jupiter_synthetic.ser", frames_16bit, pixel_depth=16)
    original_sha256 = compute_sha256(ser_path)

    # 1) Validar ranking de calidad (nítidos estrictamente por encima de desenfocados)
    with SerReader(ser_path) as reader:
        scores = evaluate_ser_quality(reader)
        min_sharp_score = min(s.score for s in scores if s.frame_index in sharp_indices)
        max_blurry_score = max(s.score for s in scores if s.frame_index in blurry_indices)
        assert min_sharp_score > max_blurry_score

        # 2) Validar recuperación de desplazamientos (dy, dx) con precisión <= 1 píxel
        ref_frame = reader.get_frame(0)
        for idx in sharp_indices:
            disp_y, disp_x = known_displacements[idx]
            est = estimate_phase_shift(ref_frame, reader.get_frame(idx))
            # El desplazamiento correctivo debe ser (-disp_y, -disp_x) con tolerancia +-1 px
            assert abs(est.dy - (-disp_y)) <= 1
            assert abs(est.dx - (-disp_x)) <= 1

    # 3) Ejecutar pipeline completo seleccionando el mejor 50% (los 6 frames nítidos)
    tiff_out = tmp_path / "outputs" / "jupiter_stack.tiff"
    result = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=tiff_out,
        keep_percent=50.0,
        output_format="tiff",
    )

    assert set(result.selection.selected_indices) == sharp_indices
    assert set(result.selection.discarded_indices) == blurry_indices
    assert result.selection.reference_index in sharp_indices

    # Verificar reducción medible de ruido en una región de fondo común (cobertura completa)
    bg_slice = (slice(10, 26), slice(10, 26))
    single_frame_bg_std = float(np.std(frames_16bit[result.selection.reference_index][bg_slice].astype(np.float64)))
    stacked_bg_std = float(np.std(result.stacked_image[bg_slice]))
    # Con 6 frames independientes, el ruido teórico baja ~1/sqrt(6) (~0.41x); exigimos < 0.65x
    assert stacked_bg_std < single_frame_bg_std * 0.65

    # Verificar mapa de cobertura: zona central tiene los 6 frames; esquinas desplazadas tienen menos
    assert int(result.coverage_map[64, 64]) == 6
    assert int(np.min(result.coverage_map)) < 6

    # Verificar exportación TIFF y reproducibilidad del JSON de procedencia
    assert result.output_path == tiff_out
    assert tiff_out.exists()
    loaded_tiff = tifffile.imread(tiff_out)
    assert loaded_tiff.dtype == np.uint16
    assert loaded_tiff.shape == (128, 128)

    assert result.provenance_path.exists()
    prov_data = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert prov_data["astra_version"] == ASTRA_VERSION
    assert prov_data["input"]["sha256"] == original_sha256
    assert len(prov_data["operations"]) == 5
    ops_by_algo = {op["algorithm"]: op for op in prov_data["operations"]}
    assert "ser_stream_decode" in ops_by_algo
    quality_op = next(op for op in prov_data["operations"] if op["algorithm"].startswith("planetary_quality_"))
    assert quality_op["metrics"]["selected_count"] == 6
    assert quality_op["metrics"]["discarded_count"] == 6

    # Integridad absoluta: el archivo .SER original no cambió ni un solo bit
    assert compute_sha256(ser_path) == original_sha256


def test_rgb_pipeline_and_fits_export(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    base_gray = _make_synthetic_planet(64, 64)
    rgb_base = np.stack(
        [
            base_gray / 257.0,
            np.clip(base_gray * 0.85 / 257.0, 0, 255),
            np.clip(base_gray * 0.65 / 257.0, 0, 255),
        ],
        axis=-1,
    )
    frames = []
    for dy, dx in [(0, 0), (2, -3), (-2, 2), (1, 1)]:
        shifted, mask = apply_shift_with_mask(rgb_base, dy, dx)
        shifted[~mask] = 8.0
        noisy = np.clip(np.rint(shifted + rng.normal(0.0, 4.0, size=rgb_base.shape)), 0, 255).astype(np.uint8)
        frames.append(noisy)

    ser_path = _write_ser(
        tmp_path / "saturn_rgb.ser",
        frames,
        color_id=SerColorId.RGB,
        pixel_depth=8,
    )
    fits_out = tmp_path / "saturn_stack.fits"
    result = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=fits_out,
        keep_percent=75.0,
        output_format="fits",
    )

    assert result.stacked_image.shape == (64, 64, 3)
    assert result.output_path == fits_out
    assert fits_out.exists()

    from astropy.io import fits

    with fits.open(fits_out) as hdul:
        hdr = hdul[0].header
        assert hdr["ASTRAVER"] == ASTRA_VERSION
        assert hdr["KEEPPCT"] == 75.0
        assert hdr["SRCSHA1"] + hdr["SRCSHA2"] == result.provenance.input_sha256
        assert hdul[0].data.shape == (3, 64, 64)
        assert hdul[0].data.dtype.kind == "f"


def test_edge_cases_and_safety_guards(tmp_path: Path) -> None:
    # keep_percent fuera de rango
    with pytest.raises(ValueError):
        select_best_frames([], keep_percent=20.0)

    ser_path = _write_ser(
        tmp_path / "tiny.ser",
        [np.full((16, 16), 100, dtype=np.uint8)],
        pixel_depth=8,
    )
    with SerReader(ser_path) as reader:
        scores = evaluate_ser_quality(reader, method="laplacian_variance")
        with pytest.raises(ValueError):
            select_best_frames(scores, keep_percent=0.0)
        with pytest.raises(ValueError):
            select_best_frames(scores, keep_percent=101.0)

    # Bloqueo explícito de sobrescritura del archivo original
    with pytest.raises(ValueError):
        run_planetary_pipeline(ser_path, ser_path, keep_percent=100.0)
    with pytest.raises(ValueError):
        export_tiff(np.zeros((8, 8), dtype=np.uint16), ser_path, source_path=ser_path)
    with pytest.raises(ValueError):
        export_fits(np.zeros((8, 8), dtype=np.float32), ser_path, source_path=ser_path)

    # Traslación limpia sin wrap-around circular
    arr = np.arange(16, dtype=np.uint8).reshape(4, 4) + 1
    shifted = apply_shift(arr, dy=2, dx=1)
    assert np.all(shifted[:2, :] == 0)
    assert np.all(shifted[:, :1] == 0)
    assert shifted[2, 1] == arr[0, 0]

    # Stacker normaliza correctamente bordes con cobertura desigual
    stacker = StreamingMeanStacker((4, 4))
    stacker.add_frame(np.full((4, 4), 10.0), valid_mask=np.ones((4, 4), dtype=bool))
    partial_mask = np.zeros((4, 4), dtype=bool)
    partial_mask[:2, :2] = True
    stacker.add_frame(np.full((4, 4), 30.0), valid_mask=partial_mask)
    stacked, cov = stacker.finalize()
    assert stacked[0, 0] == pytest.approx(20.0)
    assert stacked[3, 3] == pytest.approx(10.0)
    assert cov[0, 0] == 2
    assert cov[3, 3] == 1


def test_pipp_16bit_bgr_pipeline_converts_to_rgb_and_logs_provenance(tmp_path: Path) -> None:
    """Valida extremo a extremo un .SER 16-bit BGR con bandera LittleEndian invertida estilo PIPP."""
    base = _make_synthetic_planet(64, 64)
    # Canales bien diferenciados en RGB: R alto (~50000), G medio (~20000), B bajo (~5000)
    r_ch = np.clip(base * 0.90, 0, 65535)
    g_ch = np.clip(base * 0.40, 0, 65535)
    b_ch = np.clip(base * 0.12, 0, 65535)
    # En disco el .SER es BGR: canal 0 = B, canal 1 = G, canal 2 = R
    bgr_frame = np.stack([b_ch, g_ch, r_ch], axis=-1).astype(np.uint16)

    ser_path = tmp_path / "pipp_16bit_bgr.ser"
    header = _HEADER_STRUCT.pack(
        SER_FILE_ID.encode("ascii"),
        1,
        int(SerColorId.BGR),
        0,  # LittleEndian=0 invertido (datos reales son <u2)
        64,
        64,
        16,
        4,
        _encode_fixed_40("PIPP"),
        _encode_fixed_40("DSLR"),
        _encode_fixed_40("Refractor"),
        0,
        0,
    )
    frame_bytes = bgr_frame.astype(np.dtype("<u2")).tobytes()
    ser_path.write_bytes(header + frame_bytes * 4)
    original_sha256 = compute_sha256(ser_path)

    tiff_out = tmp_path / "pipp_bgr_stack.tiff"
    result = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=tiff_out,
        keep_percent=50.0,
        output_format="tiff",
        endian_mode="auto",
    )

    assert result.effective_endianness == "little"
    assert result.endianness_warning is not None
    assert result.channel_order_converted == "BGR->RGB"

    # La imagen exportada a TIFF debe estar en orden RGB real (R > G > B en el disco planetario)
    loaded = tifffile.imread(tiff_out)
    assert loaded.shape == (64, 64, 3)
    assert loaded.dtype == np.uint16
    center_r = float(loaded[32, 32, 0])
    center_g = float(loaded[32, 32, 1])
    center_b = float(loaded[32, 32, 2])
    assert center_r > center_g > center_b
    assert center_r == pytest.approx(float(r_ch[32, 32]), abs=2.0)
    assert center_b == pytest.approx(float(b_ch[32, 32]), abs=2.0)

    # Verificar FITS también sale en RGB (3, H, W)
    fits_out = tmp_path / "pipp_bgr_stack_fits.fits"
    fits_result = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=fits_out,
        keep_percent=50.0,
        output_format="fits",
        endian_mode="auto",
    )
    from astropy.io import fits

    with fits.open(fits_out) as hdul:
        assert hdul[0].header["CHORDER"] == "RGB"
        fits_cube = hdul[0].data
        assert fits_cube.shape == (3, 64, 64)
        assert float(fits_cube[0, 32, 32]) > float(fits_cube[1, 32, 32]) > float(fits_cube[2, 32, 32])

    # Verificar trazabilidad completa en .provenance.json
    prov = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert prov["input"]["metadata"]["little_endian"] is False
    assert prov["input"]["metadata"]["endian_mode"] == "auto"
    assert prov["input"]["metadata"]["effective_endianness"] == "little"
    assert prov["input"]["metadata"]["endianness_overridden"] is True

    ops = {op["algorithm"]: op for op in prov["operations"]}
    decode_op = ops["ser_stream_decode"]
    assert decode_op["parameters"]["header_little_endian_flag"] is False
    assert decode_op["parameters"]["effective_endianness"] == "little"
    assert len(decode_op["warnings"]) == 1
    assert ops["planetary_stack_streaming_mean_float64"]["parameters"]["channel_order_converted"] == "BGR->RGB"
    assert ops["export_tiff"]["parameters"]["channel_order_converted"] == "BGR->RGB"

    # El .SER original permanece intacto
    assert compute_sha256(ser_path) == original_sha256
    assert fits_result.provenance_path.exists()


@pytest.mark.parametrize("method", ["sobel_gradient_energy", "laplacian_variance"])
def test_quality_parallel_matches_sequential_deterministically(
    tmp_path: Path,
    method: str,
) -> None:
    """Verifica que evaluate_ser_quality con max_workers=4 iguala a max_workers=1."""
    rng = np.random.default_rng(77)
    base = _make_synthetic_planet(64, 64)
    frames = [
        np.clip(
            np.rint(_box_blur(base, passes=i % 4) + rng.normal(0.0, 400.0, size=base.shape)),
            0,
            65535,
        ).astype(np.uint16)
        for i in range(10)
    ]
    ser_path = _write_ser(tmp_path / f"parallel_{method}.ser", frames, pixel_depth=16)

    with SerReader(ser_path) as reader:
        seq_scores = evaluate_ser_quality(reader, method=method, max_workers=1)
        par_scores = evaluate_ser_quality(reader, method=method, max_workers=4)

    assert [s.frame_index for s in par_scores] == [s.frame_index for s in seq_scores]
    for seq, par in zip(seq_scores, par_scores, strict=True):
        assert par.score == pytest.approx(seq.score, rel=1e-6)

    seq_sel = select_best_frames(seq_scores, keep_percent=40.0)
    par_sel = select_best_frames(par_scores, keep_percent=40.0)
    assert par_sel.reference_index == seq_sel.reference_index
    assert par_sel.selected_indices == seq_sel.selected_indices


