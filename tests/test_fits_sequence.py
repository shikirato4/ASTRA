"""Pruebas unitarias sintéticas para ``astra_core.io.fits_sequence``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from astra_core.io.fits_sequence import (
    FITS_BLOCK_SIZE,
    FitsHeaderError,
    iter_fits_frames,
    normalize_filter_name,
    read_fits_frame,
    read_fits_header,
    scan_fits_directory,
)


def _format_fits_card(keyword: str, value: object) -> bytes:
    key = f"{keyword:<8s}"[:8]
    if isinstance(value, bool):
        val_str = f"{'T' if value else 'F':>20s}"
    elif isinstance(value, int):
        val_str = f"{value:>20d}"
    elif isinstance(value, float):
        val_str = f"{value:>20.6f}"
    else:
        escaped = str(value).replace("'", "''")
        val_str = f"'{escaped}'"
    card = f"{key}= {val_str}"
    return card.ljust(80)[:80].encode("ascii")


def _write_synthetic_fits(
    path: Path,
    data: np.ndarray,
    *,
    bzero: float | None = None,
    bscale: float | None = None,
    extra_cards: dict[str, object] | None = None,
) -> Path:
    """Escribe un archivo FITS sintético estándar (2880-byte blocks) sin depender de astropy."""
    cards: list[bytes] = [_format_fits_card("SIMPLE", True)]

    if data.dtype == np.uint16:
        bitpix = 16
        effective_bzero = 32768.0 if bzero is None else bzero
        stored = np.bitwise_xor(data, np.uint16(0x8000)).view(np.int16).astype(">i2")
    elif data.dtype == np.float32:
        bitpix = -32
        effective_bzero = bzero
        stored = data.astype(">f4")
    else:
        raise ValueError(f"Unsupported synthetic dtype: {data.dtype}")

    cards.append(_format_fits_card("BITPIX", bitpix))
    cards.append(_format_fits_card("NAXIS", data.ndim))
    for axis_idx, dim in enumerate(reversed(data.shape), start=1):
        cards.append(_format_fits_card(f"NAXIS{axis_idx}", int(dim)))
    if effective_bzero is not None:
        cards.append(_format_fits_card("BZERO", int(effective_bzero) if effective_bzero.is_integer() else effective_bzero))
    if bscale is not None:
        cards.append(_format_fits_card("BSCALE", bscale))
    if extra_cards:
        for key, val in extra_cards.items():
            cards.append(_format_fits_card(key, val))
    cards.append(b"END".ljust(80))

    header_bytes = b"".join(cards)
    header_rem = len(header_bytes) % FITS_BLOCK_SIZE
    if header_rem:
        header_bytes += b" " * (FITS_BLOCK_SIZE - header_rem)

    payload_bytes = stored.tobytes()
    payload_rem = len(payload_bytes) % FITS_BLOCK_SIZE
    if payload_rem:
        payload_bytes += b"\x00" * (FITS_BLOCK_SIZE - payload_rem)

    path.write_bytes(header_bytes + payload_bytes)
    return path


def test_normalize_filter_aliases() -> None:
    assert normalize_filter_name("IR") == "NIR"
    assert normalize_filter_name("nir") == "NIR"
    assert normalize_filter_name("R") == "Red"
    assert normalize_filter_name("Red") == "Red"
    assert normalize_filter_name("g") == "Green"
    assert normalize_filter_name("Green") == "Green"
    assert normalize_filter_name("B") == "Blue"
    assert normalize_filter_name("Lum") == "Lum"
    assert normalize_filter_name("Ha") == "Ha"
    assert normalize_filter_name(None) == "Unknown"


def test_read_unsigned_uint16_bzero_32768_and_pedestal_preservation(tmp_path: Path) -> None:
    arr = np.array(
        [
            [0, 1024, 32767, 32768],
            [1028, 2272, 44832, 65535],
        ],
        dtype=np.uint16,
    )
    fits_path = _write_synthetic_fits(
        tmp_path / "sample.fits",
        arr,
        extra_cards={
            "FILTER": "Green",
            "EXPTIME": 0.05,
            "DATE-OBS": "2025-09-14T08:12:57.030",
            "ROWORDER": "TOP-DOWN",
            "GAIN": 100,
            "OFFSET": 256,
            "INSTRUME": "SIM533M",
            "OBJECT": "Moon",
        },
    )
    original_bytes = fits_path.read_bytes()

    hdr = read_fits_header(fits_path)
    assert hdr.shape == (2, 4)
    assert hdr.bitpix == 16
    assert hdr.bzero == 32768.0
    assert hdr.bscale == 1.0
    assert hdr.is_unsigned_16bit is True
    assert hdr.row_order == "TOP-DOWN"
    assert hdr.filter_name == "Green"
    assert hdr.offset == 256.0
    assert hdr.gain == 100.0
    assert hdr.exptime == pytest.approx(0.05)

    out_native = read_fits_frame(hdr, dtype="native")
    assert out_native.dtype == np.uint16
    np.testing.assert_array_equal(out_native, arr)

    out_f32 = read_fits_frame(hdr, dtype="float32")
    assert out_f32.dtype == np.float32
    np.testing.assert_allclose(out_f32, arr.astype(np.float32), atol=0.0)

    # Integridad: archivo original intacto
    assert fits_path.read_bytes() == original_bytes


def test_scan_groups_sorts_by_date_obs_and_detects_inconsistencies(tmp_path: Path) -> None:
    base = np.full((16, 16), 1024, dtype=np.uint16)
    _write_synthetic_fits(
        tmp_path / "f_b.fits",
        base,
        extra_cards={"FILTER": "IR", "DATE-OBS": "2025-09-14T08:13:01.000", "EXPTIME": 0.05, "GAIN": 100, "ROWORDER": "TOP-DOWN"},
    )
    _write_synthetic_fits(
        tmp_path / "f_a.fits",
        base + 100,
        extra_cards={"FILTER": "NIR", "DATE-OBS": "2025-09-14T08:12:57.000", "EXPTIME": 0.05, "GAIN": 100, "ROWORDER": "TOP-DOWN"},
    )
    _write_synthetic_fits(
        tmp_path / "g_1.fits",
        base,
        extra_cards={"FILTER": "G", "DATE-OBS": "2025-09-14T08:14:00.000", "EXPTIME": 0.05, "GAIN": 100, "OFFSET": 256, "ROWORDER": "TOP-DOWN"},
    )
    _write_synthetic_fits(
        tmp_path / "g_2.fits",
        np.full((12, 12), 1024, dtype=np.uint16),
        extra_cards={"FILTER": "Green", "DATE-OBS": "2025-09-14T08:14:02.000", "EXPTIME": 0.10, "GAIN": 120, "OFFSET": 128, "ROWORDER": "BOTTOM-UP"},
    )
    # Archivo no-FITS ignorado
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    scan = scan_fits_directory(tmp_path)
    assert scan.total_files == 4
    assert scan.filter_names == ("Green", "NIR")

    nir = scan.groups["NIR"]
    assert nir.count == 2
    assert nir.is_consistent is True
    assert [h.path.name for h in nir.frames] == ["f_a.fits", "f_b.fits"]

    # Iterador en streaming reproduce exactamente cada frame
    streamed = list(iter_fits_frames(nir, dtype="uint16"))
    assert len(streamed) == 2
    assert int(streamed[0][1][0, 0]) == 1124
    assert int(streamed[1][1][0, 0]) == 1024

    green = scan.groups["Green"]
    assert green.count == 2
    assert green.is_consistent is False
    joined_warnings = " ".join(green.warnings)
    assert "resolución" in joined_warnings
    assert "EXPTIME" in joined_warnings
    assert "GAIN" in joined_warnings
    assert "OFFSET" in joined_warnings
    assert "ROWORDER" in joined_warnings


def test_invalid_fits_raises_header_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.fits"
    bad.write_bytes(b"NOT_A_FITS_FILE" * 300)
    with pytest.raises(FitsHeaderError):
        read_fits_header(bad)


def test_compressed_fits_and_unsupported_bitpix_raise_clear_error(tmp_path: Path) -> None:
    # 1. Extensión .fits.fz
    fz_path = tmp_path / "tile_compressed.fits.fz"
    fz_path.write_bytes(b" " * FITS_BLOCK_SIZE)
    with pytest.raises(FitsHeaderError, match="comprimido|CompImageHDU"):
        read_fits_header(fz_path)

    # 2. CompImageHDU (PrimaryHDU vacío + extensión BINTABLE con ZIMAGE=T)
    primary = (
        _format_fits_card("SIMPLE", True)
        + _format_fits_card("BITPIX", 16)
        + _format_fits_card("NAXIS", 0)
        + _format_fits_card("EXTEND", True)
        + b"END".ljust(80)
    ).ljust(FITS_BLOCK_SIZE, b" ")
    ext = (
        _format_fits_card("XTENSION", "BINTABLE")
        + _format_fits_card("BITPIX", 8)
        + _format_fits_card("NAXIS", 2)
        + _format_fits_card("NAXIS1", 8)
        + _format_fits_card("NAXIS2", 1)
        + _format_fits_card("ZIMAGE", True)
        + b"END".ljust(80)
    ).ljust(FITS_BLOCK_SIZE, b" ")
    comp_path = tmp_path / "comp_image.fits"
    comp_path.write_bytes(primary + ext)
    with pytest.raises(FitsHeaderError, match="ZIMAGE"):
        read_fits_header(comp_path)

    # 3. BITPIX no soportado (ej. 24)
    bad_bp = (
        _format_fits_card("SIMPLE", True)
        + _format_fits_card("BITPIX", 24)
        + _format_fits_card("NAXIS", 2)
        + _format_fits_card("NAXIS1", 4)
        + _format_fits_card("NAXIS2", 4)
        + b"END".ljust(80)
    ).ljust(FITS_BLOCK_SIZE, b" ")
    bad_bp_path = tmp_path / "bad_bitpix.fits"
    bad_bp_path.write_bytes(bad_bp)
    with pytest.raises(FitsHeaderError, match="BITPIX"):
        read_fits_header(bad_bp_path)
