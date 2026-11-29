"""Pruebas unitarias para el lector `.SER` en streaming (`astra_core.io.ser`)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from astra_core.io.ser import (
    SER_FILE_ID,
    SER_HEADER_SIZE,
    SerColorId,
    SerFormatError,
    SerReader,
    SerTruncatedError,
    ser_ticks_to_datetime,
)
from astra_core.provenance.record import compute_sha256

_HEADER_STRUCT = struct.Struct("<14siiiiiii40s40s40sqq")
_TS_STRUCT = struct.Struct("<q")

# 2026-11-28T12:00:00Z en ticks .NET (100 ns desde 0001-01-01)
SAMPLE_UTC_TICKS = 639315216000000000


def _encode_fixed_40(text: str) -> bytes:
    raw = text.encode("latin-1")[:40]
    return raw.ljust(40, b"\x00")


def write_synthetic_ser(
    path: Path,
    frames: list[np.ndarray],
    *,
    color_id: SerColorId = SerColorId.MONO,
    pixel_depth: int = 8,
    little_endian: bool = True,
    lu_id: int = 42,
    observer: str = "ASTRA Observer",
    instrument: str = "ASI678MC",
    telescope: str = "C8 EdgeHD",
    date_time: int = SAMPLE_UTC_TICKS,
    date_time_utc: int = SAMPLE_UTC_TICKS,
    timestamps: list[int] | None = None,
    file_id: bytes = SER_FILE_ID.encode("ascii"),
) -> Path:
    """Genera un archivo `.SER` sintético válido según la especificación oficial."""
    assert frames, "Se requiere al menos un frame para construir un SER sintético."
    first = frames[0]
    height, width = first.shape[:2]

    header_bytes = _HEADER_STRUCT.pack(
        file_id,
        lu_id,
        int(color_id),
        1 if little_endian else 0,
        width,
        height,
        pixel_depth,
        len(frames),
        _encode_fixed_40(observer),
        _encode_fixed_40(instrument),
        _encode_fixed_40(telescope),
        date_time,
        date_time_utc,
    )
    assert len(header_bytes) == SER_HEADER_SIZE

    if pixel_depth == 8:
        dtype = np.dtype(np.uint8)
    elif pixel_depth == 16:
        dtype = np.dtype("<u2" if little_endian else ">u2")
    else:
        raise ValueError(f"Profundidad no soportada en helper: {pixel_depth}")

    with path.open("wb") as fh:
        fh.write(header_bytes)
        for frame in frames:
            fh.write(np.asarray(frame, dtype=dtype).tobytes())
        if timestamps is not None:
            for ts in timestamps:
                fh.write(_TS_STRUCT.pack(ts))

    return path


def test_read_8bit_mono_ser_header_random_and_streaming(tmp_path: Path) -> None:
    frames = [
        np.arange(24, dtype=np.uint8).reshape(4, 6) + i * 10
        for i in range(5)
    ]
    ser_path = write_synthetic_ser(
        tmp_path / "jupiter_8bit.ser",
        frames,
        color_id=SerColorId.MONO,
        pixel_depth=8,
    )
    hash_before = compute_sha256(ser_path)

    with SerReader(ser_path) as reader:
        hdr = reader.header
        assert hdr.file_id == SER_FILE_ID
        assert hdr.lu_id == 42
        assert hdr.color_id is SerColorId.MONO
        assert hdr.little_endian is True
        assert hdr.image_width == 6
        assert hdr.image_height == 4
        assert hdr.pixel_depth_per_plane == 8
        assert hdr.frame_count == 5
        assert hdr.observer == "ASTRA Observer"
        assert hdr.instrument == "ASI678MC"
        assert hdr.telescope == "C8 EdgeHD"
        assert hdr.date_time == SAMPLE_UTC_TICKS
        assert hdr.date_time_utc == SAMPLE_UTC_TICKS
        assert hdr.has_timestamps is False
        assert hdr.frame_shape == (4, 6)
        assert len(reader) == 5

        # Acceso aleatorio y reproducibilidad
        np.testing.assert_array_equal(reader.get_frame(3), frames[3])
        np.testing.assert_array_equal(reader.get_frame(0), frames[0])
        np.testing.assert_array_equal(reader.get_frame(3), frames[3])
        assert reader.get_frame_timestamp(0) is None

        # Lectura en streaming
        streamed = list(reader.iter_frames())
        assert len(streamed) == len(frames)
        for actual, expected in zip(streamed, frames, strict=True):
            assert actual.dtype == np.uint8
            assert actual.shape == (4, 6)
            np.testing.assert_array_equal(actual, expected)

    # Integridad: el archivo original permanece intacto
    assert compute_sha256(ser_path) == hash_before


@pytest.mark.parametrize("little_endian", [True, False])
def test_read_16bit_mono_endianness(tmp_path: Path, little_endian: bool) -> None:
    frames = [
        np.array([[0, 255, 256, 4096], [10000, 32768, 60000, 65535]], dtype=np.uint16),
        np.array([[1, 2, 3, 4], [500, 600, 700, 800]], dtype=np.uint16),
    ]
    ser_path = write_synthetic_ser(
        tmp_path / f"moon_16bit_le_{little_endian}.ser",
        frames,
        color_id=SerColorId.MONO,
        pixel_depth=16,
        little_endian=little_endian,
    )

    with SerReader(ser_path) as reader:
        assert reader.header.little_endian is little_endian
        assert reader.header.pixel_depth_per_plane == 16
        for idx, expected in enumerate(frames):
            actual = reader.get_frame(idx)
            assert actual.dtype == np.uint16
            assert actual.shape == (2, 4)
            np.testing.assert_array_equal(actual, expected)


def test_read_rgb_and_bayer_with_timestamps(tmp_path: Path) -> None:
    rgb_frames = [
        np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3) + i
        for i in range(3)
    ]
    timestamps = [SAMPLE_UTC_TICKS + i * 100_000 for i in range(3)]
    rgb_path = write_synthetic_ser(
        tmp_path / "saturn_rgb.ser",
        rgb_frames,
        color_id=SerColorId.RGB,
        pixel_depth=8,
        timestamps=timestamps,
    )

    with SerReader(rgb_path) as reader:
        assert reader.header.color_id is SerColorId.RGB
        assert reader.header.frame_shape == (3, 4, 3)
        assert reader.header.has_timestamps is True
        for idx, expected in enumerate(rgb_frames):
            np.testing.assert_array_equal(reader.get_frame(idx), expected)
            assert reader.get_frame_timestamp(idx) == timestamps[idx]

        dt = ser_ticks_to_datetime(timestamps[0])
        assert dt is not None
        assert dt.year == 2026
        assert dt.tzinfo is not None

    bayer_frame = [np.zeros((4, 4), dtype=np.uint8)]
    bayer_path = write_synthetic_ser(
        tmp_path / "mars_bayer.ser",
        bayer_frame,
        color_id=SerColorId.BAYER_RGGB,
        pixel_depth=8,
    )
    with SerReader(bayer_path) as reader:
        assert reader.header.color_id is SerColorId.BAYER_RGGB
        assert reader.header.frame_shape == (4, 4)
        assert reader.get_frame(0).shape == (4, 4)


def test_invalid_and_truncated_ser_files_raise_clear_errors(tmp_path: Path) -> None:
    # Archivo menor a 178 bytes
    short_file = tmp_path / "short.ser"
    short_file.write_bytes(b"LUCAM-RECORDER" + b"\x00" * 10)
    with pytest.raises(SerTruncatedError):
        SerReader(short_file)

    # FileID inválido
    bad_id = write_synthetic_ser(
        tmp_path / "bad_id.ser",
        [np.zeros((2, 2), dtype=np.uint8)],
        file_id=b"NOT-A-SER-FILE",
    )
    with pytest.raises(SerFormatError):
        SerReader(bad_id)

    # Archivo truncado a mitad de frames
    valid_path = write_synthetic_ser(
        tmp_path / "truncated_frames.ser",
        [np.zeros((4, 4), dtype=np.uint8) for _ in range(3)],
    )
    raw = valid_path.read_bytes()
    valid_path.write_bytes(raw[:-5])
    with pytest.raises(SerTruncatedError):
        SerReader(valid_path)

    # Bloque de timestamps truncado
    ts_path = write_synthetic_ser(
        tmp_path / "truncated_ts.ser",
        [np.zeros((4, 4), dtype=np.uint8) for _ in range(3)],
        timestamps=[SAMPLE_UTC_TICKS, SAMPLE_UTC_TICKS + 1, SAMPLE_UTC_TICKS + 2],
    )
    ts_raw = ts_path.read_bytes()
    ts_path.write_bytes(ts_raw[:-4])
    with pytest.raises(SerTruncatedError):
        SerReader(ts_path)


def test_out_of_range_and_closed_reader_errors(tmp_path: Path) -> None:
    ser_path = write_synthetic_ser(
        tmp_path / "bounds.ser",
        [np.zeros((2, 2), dtype=np.uint8)],
    )
    reader = SerReader(ser_path)
    with pytest.raises(IndexError):
        reader.get_frame(1)
    with pytest.raises(IndexError):
        reader.get_frame(-1)
    reader.close()
    with pytest.raises(ValueError):
        reader.get_frame(0)


def test_pipp_inverted_16bit_endianness_auto_detection_and_override(tmp_path: Path) -> None:
    """Simula un .SER 16-bit estilo PIPP: datos suaves <u2 marcados con LittleEndian=0."""
    yy, xx = np.mgrid[0:48, 0:64]
    smooth_frame = (4000 + yy * 45 + xx * 30).astype(np.uint16)
    ser_path = tmp_path / "pipp_inverted_16bit.ser"

    # Escribir cabecera declarando LittleEndian=0 (big-endian), pero bytes reales en little-endian (<u2)
    header_bytes = _HEADER_STRUCT.pack(
        SER_FILE_ID.encode("ascii"),
        7,
        int(SerColorId.MONO),
        0,  # LittleEndian=0 (bandera invertida típica de PIPP)
        64,
        48,
        16,
        2,
        _encode_fixed_40("PIPP Tester"),
        _encode_fixed_40("ASI Camera"),
        _encode_fixed_40("SCT 8"),
        SAMPLE_UTC_TICKS,
        SAMPLE_UTC_TICKS,
    )
    payload_le = smooth_frame.astype(np.dtype("<u2")).tobytes()
    ser_path.write_bytes(header_bytes + payload_le + payload_le)
    hash_before = compute_sha256(ser_path)

    # Modo auto: detecta inversión, recupera el frame exacto y emite advertencia
    with SerReader(ser_path, endian_mode="auto") as reader:
        assert reader.header.little_endian is False
        assert reader.header_endianness == "big"
        assert reader.effective_endianness == "little"
        assert reader.endianness_overridden is True
        assert reader.endianness_warning is not None
        assert "PIPP" in reader.endianness_warning
        recovered = reader.get_frame(0)
        np.testing.assert_array_equal(recovered, smooth_frame)

    # Modo header: respeta literalmente la cabecera (devuelve bytes invertidos sin advertencia)
    with SerReader(ser_path, endian_mode="header") as reader:
        assert reader.effective_endianness == "big"
        assert reader.endianness_overridden is False
        assert reader.endianness_warning is None
        swapped = reader.get_frame(0)
        np.testing.assert_array_equal(swapped, smooth_frame.byteswap())

    # Modos manuales explícitos
    with SerReader(ser_path, endian_mode="little") as reader:
        assert reader.effective_endianness == "little"
        assert reader.endianness_overridden is True
        np.testing.assert_array_equal(reader.get_frame(0), smooth_frame)

    with SerReader(ser_path, endian_mode="big") as reader:
        assert reader.effective_endianness == "big"
        assert reader.endianness_overridden is False
        np.testing.assert_array_equal(reader.get_frame(0), smooth_frame.byteswap())

    with pytest.raises(ValueError):
        SerReader(ser_path, endian_mode="invalid")  # type: ignore[arg-type]

    # El archivo original jamás se modifica
    assert compute_sha256(ser_path) == hash_before

