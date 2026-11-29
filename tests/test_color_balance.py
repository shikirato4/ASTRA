"""Pruebas unitarias para balance de canales RGB y recomendación de tamaño de AP."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import tifffile

from astra_core.io.ser import SER_FILE_ID, SerColorId
from astra_core.planetary.color import apply_color_balance
from astra_core.planetary.multipoint import recommend_ap_size
from astra_core.planetary.stack import run_planetary_pipeline
from astra_core.provenance.record import compute_sha256

_HEADER_STRUCT = struct.Struct("<14siiiiiii40s40s40sqq")


def _write_rgb16_ser(path: Path, frames: list[np.ndarray]) -> Path:
    height, width = frames[0].shape[:2]
    header = _HEADER_STRUCT.pack(
        SER_FILE_ID.encode("ascii"),
        1,
        int(SerColorId.RGB),
        1,
        width,
        height,
        16,
        len(frames),
        b"ASTRA CB".ljust(40, b"\x00"),
        b"Synthetic RGB".ljust(40, b"\x00"),
        b"Refractor".ljust(40, b"\x00"),
        0,
        0,
    )
    with path.open("wb") as fh:
        fh.write(header)
        for frame in frames:
            fh.write(np.asarray(frame, dtype=np.dtype("<u2")).tobytes())
    return path


def _make_magenta_biased_disk(size: int = 96) -> np.ndarray:
    """Crea un disco 16-bit RGB con fuerte sesgo magenta (R y B mucho mayores que G)."""
    yy, xx = np.mgrid[0:size, 0:size]
    r2 = (yy - size / 2.0) ** 2 + (xx - size / 2.0) ** 2
    disk = r2 <= (size * 0.28) ** 2

    img = np.full((size, size, 3), 1500.0, dtype=np.float64)
    # Disco magenta fuerte: R=36000, G=18000, B=34000
    img[disk, 0] = 36000.0
    img[disk, 1] = 18000.0
    img[disk, 2] = 34000.0
    return img.astype(np.uint16)


def test_color_balance_none_auto_neutral_and_manual_in_pipeline(tmp_path: Path) -> None:
    frame = _make_magenta_biased_disk(96)
    ser_path = _write_rgb16_ser(tmp_path / "magenta_moon.ser", [frame, frame, frame, frame])
    original_sha256 = compute_sha256(ser_path)

    # 1) Modo "none" deja los canales intactos
    res_none = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=tmp_path / "out_none.tiff",
        keep_percent=100.0,
        color_balance="none",
    )
    assert res_none.color_balance is not None
    assert res_none.color_balance.applied is False
    assert res_none.color_balance.gains == (1.0, 1.0, 1.0)
    raw_loaded = tifffile.imread(res_none.output_path)
    assert float(raw_loaded[48, 48, 0]) == pytest.approx(36000.0, abs=2.0)
    assert float(raw_loaded[48, 48, 1]) == pytest.approx(18000.0, abs=2.0)
    assert float(raw_loaded[48, 48, 2]) == pytest.approx(34000.0, abs=2.0)

    # 2) Modo "auto_neutral" corrige el sesgo magenta a un disco neutro y registra ganancias
    res_auto = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=tmp_path / "out_auto.tiff",
        keep_percent=100.0,
        color_balance="auto_neutral",
    )
    assert res_auto.color_balance is not None
    assert res_auto.color_balance.applied is True
    cb = res_auto.color_balance
    assert cb.gain_g > cb.gain_r
    assert cb.gain_g > cb.gain_b

    bal_loaded = tifffile.imread(res_auto.output_path)
    center_r, center_g, center_b = (
        float(bal_loaded[48, 48, 0]),
        float(bal_loaded[48, 48, 1]),
        float(bal_loaded[48, 48, 2]),
    )
    assert center_r == pytest.approx(center_g, rel=0.02)
    assert center_b == pytest.approx(center_g, rel=0.02)

    prov = json.loads(res_auto.provenance_path.read_text(encoding="utf-8"))
    ops = {op["algorithm"]: op for op in prov["operations"]}
    assert "planetary_color_balance" in ops
    cb_op = ops["planetary_color_balance"]
    assert cb_op["parameters"]["color_balance_mode"] == "auto_neutral"
    assert cb_op["parameters"]["applied"] is True
    assert cb_op["parameters"]["gain_r"] == pytest.approx(cb.gain_r)
    assert cb_op["parameters"]["gain_g"] == pytest.approx(cb.gain_g)
    assert cb_op["parameters"]["gain_b"] == pytest.approx(cb.gain_b)

    # 3) Modo "manual" aplica exactamente las ganancias indicadas
    res_manual = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=tmp_path / "out_manual.tiff",
        keep_percent=100.0,
        color_balance="manual",
        color_gains=(0.5, 2.0, 1.0),
    )
    man_loaded = tifffile.imread(res_manual.output_path)
    assert float(man_loaded[48, 48, 0]) == pytest.approx(18000.0, abs=2.0)
    assert float(man_loaded[48, 48, 1]) == pytest.approx(36000.0, abs=2.0)
    assert float(man_loaded[48, 48, 2]) == pytest.approx(34000.0, abs=2.0)

    # 4) Monocromo se ignora limpiamente con advertencia
    mono = np.full((32, 32), 10000.0, dtype=np.float64)
    out_mono, mono_cb = apply_color_balance(mono, mode="auto_neutral")
    assert mono_cb.applied is False
    assert mono_cb.warning is not None
    np.testing.assert_array_equal(out_mono, mono)

    # Integridad del .SER original
    assert compute_sha256(ser_path) == original_sha256


def test_auto_neutral_keeps_dark_sky_pedestal_neutral_without_green_tint(tmp_path: Path) -> None:
    """Fondo oscuro con pedestal elevado + disco magenta: ambos quedan neutros tras auto_neutral."""
    size = 96
    yy, xx = np.mgrid[0:size, 0:size]
    disk = ((yy - size / 2.0) ** 2 + (xx - size / 2.0) ** 2) <= (size * 0.25) ** 2

    # Pedestal de fondo elevado (como PIPP): cielo oscuro ~(25000, 24500, 25200)
    # Disco lunar con sesgo magenta encima del pedestal: R=+12000, G=+4500, B=+11000
    img = np.zeros((size, size, 3), dtype=np.float64)
    img[:, :, 0] = 25000.0
    img[:, :, 1] = 24500.0
    img[:, :, 2] = 25200.0
    img[disk, 0] += 12000.0
    img[disk, 1] += 4500.0
    img[disk, 2] += 11000.0

    ser_path = _write_rgb16_ser(
        tmp_path / "pedestal_magenta.ser",
        [img.astype(np.uint16)] * 3,
    )
    res = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=tmp_path / "pedestal_balanced.tiff",
        keep_percent=100.0,
        color_balance="auto_neutral",
    )
    assert res.color_balance is not None
    assert res.color_balance.applied is True
    assert res.color_balance.background_reference == pytest.approx(24500.0, abs=5.0)

    loaded = tifffile.imread(res.output_path)
    # 1) Cielo oscuro en esquina (4, 4) permanece neutro (sin tinte verde!)
    sky_r, sky_g, sky_b = (
        float(loaded[4, 4, 0]),
        float(loaded[4, 4, 1]),
        float(loaded[4, 4, 2]),
    )
    assert sky_g == pytest.approx(sky_r, abs=20.0)
    assert sky_b == pytest.approx(sky_r, abs=20.0)

    # 2) Disco central en (48, 48) también queda neutro
    disk_r, disk_g, disk_b = (
        float(loaded[48, 48, 0]),
        float(loaded[48, 48, 1]),
        float(loaded[48, 48, 2]),
    )
    assert disk_r == pytest.approx(disk_g, rel=0.02)
    assert disk_b == pytest.approx(disk_g, rel=0.02)
    assert disk_r > sky_r + 5000.0

    # 3) Pedestales y ganancias registrados en .provenance.json
    prov = json.loads(res.provenance_path.read_text(encoding="utf-8"))
    ops = {op["algorithm"]: op for op in prov["operations"]}
    cb_params = ops["planetary_color_balance"]["parameters"]
    assert "background_pedestal_r" in cb_params
    assert "background_pedestal_g" in cb_params
    assert "background_pedestal_b" in cb_params
    assert "background_reference" in cb_params


def test_recommend_ap_size_by_sensor_resolution() -> None:
    assert recommend_ap_size(640, 480) == 64
    assert recommend_ap_size(1280, 1024) == 128
    assert recommend_ap_size(1920, 1080) == 256
    assert recommend_ap_size(6096, 4051) == 512

    with pytest.raises(ValueError):
        recommend_ap_size(0, 480)
    with pytest.raises(ValueError):
        recommend_ap_size(640, -10)
