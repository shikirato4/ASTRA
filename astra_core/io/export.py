"""Exportación científica de imágenes derivadas (TIFF y FITS).

Reglas de integridad (AGENTS.md):
- Jamás sobrescribir el archivo original de entrada.
- Sin compresión con pérdida.
- Normalización opcional ``BGR -> RGB`` a orden de canales estándar.
- Uso estricto de ``pathlib.Path`` para compatibilidad Windows y Linux.
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from astra_core import __version__ as ASTRA_VERSION


def validate_derived_output_path(
    output_path: Path | str,
    *,
    source_path: Path | str | None = None,
) -> Path:
    """Valida que la ruta de salida derivada no coincida con el archivo original."""
    target = Path(output_path)
    if source_path is not None and target.resolve() == Path(source_path).resolve():
        raise ValueError(
            "Operación bloqueada: no se permite sobrescribir el archivo original de entrada "
            f"({Path(source_path).name})."
        )
    return target


def normalize_channel_order_to_rgb(
    image: np.ndarray,
    *,
    source_color_order: str = "RGB",
) -> tuple[np.ndarray, str | None]:
    """Convierte un array 3D ``BGR`` a orden estándar ``RGB`` sin modificar la entrada.

    Devuelve ``(array_rgb, 'BGR->RGB')`` si se realizó conversión, o
    ``(array, None)`` en caso contrario.
    """
    order = source_color_order.strip().upper()
    if order not in ("RGB", "BGR"):
        raise ValueError(
            f"Orden de canales no soportado: {source_color_order!r} (use 'RGB' o 'BGR')."
        )
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 3 and order == "BGR":
        return np.ascontiguousarray(arr[:, :, ::-1]), "BGR->RGB"
    return arr, None


def _prepare_export_array(
    image: np.ndarray,
    *,
    bit_depth: int,
    input_bit_depth: int | None = None,
    source_color_order: str = "RGB",
) -> np.ndarray:
    """Convierte la imagen apilada a ``uint16`` o ``float32`` en orden RGB estándar."""
    arr, _ = normalize_channel_order_to_rgb(image, source_color_order=source_color_order)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"Forma de imagen no soportada para exportación: {arr.shape} (esperado 2D o 3D)."
        )
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            f"Las imágenes 3D deben tener 3 canales (H, W, 3), recibido: {arr.shape}."
        )

    if bit_depth == 32:
        return np.asarray(arr, dtype=np.float32)

    if bit_depth == 16:
        if arr.dtype == np.uint16 and input_bit_depth in (None, 16):
            return arr
        # Conversión por bloques de filas para evitar copias float64 completas en frames >20 MP
        out = np.empty(arr.shape, dtype=np.uint16)
        scale = (65535.0 / 255.0) if input_bit_depth == 8 else 1.0
        chunk_rows = 512
        for y0 in range(0, arr.shape[0], chunk_rows):
            y1 = min(arr.shape[0], y0 + chunk_rows)
            chunk = arr[y0:y1].astype(np.float64, copy=True)
            if scale != 1.0:
                chunk *= scale
            np.rint(chunk, out=chunk)
            np.clip(chunk, 0.0, 65535.0, out=chunk)
            out[y0:y1] = chunk.astype(np.uint16)
        return out

    raise ValueError(
        f"Profundidad de exportación no soportada: {bit_depth} bits (use 16 o 32)."
    )


def export_tiff(
    image: np.ndarray,
    output_path: Path | str,
    *,
    bit_depth: int = 16,
    input_bit_depth: int | None = None,
    source_color_order: str = "RGB",
    source_path: Path | str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Exporta una imagen científica a TIFF 16-bit (``uint16``) o 32-bit (``float32``) sin compresión con pérdida."""
    target = validate_derived_output_path(output_path, source_path=source_path)
    data = _prepare_export_array(
        image,
        bit_depth=bit_depth,
        input_bit_depth=input_bit_depth,
        source_color_order=source_color_order,
    )

    photometric = "rgb" if data.ndim == 3 else "minisblack"
    description_payload: dict[str, Any] = {
        "software": "ASTRA",
        "astra_version": ASTRA_VERSION,
    }
    if metadata:
        description_payload.update(metadata)

    target.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        target,
        data,
        photometric=photometric,
        compression=None,
        description=json.dumps(description_payload, sort_keys=True, ensure_ascii=False),
    )
    return target


def export_fits(
    image: np.ndarray,
    output_path: Path | str,
    *,
    bit_depth: int = 32,
    input_bit_depth: int | None = None,
    source_color_order: str = "RGB",
    source_path: Path | str | None = None,
    algorithm: str = "planetary_mean_stack",
    keep_percent: float | None = None,
    source_sha256: str | None = None,
    extra_cards: dict[str, Any] | None = None,
) -> Path:
    """Exporta una imagen científica a FITS usando ``astropy.io.fits`` (opcional).

    Guarda metadatos clave en la cabecera FITS (versión de ASTRA, algoritmo,
    porcentaje apilado y SHA-256 del archivo original).
    """
    target = validate_derived_output_path(output_path, source_path=source_path)

    try:
        from astropy.io import fits
    except ImportError as exc:
        raise ImportError(
            "La exportación a FITS requiere la dependencia opcional 'astropy'. "
            'Instálala con: pip install -e ".[fits]"'
        ) from exc

    data = _prepare_export_array(
        image,
        bit_depth=bit_depth,
        input_bit_depth=input_bit_depth,
        source_color_order=source_color_order,
    )
    # Convención FITS estándar para cubos RGB: (canales, alto, ancho)
    fits_data = np.moveaxis(data, -1, 0) if data.ndim == 3 else data

    hdu = fits.PrimaryHDU(data=fits_data)
    hdr = hdu.header
    hdr["CREATOR"] = ("ASTRA", "Software that generated this derived FITS")
    hdr["ASTRAVER"] = (ASTRA_VERSION, "ASTRA software version")
    hdr["ALGORITH"] = (str(algorithm)[:68], "Processing algorithm")
    if keep_percent is not None:
        hdr["KEEPPCT"] = (float(keep_percent), "Percentage of frames stacked")
    if source_path is not None:
        hdr["SRCFNAME"] = (Path(source_path).name[:68], "Original source filename")
    if source_sha256 is not None:
        hdr["SRCSHA1"] = (source_sha256[:32], "Source SHA-256 (part 1/2)")
        hdr["SRCSHA2"] = (source_sha256[32:], "Source SHA-256 (part 2/2)")
        hdr.add_comment(f"SOURCE_SHA256={source_sha256}")
    if extra_cards:
        for key, value in extra_cards.items():
            hdr[key] = value

    target.parent.mkdir(parents=True, exist_ok=True)
    hdu.writeto(target, overwrite=True)
    return target


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def export_png(
    image: np.ndarray,
    output_path: Path | str,
    *,
    bit_depth: int = 8,
    input_bit_depth: int | None = None,
    source_color_order: str = "RGB",
    source_path: Path | str | None = None,
) -> Path:
    """Exporta una imagen a PNG (8-bit o 16-bit) usando solo stdlib (``zlib``/``struct``) + NumPy."""
    if bit_depth not in (8, 16):
        raise ValueError(f"Profundidad PNG no soportada: {bit_depth} bits (use 8 o 16).")

    target = validate_derived_output_path(output_path, source_path=source_path)
    arr, _ = normalize_channel_order_to_rgb(image, source_color_order=source_color_order)
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] != 3):
        raise ValueError(
            f"Forma de imagen no soportada para exportación PNG: {arr.shape}."
        )

    height, width = arr.shape[:2]
    color_type = 2 if arr.ndim == 3 else 0  # 0=Grayscale, 2=RGB

    # Preparar buffer de píxeles en 8-bit o 16-bit big-endian (especificación PNG)
    if bit_depth == 16:
        data_u16 = _prepare_export_array(
            arr,
            bit_depth=16,
            input_bit_depth=input_bit_depth,
            source_color_order="RGB",
        )
        raw_bytes_view = np.ascontiguousarray(data_u16.astype(">u2")).view(np.uint8)
        row_bytes = width * (3 if color_type == 2 else 1) * 2
    else:
        if arr.dtype == np.uint8 and input_bit_depth in (None, 8):
            data_u8 = np.ascontiguousarray(arr)
        else:
            work = arr.astype(np.float64, copy=False)
            max_obs = float(np.max(work)) if work.size else 0.0
            if input_bit_depth == 16 or (input_bit_depth is None and max_obs > 255.0):
                scale = 255.0 / 65535.0
            elif input_bit_depth is None and max_obs <= 1.0 and max_obs > 0.0:
                scale = 255.0
            else:
                scale = 1.0
            data_u8 = np.clip(np.rint(work * scale), 0.0, 255.0).astype(np.uint8)
        raw_bytes_view = np.ascontiguousarray(data_u8).view(np.uint8)
        row_bytes = width * (3 if color_type == 2 else 1)

    scanlines = np.empty((height, row_bytes + 1), dtype=np.uint8)
    scanlines[:, 0] = 0  # Filtro PNG tipo 0 (None)
    scanlines[:, 1:] = raw_bytes_view.reshape(height, row_bytes)
    compressed = zlib.compress(scanlines.tobytes(), level=6)

    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(png_bytes)
    return target
