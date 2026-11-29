"""Carga de imágenes científicas ya apiladas (TIFF 8/16/32-bit y FITS 2D/3D).

Reglas de integridad (AGENTS.md):
- Lectura estrictamente en modo solo lectura; jamás modifica el archivo en disco.
- Preserva el rango dinámico en ``uint16`` o ``float32`` y calcula SHA-256 en streaming.
- Uso estricto de ``pathlib.Path`` para compatibilidad Windows y Linux.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from astra_core.provenance.record import compute_sha256

SUPPORTED_STACKED_EXTENSIONS = frozenset({".tif", ".tiff", ".fit", ".fits"})


@dataclass(frozen=True, slots=True)
class LoadedStackedImage:
    """Imagen apilada cargada desde disco junto con su trazabilidad SHA-256."""

    image: np.ndarray
    path: Path
    sha256: str
    format: str
    bit_depth: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_loaded_array(arr: np.ndarray, *, source_name: str, is_fits: bool) -> tuple[np.ndarray, int]:
    """Normaliza forma (2D mono o 3D RGB ``(H, W, 3)``) y dtype (``uint16`` o ``float32``)."""
    data = np.asarray(arr)
    if data.ndim == 3:
        # Convención FITS o TIFF planar: (3, H, W) -> (H, W, 3)
        if is_fits and data.shape[0] == 3 and data.shape[2] != 3:
            data = np.moveaxis(data, 0, -1)
        elif not is_fits and data.shape[0] == 3 and data.shape[2] != 3 and data.shape[1] > 4:
            data = np.moveaxis(data, 0, -1)
        # Si viene con canal alfa (RGBA), conservar solo RGB
        if data.shape[2] == 4:
            data = data[:, :, :3]
        elif data.shape[2] == 1:
            data = data[:, :, 0]
    elif data.ndim != 2:
        raise ValueError(
            f"Forma de imagen no soportada en {source_name}: {data.shape} (esperado 2D o 3D)."
        )

    if data.ndim == 3 and data.shape[2] != 3:
        raise ValueError(
            f"Imagen 3D en {source_name} debe tener 3 canales RGB, recibido: {data.shape}."
        )

    if data.dtype == np.uint8:
        return np.ascontiguousarray(data, dtype=np.float32), 8
    if data.dtype == np.uint16:
        return np.ascontiguousarray(data, dtype=np.uint16), 16
    if np.issubdtype(data.dtype, np.integer):
        return np.ascontiguousarray(data, dtype=np.float32), int(data.dtype.itemsize * 8)
    # Flotantes (float32 / float64): preservar en float32 limpio
    return np.ascontiguousarray(data, dtype=np.float32), 32


def load_stacked_image(path: Path | str) -> LoadedStackedImage:
    """Carga un apilado científico existente (TIFF 8/16/32-bit o FITS 2D/3D) en solo lectura.

    Calcula el hash SHA-256 en streaming y preserva el rango dinámico en
    ``uint16`` (para TIFF/FITS 16-bit entero) o ``float32`` (para 8-bit/32-bit).
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de imagen apilada: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_STACKED_EXTENSIONS:
        raise ValueError(
            f"Formato de apilado no soportado: {file_path.suffix!r}. "
            f"Extensiones válidas: {sorted(SUPPORTED_STACKED_EXTENSIONS)}."
        )

    sha256_hex = compute_sha256(file_path)
    metadata: dict[str, Any] = {}

    if suffix in (".tif", ".tiff"):
        with tifffile.TiffFile(file_path) as tif:
            raw = tif.asarray()
            if tif.pages:
                desc = tif.pages[0].description
                if desc:
                    try:
                        parsed = json.loads(desc)
                        if isinstance(parsed, dict):
                            metadata.update(parsed)
                    except json.JSONDecodeError:
                        metadata["tiff_description"] = str(desc)
        image, bit_depth = _normalize_loaded_array(raw, source_name=file_path.name, is_fits=False)
        fmt = "tiff"
    else:
        try:
            from astropy.io import fits
        except ImportError as exc:
            raise ImportError(
                "La lectura de archivos FITS requiere la dependencia opcional 'astropy'. "
                'Instálala con: pip install -e ".[fits]"'
            ) from exc

        with fits.open(file_path, memmap=False) as hdul:
            hdu = next((h for h in hdul if h.data is not None), None)
            if hdu is None or hdu.data is None:
                raise ValueError(f"El archivo FITS no contiene datos de imagen: {file_path.name}.")
            raw = np.asarray(hdu.data)
            for key in ("CREATOR", "ASTRAVER", "ALGORITH", "KEEPPCT", "SRCFNAME", "CHORDER", "DRZSCALE", "DRZPIXFR"):
                if key in hdu.header:
                    metadata[key.lower()] = hdu.header[key]
        image, bit_depth = _normalize_loaded_array(raw, source_name=file_path.name, is_fits=True)
        fmt = "fits"

    metadata.setdefault("pixel_depth_per_plane", bit_depth)
    metadata["image_height"] = int(image.shape[0])
    metadata["image_width"] = int(image.shape[1])
    metadata["channels"] = int(image.shape[2]) if image.ndim == 3 else 1

    return LoadedStackedImage(
        image=image,
        path=file_path,
        sha256=sha256_hex,
        format=fmt,
        bit_depth=bit_depth,
        metadata=metadata,
    )
