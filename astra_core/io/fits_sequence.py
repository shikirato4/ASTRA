"""Lector en streaming de secuencias FITS monocromo y agrupación por filtro.

Fase 1 del soporte para carpetas FITS monocromo, co-registro IRGB y mosaicos:
- Escanea directorios de archivos ``.fit`` / ``.fits`` leyendo únicamente las
  cabeceras FITS (bloques de 2880 bytes) sin cargar píxeles en RAM.
- Normaliza alias de filtros (``IR``/``NIR``, ``R``/``Red``, ``G``/``Green``,
  ``B``/``Blue``, ``L``/``Lum``), agrupa y ordena por ``DATE-OBS``.
- Detecta inconsistencias de resolución, exposición, ganancia y ``ROWORDER``.
- Itera frames en streaming aplicando ``BZERO``/``BSCALE`` de forma exacta
  (incluido ``BITPIX=16`` con ``BZERO=32768`` a ``uint16`` real) sin requerir
  ``astropy`` como dependencia obligatoria.
- Reglas de integridad (AGENTS.md): apertura estrictamente en solo lectura
  (``"rb"``), rutas con ``pathlib.Path`` y sin dependencias de ``astra_ui``.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np

FITS_BLOCK_SIZE = 2880
FITS_CARD_SIZE = 80
SUPPORTED_FITS_EXTENSIONS = frozenset({".fit", ".fits"})

_BITPIX_TO_BE_DTYPE: dict[int, np.dtype[Any]] = {
    8: np.dtype(">u1"),
    16: np.dtype(">i2"),
    32: np.dtype(">i4"),
    64: np.dtype(">i8"),
    -32: np.dtype(">f4"),
    -64: np.dtype(">f8"),
}

_FILTER_ALIASES: dict[str, str] = {
    "ir": "NIR",
    "nir": "NIR",
    "near-ir": "NIR",
    "near_ir": "NIR",
    "nearir": "NIR",
    "infrared": "NIR",
    "r": "Red",
    "red": "Red",
    "rojo": "Red",
    "g": "Green",
    "green": "Green",
    "verde": "Green",
    "b": "Blue",
    "blue": "Blue",
    "azul": "Blue",
    "l": "Lum",
    "lum": "Lum",
    "luminance": "Lum",
    "clear": "Lum",
}

StreamDtype = Literal["native", "uint16", "float32"]


class FitsSequenceError(Exception):
    """Error base en el escaneo o lectura de secuencias FITS."""


class FitsHeaderError(FitsSequenceError):
    """Error al interpretar una cabecera FITS inválida o truncada."""


@dataclass(frozen=True, slots=True)
class FitsFrameHeader:
    """Metadatos de cabecera de un frame FITS leídos sin cargar píxeles."""

    path: Path
    file_size: int
    hdu_index: int
    data_offset: int
    shape: tuple[int, ...]
    bitpix: int
    bzero: float
    bscale: float
    row_order: str | None
    filter_raw: str | None
    filter_name: str
    exptime: float | None
    date_obs: str | None
    gain: float | None
    offset: float | None
    ccd_temp: float | None
    instrument: str | None
    object_name: str | None
    xbinning: int | None
    ybinning: int | None

    @property
    def is_mono_2d(self) -> bool:
        return len(self.shape) == 2

    @property
    def is_unsigned_16bit(self) -> bool:
        return self.bitpix == 16 and self.bzero == 32768.0 and self.bscale == 1.0


@dataclass(frozen=True, slots=True)
class FitsFilterGroup:
    """Grupo de frames FITS pertenecientes a un mismo filtro normalizado."""

    filter_name: str
    frames: tuple[FitsFrameHeader, ...]
    shapes: tuple[tuple[int, ...], ...]
    exptimes: tuple[float | None, ...]
    gains: tuple[float | None, ...]
    offsets: tuple[float | None, ...]
    row_orders: tuple[str | None, ...]
    warnings: tuple[str, ...]

    @property
    def count(self) -> int:
        return len(self.frames)

    @property
    def total_bytes(self) -> int:
        return sum(frame.file_size for frame in self.frames)

    @property
    def is_consistent(self) -> bool:
        return len(self.warnings) == 0


@dataclass(frozen=True, slots=True)
class FitsSequenceScan:
    """Resultado completo del escaneo de cabeceras de una carpeta FITS."""

    root: Path
    total_files: int
    total_bytes: int
    groups: dict[str, FitsFilterGroup]
    warnings: tuple[str, ...]

    @property
    def filter_names(self) -> tuple[str, ...]:
        return tuple(self.groups.keys())


def normalize_filter_name(raw_filter: str | None) -> str:
    """Normaliza alias comunes de filtro (p. ej. ``IR`` -> ``NIR``, ``G`` -> ``Green``)."""
    if raw_filter is None:
        return "Unknown"
    cleaned = raw_filter.strip()
    if not cleaned:
        return "Unknown"
    key = cleaned.lower()
    return _FILTER_ALIASES.get(key, cleaned)


def _parse_fits_card_value(raw_value: str) -> Any:
    """Parsea el campo de valor de una tarjeta FITS de 80 bytes (estándar FITS 4.0)."""
    text = raw_value.strip()
    if not text:
        return None

    # Cadena entre comillas simples ('' escapa una comilla simple literal)
    if text.startswith("'"):
        chars: list[str] = []
        i = 1
        n = len(text)
        while i < n:
            ch = text[i]
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    chars.append("'")
                    i += 2
                    continue
                break
            chars.append(ch)
            i += 1
        return "".join(chars).rstrip()

    # Valor no-cadena: eliminar comentario tras '/'
    if "/" in text:
        text = text.split("/", 1)[0].strip()
    if not text:
        return None

    if text == "T":
        return True
    if text == "F":
        return False

    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text.replace("D", "E").replace("d", "e"))
    except ValueError:
        return text


def _read_hdu_header_cards(fp: BinaryIO, *, file_name: str) -> tuple[dict[str, Any], int]:
    """Lee las tarjetas de una cabecera HDU desde la posición actual del archivo.

    Devuelve ``(cards_dict, header_end_offset)`` donde ``header_end_offset`` está
    alineado al siguiente bloque de 2880 bytes.
    """
    cards: dict[str, Any] = {}
    found_end = False

    while not found_end:
        block = fp.read(FITS_BLOCK_SIZE)
        if not block:
            if not cards:
                raise EOFError(f"Fin de archivo inesperado al leer cabecera FITS: {file_name}")
            raise FitsHeaderError(f"Cabecera FITS truncada sin tarjeta END: {file_name}")
        if len(block) < FITS_BLOCK_SIZE:
            raise FitsHeaderError(
                f"Bloque de cabecera FITS incompleto ({len(block)} bytes) en {file_name}"
            )

        for offset in range(0, FITS_BLOCK_SIZE, FITS_CARD_SIZE):
            card_str = block[offset : offset + FITS_CARD_SIZE].decode("ascii", errors="replace")
            keyword = card_str[:8].strip()
            if keyword == "END":
                found_end = True
                break
            if not keyword or keyword in ("COMMENT", "HISTORY"):
                continue
            if card_str[8:10] == "= ":
                cards[keyword] = _parse_fits_card_value(card_str[10:])

    return cards, fp.tell()


def _hdu_payload_padded_bytes(cards: dict[str, Any]) -> int:
    """Calcula el tamaño alineado a 2880 bytes del payload de datos de un HDU."""
    naxis = int(cards.get("NAXIS", 0) or 0)
    if naxis <= 0:
        return 0
    bitpix = int(cards.get("BITPIX", 8))
    elem_bytes = abs(bitpix) // 8
    count = 1
    for axis in range(1, naxis + 1):
        count *= int(cards.get(f"NAXIS{axis}", 0) or 0)
    pcount = int(cards.get("PCOUNT", 0) or 0)
    gcount = int(cards.get("GCOUNT", 1) or 1)
    raw_bytes = elem_bytes * gcount * (pcount + count)
    if raw_bytes <= 0:
        return 0
    rem = raw_bytes % FITS_BLOCK_SIZE
    return raw_bytes if rem == 0 else raw_bytes + (FITS_BLOCK_SIZE - rem)


def _as_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def read_fits_header(path: Path | str) -> FitsFrameHeader:
    """Lee únicamente la cabecera FITS del primer HDU con imagen sin cargar píxeles."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo FITS: {file_path}")
    if file_path.name.lower().endswith(".fz"):
        raise FitsHeaderError(
            f"FITS comprimido (.fz / CompImageHDU) no soportado por el lector streaming: {file_path.name}"
        )

    file_size = file_path.stat().st_size
    with file_path.open("rb") as fp:
        hdu_index = 0
        primary_cards: dict[str, Any] | None = None
        selected_cards: dict[str, Any] | None = None
        selected_offset = 0
        selected_hdu = 0

        while fp.tell() < file_size:
            cards, data_offset = _read_hdu_header_cards(fp, file_name=file_path.name)
            if hdu_index == 0:
                if cards.get("SIMPLE") is not True:
                    raise FitsHeaderError(
                        f"El archivo no comienza con una cabecera FITS válida (SIMPLE=T): {file_path.name}"
                    )
                primary_cards = cards

            if cards.get("ZIMAGE") is True:
                raise FitsHeaderError(
                    f"FITS con compresión por bloques (CompImageHDU / ZIMAGE=T) no soportado: {file_path.name}"
                )

            naxis = int(cards.get("NAXIS", 0) or 0)
            xtension = _as_optional_str(cards.get("XTENSION"))
            is_image_hdu = (hdu_index == 0) or (xtension is not None and xtension.upper() == "IMAGE")

            if is_image_hdu and naxis >= 2:
                selected_cards = cards
                selected_offset = data_offset
                selected_hdu = hdu_index
                break

            payload_padded = _hdu_payload_padded_bytes(cards)
            fp.seek(data_offset + payload_padded)
            hdu_index += 1

    if selected_cards is None:
        raise FitsHeaderError(
            f"No se encontró ningún HDU de imagen (>= 2D) en el archivo FITS: {file_path.name}"
        )

    bitpix = int(selected_cards.get("BITPIX", 0))
    if bitpix not in _BITPIX_TO_BE_DTYPE:
        raise FitsHeaderError(f"BITPIX no soportado ({bitpix}) en {file_path.name}")

    naxis = int(selected_cards["NAXIS"])
    # FITS usa NAXIS1=ancho, NAXIS2=alto, ..., NAXISn -> en NumPy es orden inverso (..., H, W)
    shape = tuple(int(selected_cards[f"NAXIS{axis}"]) for axis in range(naxis, 0, -1))
    if any(dim <= 0 for dim in shape):
        raise FitsHeaderError(f"Dimensiones inválidas {shape} en {file_path.name}")

    # Heredar metadatos de observación desde PrimaryHDU si la imagen vive en una extensión
    def _meta(key: str) -> Any:
        if key in selected_cards:
            return selected_cards[key]
        if primary_cards is not None and key in primary_cards:
            return primary_cards[key]
        return None

    bzero = _as_optional_float(selected_cards.get("BZERO"))
    bscale = _as_optional_float(selected_cards.get("BSCALE"))
    row_order_raw = _as_optional_str(_meta("ROWORDER"))
    row_order = row_order_raw.upper() if row_order_raw is not None else None

    filter_raw = _as_optional_str(_meta("FILTER"))
    exptime = _as_optional_float(_meta("EXPTIME"))
    if exptime is None:
        exptime = _as_optional_float(_meta("EXPOSURE"))

    return FitsFrameHeader(
        path=file_path,
        file_size=file_size,
        hdu_index=selected_hdu,
        data_offset=selected_offset,
        shape=shape,
        bitpix=bitpix,
        bzero=0.0 if bzero is None else bzero,
        bscale=1.0 if bscale is None else bscale,
        row_order=row_order,
        filter_raw=filter_raw,
        filter_name=normalize_filter_name(filter_raw),
        exptime=exptime,
        date_obs=_as_optional_str(_meta("DATE-OBS")),
        gain=_as_optional_float(_meta("GAIN")),
        offset=_as_optional_float(_meta("OFFSET")),
        ccd_temp=_as_optional_float(_meta("CCD-TEMP")),
        instrument=_as_optional_str(_meta("INSTRUME")),
        object_name=_as_optional_str(_meta("OBJECT")),
        xbinning=_as_optional_int(_meta("XBINNING")),
        ybinning=_as_optional_int(_meta("YBINNING")),
    )


def scan_fits_directory(
    directory: Path | str,
    *,
    recursive: bool = False,
) -> FitsSequenceScan:
    """Escanea una carpeta de archivos ``.fit``/``.fits`` leyendo solo cabeceras.

    Agrupa por filtro normalizado, ordena por ``DATE-OBS`` (y nombre de archivo
    como desempate determinista) y detecta inconsistencias de resolución,
    exposición, ganancia y ``ROWORDER``.
    """
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"La ruta no es una carpeta válida: {root}")

    candidates = root.rglob("*") if recursive else root.iterdir()
    fits_paths = sorted(
        p for p in candidates if p.is_file() and p.suffix.lower() in SUPPORTED_FITS_EXTENSIONS
    )

    by_filter: dict[str, list[FitsFrameHeader]] = {}
    for file_path in fits_paths:
        header = read_fits_header(file_path)
        by_filter.setdefault(header.filter_name, []).append(header)

    groups: dict[str, FitsFilterGroup] = {}
    global_warnings: list[str] = []

    for filter_name in sorted(by_filter.keys()):
        frames_sorted = tuple(
            sorted(
                by_filter[filter_name],
                key=lambda h: (h.date_obs is None, h.date_obs or "", h.path.name),
            )
        )
        shapes = tuple(sorted({h.shape for h in frames_sorted}))
        exptimes = tuple(sorted({h.exptime for h in frames_sorted}, key=lambda v: (v is None, v or 0.0)))
        gains = tuple(sorted({h.gain for h in frames_sorted}, key=lambda v: (v is None, v or 0.0)))
        offsets = tuple(sorted({h.offset for h in frames_sorted}, key=lambda v: (v is None, v or 0.0)))
        row_orders = tuple(sorted({h.row_order for h in frames_sorted}, key=lambda v: (v is None, v or "")))

        group_warnings: list[str] = []
        if any(not h.is_mono_2d for h in frames_sorted):
            group_warnings.append(
                f"[{filter_name}] Contiene frames no-2D/monocromo: {shapes}."
            )
        if len(shapes) > 1:
            group_warnings.append(
                f"[{filter_name}] Inconsistencia de resolución entre frames: {shapes}."
            )
        if len(exptimes) > 1:
            group_warnings.append(
                f"[{filter_name}] Inconsistencia de EXPTIME entre frames: {exptimes}."
            )
        if len(gains) > 1:
            group_warnings.append(
                f"[{filter_name}] Inconsistencia de GAIN entre frames: {gains}."
            )
        if len(offsets) > 1:
            group_warnings.append(
                f"[{filter_name}] Inconsistencia de OFFSET entre frames: {offsets}."
            )
        if len(row_orders) > 1:
            group_warnings.append(
                f"[{filter_name}] Inconsistencia de ROWORDER entre frames: {row_orders}."
            )

        groups[filter_name] = FitsFilterGroup(
            filter_name=filter_name,
            frames=frames_sorted,
            shapes=shapes,
            exptimes=exptimes,
            gains=gains,
            offsets=offsets,
            row_orders=row_orders,
            warnings=tuple(group_warnings),
        )
        global_warnings.extend(group_warnings)

    all_shapes = sorted({shape for g in groups.values() for shape in g.shapes})
    if len(groups) > 1 and len(all_shapes) > 1:
        global_warnings.append(
            f"Inconsistencia de resolución entre filtros: {all_shapes}."
        )

    total_bytes = sum(g.total_bytes for g in groups.values())
    return FitsSequenceScan(
        root=root,
        total_files=len(fits_paths),
        total_bytes=total_bytes,
        groups=groups,
        warnings=tuple(global_warnings),
    )


def read_fits_frame(
    frame: FitsFrameHeader | Path | str,
    *,
    dtype: StreamDtype = "native",
) -> np.ndarray:
    """Lee un único frame FITS aplicando ``BZERO`` y ``BSCALE`` sin cargar la secuencia.

    - ``dtype='native'``: devuelve ``uint16`` para FITS 16-bit con ``BZERO=32768`` y
      ``BSCALE=1``, ``uint8`` para ``BITPIX=8`` sin escala, ``float32`` para
      ``BITPIX=-32`` o datos reescalados, y ``float64`` para ``BITPIX=-64``.
    - ``dtype='uint16'``: devuelve ``uint16`` exacto (sin desbordamiento ``int16``).
    - ``dtype='float32'``: devuelve ``float32`` preservando pedestales/ADU reales.
    """
    if dtype not in ("native", "uint16", "float32"):
        raise ValueError(f"dtype no soportado: {dtype!r} (use 'native', 'uint16' o 'float32').")

    header = frame if isinstance(frame, FitsFrameHeader) else read_fits_header(frame)
    be_dtype = _BITPIX_TO_BE_DTYPE[header.bitpix]
    elem_count = int(np.prod(header.shape))

    with header.path.open("rb") as fp:
        fp.seek(header.data_offset)
        raw_1d = np.fromfile(fp, dtype=be_dtype, count=elem_count)

    if raw_1d.size < elem_count:
        raise FitsHeaderError(
            f"Datos de píxeles truncados en {header.path.name}: "
            f"esperados {elem_count * be_dtype.itemsize} bytes, "
            f"leídos {raw_1d.size * be_dtype.itemsize}."
        )

    raw = raw_1d.reshape(header.shape)

    # Ruta rápida in-place (1 solo buffer en RAM) para BITPIX=16 + BZERO=32768 + BSCALE=1
    if header.is_unsigned_16bit:
        # Byteswap in-place a endianness nativo + flip del bit de signo: int16 + 32768 == uint16 exacto
        u16_view = raw.view(">u2")
        if np.dtype("=u2").byteorder == "<" or (
            np.dtype("=u2").byteorder == "=" and np.little_endian
        ):
            u16_view.byteswap(inplace=True)
        u16 = u16_view.view(np.uint16)
        np.bitwise_xor(u16, np.uint16(0x8000), out=u16)
        if dtype in ("native", "uint16"):
            return u16
        return np.ascontiguousarray(u16, dtype=np.float32)

    needs_scale = (header.bscale != 1.0) or (header.bzero != 0.0)
    if not needs_scale:
        if raw.dtype.byteorder == ">" and np.little_endian:
            raw.byteswap(inplace=True)
        native = raw.view(raw.dtype.newbyteorder("="))
        if dtype == "native":
            return native
        if dtype == "uint16":
            if native.dtype == np.uint16:
                return native
            return np.ascontiguousarray(np.clip(np.rint(native), 0.0, 65535.0), dtype=np.uint16)
        return np.ascontiguousarray(native, dtype=np.float32)

    # Escalado general FITS: physical = raw * BSCALE + BZERO
    scaled = raw.astype(np.float64) * header.bscale + header.bzero
    if dtype == "uint16":
        return np.ascontiguousarray(np.clip(np.rint(scaled), 0.0, 65535.0), dtype=np.uint16)
    return np.ascontiguousarray(scaled, dtype=np.float32)


def iter_fits_frames(
    frames: Sequence[FitsFrameHeader] | FitsFilterGroup,
    *,
    dtype: StreamDtype = "uint16",
) -> Iterator[tuple[FitsFrameHeader, np.ndarray]]:
    """Itera los frames de una secuencia FITS en streaming (un frame en RAM a la vez)."""
    frame_list = frames.frames if isinstance(frames, FitsFilterGroup) else frames
    for header in frame_list:
        yield header, read_fits_frame(header, dtype=dtype)
