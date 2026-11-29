"""Lector en streaming de archivos astronómicos `.SER` (v3).

Implementa la especificación estándar de archivos `.SER` (Lucam / FireCapture /
SharpCap / PIPP) con cabecera fija de 178 bytes en little-endian y bloque
opcional de timestamps por frame al final del archivo.

Principios de diseño (AGENTS.md):
- Solo lectura estricta (``"rb"``): nunca modifica el archivo original.
- Streaming y acceso aleatorio por ``seek``: nunca carga el vídeo completo en RAM.
- Transparencia científica: en capturas de 16 bits, ``endian_mode="auto"`` detecta
  el bug histórico de interoperabilidad (PIPP/FireCapture) donde la bandera
  ``LittleEndian`` de cabecera está invertida, y expone diagnósticos y advertencia
  explícita para trazabilidad en ``ProvenanceRecord``.
- Multiplataforma (Windows y Linux) usando ``pathlib.Path``.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np

SER_HEADER_SIZE = 178
SER_FILE_ID = "LUCAM-RECORDER"
_HEADER_STRUCT = struct.Struct("<14siiiiiii40s40s40sqq")
_TIMESTAMP_STRUCT = struct.Struct("<q")

# Época de Windows / .NET DateTime.Ticks: 0001-01-01T00:00:00Z (1 tick = 100 ns)
_TICKS_PER_MICROSECOND = 10
_DOTNET_EPOCH_UTC = datetime(1, 1, 1, tzinfo=timezone.utc)

EndianMode = Literal["auto", "header", "little", "big"]
VALID_ENDIAN_MODES = frozenset({"auto", "header", "little", "big"})
# Umbral conservador: el orden opuesto debe presentar menos de la mitad de variación espacial
_ENDIAN_OVERRIDE_RATIO_THRESHOLD = 0.5


class SerError(Exception):
    """Excepción base para errores de lectura o formato `.SER`."""


class SerFormatError(SerError):
    """El archivo no cumple con la especificación `.SER` soportada."""


class SerTruncatedError(SerError):
    """El archivo `.SER` está truncado o incompleto respecto a su cabecera."""


class SerColorId(IntEnum):
    """Identificadores estándar de formato de color `.SER`."""

    MONO = 0
    BAYER_RGGB = 8
    BAYER_GRBG = 9
    BAYER_GBRG = 10
    BAYER_BGGR = 11
    RGB = 100
    BGR = 101

    @property
    def planes(self) -> int:
        """Número de planos (canales) por píxel."""
        if self in (SerColorId.RGB, SerColorId.BGR):
            return 3
        return 1

    @property
    def is_bayer(self) -> bool:
        """Indica si el formato usa matriz Bayer (mosaico CFA de 2x2)."""
        return self in (
            SerColorId.BAYER_RGGB,
            SerColorId.BAYER_GRBG,
            SerColorId.BAYER_GBRG,
            SerColorId.BAYER_BGGR,
        )


def ser_ticks_to_datetime(ticks: int) -> datetime | None:
    """Convierte ticks `.SER` (100 ns desde 0001-01-01 UTC) a ``datetime`` UTC.

    Devuelve ``None`` si ``ticks <= 0`` (timestamp ausente según especificación).
    """
    if ticks <= 0:
        return None
    microseconds = ticks // _TICKS_PER_MICROSECOND
    try:
        return _DOTNET_EPOCH_UTC + timedelta(microseconds=microseconds)
    except OverflowError as exc:
        raise SerFormatError(f"Valor de timestamp SER fuera de rango: {ticks}") from exc


def _decode_header_string(raw: bytes) -> str:
    """Decodifica un campo de texto fijo de 40 bytes de la cabecera `.SER`."""
    null_pos = raw.find(b"\x00")
    if null_pos != -1:
        raw = raw[:null_pos]
    return raw.decode("latin-1").strip()


def _estimate_spatial_variation(
    raw_frame: bytes,
    *,
    dtype: np.dtype[Any],
    frame_shape: tuple[int, ...],
    is_bayer: bool,
) -> float:
    """Mide la variación espacial media entre píxeles adyacentes en ``O(1)`` RAM.

    Muestrea uniformemente pares de píxeles adyacentes (paso 2 en mosaicos Bayer
    para comparar el mismo canal de color) sin convertir el frame completo a
    ``float64``, por lo que funciona en milisegundos incluso en frames >100 MB.
    """
    view = np.frombuffer(raw_frame, dtype=dtype).reshape(frame_shape)
    height, width = frame_shape[:2]
    delta = 2 if (is_bayer and height >= 3 and width >= 3) else 1

    diffs: list[float] = []
    if width > delta:
        sy = max(1, height // 128)
        sx = max(1, (width - delta) // 128)
        left = view[::sy, : width - delta : sx].astype(np.float64)
        right = view[::sy, delta::sx].astype(np.float64)
        diffs.append(float(np.mean(np.abs(right - left))))

    if height > delta:
        sy = max(1, (height - delta) // 128)
        sx = max(1, width // 128)
        top = view[: height - delta : sy, ::sx].astype(np.float64)
        bottom = view[delta::sy, ::sx].astype(np.float64)
        diffs.append(float(np.mean(np.abs(bottom - top))))

    return float(np.mean(diffs)) if diffs else 0.0


@dataclass(frozen=True, slots=True)
class SerHeader:
    """Cabecera inmutable de un archivo `.SER` (178 bytes + estado de timestamps)."""

    file_id: str
    lu_id: int
    color_id: SerColorId
    little_endian: bool
    image_width: int
    image_height: int
    pixel_depth_per_plane: int
    frame_count: int
    observer: str
    instrument: str
    telescope: str
    date_time: int
    date_time_utc: int
    has_timestamps: bool

    @property
    def planes(self) -> int:
        """Número de canales por píxel (1 para mono/Bayer, 3 para RGB/BGR)."""
        return self.color_id.planes

    @property
    def bytes_per_sample(self) -> int:
        """Bytes por muestra de canal (1 para 8 bits, 2 para 16 bits)."""
        return 1 if self.pixel_depth_per_plane <= 8 else 2

    @property
    def frame_size_bytes(self) -> int:
        """Tamaño exacto de un frame en bytes."""
        return self.image_width * self.image_height * self.planes * self.bytes_per_sample

    @property
    def frame_shape(self) -> tuple[int, ...]:
        """Forma NumPy de cada frame: ``(H, W)`` o ``(H, W, 3)``."""
        if self.planes == 1:
            return (self.image_height, self.image_width)
        return (self.image_height, self.image_width, self.planes)

    @property
    def date_time_utc_iso(self) -> str | None:
        """Representación ISO-8601 UTC de ``date_time_utc``, o ``None`` si es 0."""
        dt = ser_ticks_to_datetime(self.date_time_utc)
        return dt.isoformat() if dt is not None else None

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serializa los metadatos de cabecera a un diccionario compatible con JSON."""
        return {
            "format": "SER",
            "file_id": self.file_id,
            "lu_id": self.lu_id,
            "color_id": int(self.color_id),
            "color_name": self.color_id.name,
            "little_endian": self.little_endian,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "pixel_depth_per_plane": self.pixel_depth_per_plane,
            "frame_count": self.frame_count,
            "observer": self.observer,
            "instrument": self.instrument,
            "telescope": self.telescope,
            "date_time": self.date_time,
            "date_time_utc": self.date_time_utc,
            "date_time_utc_iso": self.date_time_utc_iso,
            "has_timestamps": self.has_timestamps,
        }


class SerReader:
    """Lector en streaming de archivos `.SER` en modo solo lectura.

    Utiliza ``seek`` sobre el descriptor de archivo abierto en modo ``"rb"`` para
    leer un único frame a la vez sin cargar el vídeo completo en memoria RAM.

    Parámetros:
        path: Ruta al archivo ``.SER``.
        endian_mode: Política de endianness para frames de 16 bits:
            - ``"auto"`` (por defecto): evalúa el primer frame como ``<u2`` y
              ``>u2``; si el orden opuesto al de la cabecera presenta variación
              espacial drásticamente menor (típico bug histórico de PIPP /
              FireCapture), corrige el orden efectivo y expone
              ``endianness_warning``.
            - ``"header"``: respeta estrictamente el campo ``LittleEndian`` de cabecera.
            - ``"little"``: fuerza lectura ``<u2`` (little-endian).
            - ``"big"``: fuerza lectura ``>u2`` (big-endian).
    """

    def __init__(self, path: Path | str, *, endian_mode: EndianMode = "auto") -> None:
        if endian_mode not in VALID_ENDIAN_MODES:
            raise ValueError(
                f"endian_mode inválido: {endian_mode!r}. "
                f"Opciones válidas: {sorted(VALID_ENDIAN_MODES)}."
            )
        self._path = Path(path)
        self._endian_mode: EndianMode = endian_mode
        self._fh: BinaryIO | None = None
        self._file_size = 0
        self._header = self._open_and_parse()
        self._effective_endianness: str = "n/a"
        self._endianness_overridden: bool = False
        self._endianness_warning: str | None = None
        self._variation_little: float | None = None
        self._variation_big: float | None = None
        self._frame_dtype = self._resolve_frame_dtype()
        self._trailer_offset = SER_HEADER_SIZE + (
            self._header.frame_count * self._header.frame_size_bytes
        )

    def _open_and_parse(self) -> SerHeader:
        fh = self._path.open("rb")
        try:
            fh.seek(0, 2)
            self._file_size = fh.tell()
            if self._file_size < SER_HEADER_SIZE:
                raise SerTruncatedError(
                    f"Archivo SER truncado: se esperaban al menos {SER_HEADER_SIZE} bytes "
                    f"de cabecera, pero solo hay {self._file_size} bytes."
                )

            fh.seek(0)
            raw_header = fh.read(SER_HEADER_SIZE)
            if len(raw_header) != SER_HEADER_SIZE:
                raise SerTruncatedError(
                    f"Lectura incompleta de cabecera SER: {len(raw_header)} de {SER_HEADER_SIZE} bytes."
                )

            (
                raw_file_id,
                lu_id,
                raw_color_id,
                raw_little_endian,
                image_width,
                image_height,
                pixel_depth,
                frame_count,
                raw_observer,
                raw_instrument,
                raw_telescope,
                date_time,
                date_time_utc,
            ) = _HEADER_STRUCT.unpack(raw_header)

            file_id = raw_file_id.decode("ascii", errors="replace")
            if file_id != SER_FILE_ID:
                raise SerFormatError(
                    f"Identificador SER inválido: {file_id!r} (se esperaba {SER_FILE_ID!r})."
                )

            try:
                color_id = SerColorId(raw_color_id)
            except ValueError as exc:
                raise SerFormatError(
                    f"ColorID SER no soportado o inválido: {raw_color_id}."
                ) from exc

            if image_width <= 0 or image_height <= 0:
                raise SerFormatError(
                    f"Dimensiones de imagen SER inválidas: {image_width}x{image_height}."
                )

            if pixel_depth not in (8, 16):
                raise SerFormatError(
                    f"Profundidad de píxel SER no soportada: {pixel_depth} bits (se soporta 8 o 16)."
                )

            if frame_count < 0:
                raise SerFormatError(f"Número de frames SER inválido: {frame_count}.")

            bytes_per_sample = 1 if pixel_depth <= 8 else 2
            frame_size = image_width * image_height * color_id.planes * bytes_per_sample
            expected_data_end = SER_HEADER_SIZE + frame_count * frame_size

            if self._file_size < expected_data_end:
                raise SerTruncatedError(
                    f"Archivo SER truncado en el bloque de frames: se esperaban al menos "
                    f"{expected_data_end} bytes para {frame_count} frames, "
                    f"pero el archivo tiene {self._file_size} bytes."
                )

            trailer_size = frame_count * _TIMESTAMP_STRUCT.size
            remaining_bytes = self._file_size - expected_data_end

            if frame_count > 0 and remaining_bytes >= trailer_size:
                has_timestamps = True
            elif remaining_bytes == 0:
                has_timestamps = False
            else:
                raise SerTruncatedError(
                    f"Bloque de timestamps SER truncado: se esperaban {trailer_size} bytes "
                    f"tras los frames, pero solo hay {remaining_bytes} bytes."
                )

            self._fh = fh
            return SerHeader(
                file_id=file_id,
                lu_id=lu_id,
                color_id=color_id,
                little_endian=bool(raw_little_endian),
                image_width=image_width,
                image_height=image_height,
                pixel_depth_per_plane=pixel_depth,
                frame_count=frame_count,
                observer=_decode_header_string(raw_observer),
                instrument=_decode_header_string(raw_instrument),
                telescope=_decode_header_string(raw_telescope),
                date_time=date_time,
                date_time_utc=date_time_utc,
                has_timestamps=has_timestamps,
            )
        except Exception:
            fh.close()
            raise

    def _resolve_frame_dtype(self) -> np.dtype[Any]:
        if self._header.pixel_depth_per_plane == 8:
            self._effective_endianness = "n/a"
            self._endianness_overridden = False
            self._endianness_warning = None
            return np.dtype(np.uint8)

        header_is_le = self._header.little_endian
        header_label = "little" if header_is_le else "big"

        if self._endian_mode == "header":
            effective_is_le = header_is_le
        elif self._endian_mode == "little":
            effective_is_le = True
        elif self._endian_mode == "big":
            effective_is_le = False
        else:
            # endian_mode == "auto"
            effective_is_le = self._detect_16bit_endianness(header_is_le)

        effective_label = "little" if effective_is_le else "big"
        self._effective_endianness = effective_label
        self._endianness_overridden = effective_is_le != header_is_le

        if self._endianness_overridden and self._endian_mode == "auto":
            self._endianness_warning = (
                f"Bandera LittleEndian de cabecera SER invertida (típico de PIPP/FireCapture): "
                f"cabecera indica '{header_label}-endian' (LittleEndian={int(header_is_le)}), "
                f"pero el análisis espacial del primer frame favorece '{effective_label}-endian' "
                f"(variación media <u2={self._variation_little:.1f} vs >u2={self._variation_big:.1f} ADU). "
                f"Se aplicó lectura '{effective_label}-endian' sin modificar el archivo original."
            )
        elif self._endianness_overridden:
            self._endianness_warning = (
                f"Orden de bytes forzado manualmente por el usuario (endian_mode='{self._endian_mode}'): "
                f"cabecera indica '{header_label}-endian', se aplica '{effective_label}-endian'."
            )
        else:
            self._endianness_warning = None

        return np.dtype("<u2" if effective_is_le else ">u2")

    def _detect_16bit_endianness(self, header_is_le: bool) -> bool:
        if self._header.frame_count == 0:
            return header_is_le

        fh = self._require_open()
        fh.seek(SER_HEADER_SIZE)
        raw_first = fh.read(self._header.frame_size_bytes)
        if len(raw_first) != self._header.frame_size_bytes:
            return header_is_le

        var_le = _estimate_spatial_variation(
            raw_first,
            dtype=np.dtype("<u2"),
            frame_shape=self._header.frame_shape,
            is_bayer=self._header.color_id.is_bayer,
        )
        var_be = _estimate_spatial_variation(
            raw_first,
            dtype=np.dtype(">u2"),
            frame_shape=self._header.frame_shape,
            is_bayer=self._header.color_id.is_bayer,
        )
        self._variation_little = var_le
        self._variation_big = var_be

        var_header = var_le if header_is_le else var_be
        var_opposite = var_be if header_is_le else var_le

        if var_header > 0.0 and var_opposite < (var_header * _ENDIAN_OVERRIDE_RATIO_THRESHOLD):
            return not header_is_le
        return header_is_le

    @property
    def path(self) -> Path:
        """Ruta del archivo `.SER` abierto."""
        return self._path

    @property
    def header(self) -> SerHeader:
        """Cabecera inmutable del archivo `.SER`."""
        return self._header

    @property
    def endian_mode(self) -> EndianMode:
        """Modo de resolución de endianness 16-bit configurado."""
        return self._endian_mode

    @property
    def header_endianness(self) -> str:
        """Endianness declarado por la cabecera (``'little'``, ``'big'`` o ``'n/a'``)."""
        if self._header.pixel_depth_per_plane == 8:
            return "n/a"
        return "little" if self._header.little_endian else "big"

    @property
    def effective_endianness(self) -> str:
        """Endianness efectivamente aplicado al leer frames (``'little'``, ``'big'`` o ``'n/a'``)."""
        return self._effective_endianness

    @property
    def endianness_overridden(self) -> bool:
        """Indica si el orden de bytes efectivo difiere de la bandera de cabecera."""
        return self._endianness_overridden

    @property
    def endianness_warning(self) -> str | None:
        """Advertencia explícita cuando el orden efectivo difiere de la cabecera `.SER`."""
        return self._endianness_warning

    def get_endianness_diagnostics(self) -> dict[str, Any]:
        """Devuelve un resumen estructurado para trazabilidad en ``ProvenanceRecord``."""
        return {
            "endian_mode": self._endian_mode,
            "header_little_endian_flag": self._header.little_endian,
            "header_endianness": self.header_endianness,
            "effective_endianness": self._effective_endianness,
            "endianness_overridden": self._endianness_overridden,
            "endianness_warning": self._endianness_warning,
            "spatial_variation_little_adu": self._variation_little,
            "spatial_variation_big_adu": self._variation_big,
        }

    def __len__(self) -> int:
        return self._header.frame_count

    def __enter__(self) -> SerReader:
        self._require_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Cierra el descriptor de archivo de forma segura."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def _require_open(self) -> BinaryIO:
        if self._fh is None or self._fh.closed:
            raise ValueError("El SerReader está cerrado.")
        return self._fh

    def _decode_frame_bytes(self, raw: bytes) -> np.ndarray:
        frame = np.frombuffer(raw, dtype=self._frame_dtype).reshape(self._header.frame_shape)
        if self._header.pixel_depth_per_plane == 16:
            return np.asarray(frame, dtype=np.uint16).copy()
        return frame.copy()

    def get_frame(self, index: int) -> np.ndarray:
        """Lee y devuelve el frame ``index`` mediante acceso aleatorio (``seek``)."""
        fh = self._require_open()
        if index < 0 or index >= self._header.frame_count:
            raise IndexError(
                f"Índice de frame fuera de rango: {index} (total: {self._header.frame_count})."
            )

        frame_size = self._header.frame_size_bytes
        offset = SER_HEADER_SIZE + index * frame_size
        fh.seek(offset)
        raw = fh.read(frame_size)
        if len(raw) != frame_size:
            raise SerTruncatedError(
                f"Lectura incompleta del frame {index}: {len(raw)} de {frame_size} bytes."
            )
        return self._decode_frame_bytes(raw)

    def iter_frames(self, start: int = 0, stop: int | None = None) -> Iterator[np.ndarray]:
        """Itera en streaming por los frames en ``[start, stop)`` sin cargar el archivo en RAM."""
        fh = self._require_open()
        total = self._header.frame_count
        end = total if stop is None else stop

        if start < 0 or end < start or end > total:
            raise ValueError(
                f"Rango de frames inválido: start={start}, stop={end} (total={total})."
            )

        frame_size = self._header.frame_size_bytes
        fh.seek(SER_HEADER_SIZE + start * frame_size)

        for idx in range(start, end):
            raw = fh.read(frame_size)
            if len(raw) != frame_size:
                raise SerTruncatedError(
                    f"Lectura incompleta del frame {idx} durante streaming: "
                    f"{len(raw)} de {frame_size} bytes."
                )
            yield self._decode_frame_bytes(raw)

    def get_frame_timestamp(self, index: int) -> int | None:
        """Devuelve el timestamp UTC (en ticks `.SER`) del frame ``index``, o ``None``."""
        fh = self._require_open()
        if index < 0 or index >= self._header.frame_count:
            raise IndexError(
                f"Índice de frame fuera de rango: {index} (total: {self._header.frame_count})."
            )
        if not self._header.has_timestamps:
            return None

        offset = self._trailer_offset + index * _TIMESTAMP_STRUCT.size
        fh.seek(offset)
        raw = fh.read(_TIMESTAMP_STRUCT.size)
        if len(raw) != _TIMESTAMP_STRUCT.size:
            raise SerTruncatedError(
                f"Lectura incompleta del timestamp del frame {index}."
            )
        (ticks,) = _TIMESTAMP_STRUCT.unpack(raw)
        return int(ticks)
