"""Interfaz de línea de comandos (CLI) multiplataforma de ASTRA v0.1.

Utiliza únicamente ``argparse`` de la biblioteca estándar y consume
exclusivamente funciones científicas de ``astra_core``.

Uso:
    astra inspect <archivo.ser> [--hash]
    astra stack <archivo.ser> -o <salida> [--keep 25] [--metric sobel|laplacian]
                [--format tiff|fits] [--bit-depth 16|32]

También invocable con:
    python -m astra_core.cli ...
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from astra_core import __version__ as ASTRA_VERSION
from astra_core.io.ser import SER_HEADER_SIZE, SerError, SerReader, ser_ticks_to_datetime
from astra_core.planetary.quality import PipelineCancelledError
from astra_core.planetary.stack import run_planetary_pipeline
from astra_core.provenance.record import compute_sha256

_METRIC_ALIASES = {
    "sobel": "sobel_gradient_energy",
    "laplacian": "laplacian_variance",
}


def _format_size(num_bytes: int) -> str:
    mib = num_bytes / (1024 * 1024)
    return f"{num_bytes:,} B ({mib:.2f} MiB)"


def _cmd_inspect(args: argparse.Namespace) -> int:
    ser_path = Path(args.input)
    if not ser_path.is_file():
        print(f"Error: el archivo no existe: {ser_path}", file=sys.stderr)
        return 1

    file_size = ser_path.stat().st_size
    with SerReader(ser_path, endian_mode=args.endian) as reader:
        hdr = reader.header
        effective_endian = reader.effective_endianness
        endian_warning = reader.endianness_warning
        payload_bytes = hdr.frame_count * hdr.frame_size_bytes
        trailer_bytes = (hdr.frame_count * 8) if hdr.has_timestamps else 0
        estimated_bytes = SER_HEADER_SIZE + payload_bytes + trailer_bytes

        first_ts_iso: str | None = None
        last_ts_iso: str | None = None
        if hdr.has_timestamps and hdr.frame_count > 0:
            first_ticks = reader.get_frame_timestamp(0)
            last_ticks = reader.get_frame_timestamp(hdr.frame_count - 1)
            if first_ticks is not None:
                dt0 = ser_ticks_to_datetime(first_ticks)
                first_ts_iso = dt0.isoformat() if dt0 is not None else str(first_ticks)
            if last_ticks is not None:
                dt1 = ser_ticks_to_datetime(last_ticks)
                last_ts_iso = dt1.isoformat() if dt1 is not None else str(last_ticks)

    print(f"ASTRA {ASTRA_VERSION} — Inspección SER")
    print(f"Archivo:            {ser_path}")
    print(f"Tamaño en disco:    {_format_size(file_size)}")
    print(f"Tamaño esperado:    {_format_size(estimated_bytes)}")
    print(f"FileID:             {hdr.file_id}")
    print(f"LuID:               {hdr.lu_id}")
    print(f"ColorID:            {hdr.color_id.name} ({int(hdr.color_id)})")
    print(f"Dimensiones:        {hdr.image_width} x {hdr.image_height} px")
    print(f"Profundidad:        {hdr.pixel_depth_per_plane} bits/plano")
    print(f"Endianness cab.:    {'little-endian' if hdr.little_endian else 'big-endian'}")
    print(f"Endianness efect.:  {effective_endian} (modo={args.endian})")
    if endian_warning:
        print(f"ADVERTENCIA:        {endian_warning}")
    print(f"Frames:             {hdr.frame_count} ({_format_size(hdr.frame_size_bytes)} / frame)")
    print(f"Observador:         {hdr.observer or '-'}")
    print(f"Instrumento:        {hdr.instrument or '-'}")
    print(f"Telescopio:         {hdr.telescope or '-'}")
    print(f"Fecha UTC:          {hdr.date_time_utc_iso or hdr.date_time_utc}")
    print(f"Timestamps/frame:   {'Sí' if hdr.has_timestamps else 'No'}")
    if first_ts_iso and last_ts_iso:
        print(f"Rango timestamps:   {first_ts_iso} -> {last_ts_iso}")

    if args.hash:
        sha256_hex = compute_sha256(ser_path)
        print(f"SHA-256:            {sha256_hex}")

    return 0


def _make_console_progress_reporter():
    last_reported: dict[str, int] = {}

    def _report(stage: str, current: int, total: int, message: str) -> None:
        if total <= 0:
            print(f"[{stage}] {message}", flush=True)
            return
        pct = int((current * 100) / total)
        prev = last_reported.get(stage, -1)
        if current in (0, total) or pct >= prev + 20:
            last_reported[stage] = pct
            print(f"[{stage}] {pct:3d}% ({current}/{total}) - {message}", flush=True)

    return _report


def _cmd_stack(args: argparse.Namespace) -> int:
    ser_path = Path(args.input)
    if not ser_path.is_file():
        print(f"Error: el archivo no existe: {ser_path}", file=sys.stderr)
        return 1

    output_path = Path(args.output)
    quality_method = _METRIC_ALIASES[args.metric]

    print(
        f"ASTRA {ASTRA_VERSION} — Apilado Planetaria/Lunar\n"
        f"Entrada: {ser_path}\n"
        f"Parámetros: keep={args.keep}%, metric={quality_method}, "
        f"align={args.align}, ap_size={args.ap_size}, ap_overlap={args.ap_overlap}, "
        f"format={args.format}, bit_depth={args.bit_depth or 'auto'}",
        flush=True,
    )

    result = run_planetary_pipeline(
        ser_path=ser_path,
        output_path=output_path,
        keep_percent=args.keep,
        output_format=args.format,
        quality_method=quality_method,
        bit_depth=args.bit_depth,
        endian_mode=args.endian,
        alignment_mode=args.align,
        ap_size=args.ap_size,
        ap_overlap=args.ap_overlap,
        color_balance=args.color_balance,
        progress_callback=_make_console_progress_reporter(),
    )

    timings = result.stage_timings
    print("\n--- Resumen de ejecución ---")
    if result.endianness_warning:
        print(f"ADVERTENCIA:        {result.endianness_warning}")
    if result.channel_order_converted:
        print(f"Canales:            {result.channel_order_converted}")
    if result.color_balance is not None and result.color_balance.applied:
        cb = result.color_balance
        print(
            f"Balance de color:   {cb.mode} "
            f"(R={cb.gain_r:.3f}, G={cb.gain_g:.3f}, B={cb.gain_b:.3f})"
        )
    if result.multipoint_diagnostics is not None:
        mp = result.multipoint_diagnostics
        print(
            f"Multipunto (APs):   {mp.active_ap_count}/{mp.total_grid_aps} activos "
            f"(size={mp.ap_size}, overlap={mp.ap_overlap:.2f}, "
            f"despl. medio={mp.mean_local_shift_px:.2f} px, máx={mp.max_local_shift_px:.2f} px, "
            f"rechazados={mp.rejected_local_shifts})"
        )
    print(f"Frames totales:     {result.selection.total_frames}")
    print(f"Frames apilados:    {result.selection.selected_count} ({result.selection.keep_percent:.1f}%)")
    print(f"Frames descartados: {result.selection.discarded_count}")
    print(f"Frame referencia:   #{result.selection.reference_index}")
    print(
        "Tiempos (s):        "
        f"hash={timings.get('hash', 0.0):.3f}, "
        f"calidad={timings.get('quality', 0.0):.3f}, "
        f"alineación+apilado={timings.get('align_stack', 0.0):.3f}, "
        f"exportación={timings.get('export', 0.0):.3f}, "
        f"total={timings.get('total', 0.0):.3f}"
    )
    print(f"Imagen derivada:    {result.output_path}")
    print(f"Procedencia JSON:   {result.provenance_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="astra",
        description="ASTRA — CLI científica para inspección y apilado Planetaria/Lunar v0.1.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ASTRA {ASTRA_VERSION}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Muestra metadatos completos de un archivo .SER en modo solo lectura.",
    )
    inspect_parser.add_argument("input", help="Ruta al archivo .SER de entrada.")
    inspect_parser.add_argument(
        "--hash",
        action="store_true",
        help="Calcula y muestra el hash SHA-256 en streaming del archivo.",
    )
    inspect_parser.add_argument(
        "--endian",
        choices=("auto", "header", "little", "big"),
        default="auto",
        help="Política de endianness 16-bit (por defecto: auto).",
    )
    inspect_parser.set_defaults(func=_cmd_inspect)

    stack_parser = subparsers.add_parser(
        "stack",
        help="Ejecuta el pipeline Planetaria/Lunar v0.1 en streaming y exporta salida + procedencia.",
    )
    stack_parser.add_argument("input", help="Ruta al archivo .SER de entrada.")
    stack_parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Ruta del archivo de salida derivado (.tiff/.fits).",
    )
    stack_parser.add_argument(
        "--keep",
        type=float,
        default=25.0,
        help="Porcentaje de mejores frames a apilar en (0, 100] (por defecto: 25).",
    )
    stack_parser.add_argument(
        "--metric",
        choices=("sobel", "laplacian"),
        default="sobel",
        help="Métrica clásica de nitidez (por defecto: sobel).",
    )
    stack_parser.add_argument(
        "--format",
        choices=("tiff", "fits"),
        default="tiff",
        help="Formato de exportación derivada (por defecto: tiff).",
    )
    stack_parser.add_argument(
        "--bit-depth",
        type=int,
        choices=(16, 32),
        default=None,
        help="Profundidad de salida en bits (16 o 32; por defecto 16 para TIFF, 32 para FITS).",
    )
    stack_parser.add_argument(
        "--endian",
        choices=("auto", "header", "little", "big"),
        default="auto",
        help="Política de endianness 16-bit (por defecto: auto).",
    )
    stack_parser.add_argument(
        "--align",
        choices=("global", "multipoint"),
        default="global",
        help="Modo de alineación: global FFT o multipunto por APs (por defecto: global).",
    )
    stack_parser.add_argument(
        "--ap-size",
        type=int,
        default=128,
        help="Tamaño del parche AP en píxeles para modo multipoint (por defecto: 128).",
    )
    stack_parser.add_argument(
        "--ap-overlap",
        type=float,
        default=0.5,
        help="Solapamiento entre APs en [0.0, 0.9) para modo multipoint (por defecto: 0.5).",
    )
    stack_parser.add_argument(
        "--color-balance",
        choices=("none", "auto_neutral"),
        default="none",
        help="Balance lineal de canales RGB opcional (por defecto: none).",
    )
    stack_parser.set_defaults(func=_cmd_stack)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Punto de entrada principal de la CLI de ASTRA."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except PipelineCancelledError as exc:
        print(f"Operación cancelada: {exc}", file=sys.stderr)
        return 130
    except KeyboardInterrupt:
        print("\nOperación interrumpida por el usuario.", file=sys.stderr)
        return 130
    except (SerError, ValueError, ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
