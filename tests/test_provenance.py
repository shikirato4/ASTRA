"""Pruebas unitarias para el motor de procedencia científica (`astra_core.provenance`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from astra_core import __version__ as ASTRA_VERSION
from astra_core.provenance import OperationStep, ProvenanceRecord, compute_sha256


def test_compute_sha256_streaming_matches_hashlib(tmp_path: Path) -> None:
    sample_file = tmp_path / "capture.bin"
    payload = b"ASTRA-scientific-data-" * 500
    sample_file.write_bytes(payload)

    expected = hashlib.sha256(payload).hexdigest()
    assert compute_sha256(sample_file) == expected
    # Verificar reproducibilidad con tamaño de bloque pequeño (streaming multi-bloque)
    assert compute_sha256(sample_file, chunk_size=13) == expected

    with pytest.raises(ValueError):
        compute_sha256(sample_file, chunk_size=0)


def test_provenance_record_creation_and_json_export(tmp_path: Path) -> None:
    input_file = tmp_path / "moon_capture.ser"
    input_file.write_bytes(b"simulated-original-capture-bytes")
    original_hash = compute_sha256(input_file)

    record = ProvenanceRecord.from_input_file(
        input_file,
        input_metadata={"format": "SER", "frame_count": 120, "width": 640, "height": 480},
    )
    step = record.add_operation(
        algorithm="ser_stream_inspect",
        version="0.1.0-alpha.1",
        parameters={"mode": "read_only"},
        warnings=["Sin timestamps por frame"],
        metrics={"frames_read": 120},
    )

    assert isinstance(step, OperationStep)
    assert record.astra_version == ASTRA_VERSION
    assert record.input_sha256 == original_hash
    assert record.input_name == "moon_capture.ser"

    json_path = tmp_path / "outputs" / "moon_capture.provenance.json"
    saved = record.save_json(json_path)
    assert saved == json_path
    assert json_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == "1.0"
    assert parsed["astra_version"] == ASTRA_VERSION
    assert parsed["input"]["sha256"] == original_hash
    assert parsed["input"]["name"] == "moon_capture.ser"
    assert parsed["input"]["metadata"]["frame_count"] == 120
    assert len(parsed["operations"]) == 1
    assert parsed["operations"][0]["algorithm"] == "ser_stream_inspect"
    assert parsed["operations"][0]["parameters"] == {"mode": "read_only"}
    assert parsed["operations"][0]["warnings"] == ["Sin timestamps por frame"]
    assert "python_version" in parsed["environment"]
    assert "numpy_version" in parsed["environment"]

    # Exportación determinista y preservación del archivo original
    assert record.to_json() == record.to_json()
    assert compute_sha256(input_file) == original_hash


def test_provenance_save_json_refuses_to_overwrite_original(tmp_path: Path) -> None:
    input_file = tmp_path / "original.ser"
    input_file.write_bytes(b"immutable-raw-data")
    record = ProvenanceRecord.from_input_file(input_file)

    with pytest.raises(ValueError):
        record.save_json(input_file)

    assert input_file.read_bytes() == b"immutable-raw-data"
