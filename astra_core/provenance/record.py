"""Motor base de procedencia científica (Scientific Provenance).

Registra hashes SHA-256 calculados en streaming, metadatos del archivo original,
entorno de ejecución y la secuencia ordenada de operaciones aplicadas, con
exportación determinista a JSON.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from astra_core import __version__ as ASTRA_VERSION

DEFAULT_HASH_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def compute_sha256(path: Path | str, *, chunk_size: int = DEFAULT_HASH_CHUNK_SIZE) -> str:
    """Calcula el hash SHA-256 de un archivo en streaming por bloques.

    Nunca carga el archivo completo en memoria y abre siempre en modo solo lectura.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size debe ser mayor que 0, recibido: {chunk_size}")

    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment_info() -> dict[str, str]:
    """Recopila información básica del entorno de ejecución para reproducibilidad."""
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "numpy_version": np.__version__,
    }


@dataclass(frozen=True, slots=True)
class OperationStep:
    """Representa una operación registrada en el historial de procesamiento."""

    algorithm: str
    version: str
    parameters: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convierte el paso de operación a un diccionario serializable a JSON."""
        return {
            "algorithm": self.algorithm,
            "version": self.version,
            "parameters": dict(self.parameters),
            "warnings": list(self.warnings),
            "metrics": dict(self.metrics),
        }


@dataclass(slots=True)
class ProvenanceRecord:
    """Registro tipado de procedencia científica para una ejecución de ASTRA."""

    input_path: str
    input_name: str
    input_sha256: str
    astra_version: str = ASTRA_VERSION
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    input_metadata: dict[str, Any] = field(default_factory=dict)
    operations: list[OperationStep] = field(default_factory=list)
    environment: dict[str, str] = field(default_factory=collect_environment_info)

    @classmethod
    def from_input_file(
        cls,
        path: Path | str,
        *,
        input_metadata: dict[str, Any] | None = None,
        chunk_size: int = DEFAULT_HASH_CHUNK_SIZE,
    ) -> ProvenanceRecord:
        """Crea un registro de procedencia calculando el SHA-256 en streaming."""
        file_path = Path(path)
        sha256_hex = compute_sha256(file_path, chunk_size=chunk_size)
        return cls(
            input_path=file_path.as_posix(),
            input_name=file_path.name,
            input_sha256=sha256_hex,
            input_metadata=dict(input_metadata) if input_metadata is not None else {},
        )

    def add_operation(
        self,
        algorithm: str,
        version: str,
        *,
        parameters: dict[str, Any] | None = None,
        warnings: list[str] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> OperationStep:
        """Añade una operación al final de la lista ordenada de operaciones."""
        step = OperationStep(
            algorithm=algorithm,
            version=version,
            parameters=dict(parameters) if parameters is not None else {},
            warnings=list(warnings) if warnings is not None else [],
            metrics=dict(metrics) if metrics is not None else {},
        )
        self.operations.append(step)
        return step

    def to_dict(self) -> dict[str, Any]:
        """Devuelve una representación en diccionario lista para exportar a JSON."""
        return {
            "schema_version": "1.0",
            "astra_version": self.astra_version,
            "timestamp_utc": self.timestamp_utc,
            "input": {
                "path": self.input_path,
                "name": self.input_name,
                "sha256": self.input_sha256,
                "metadata": dict(self.input_metadata),
            },
            "operations": [step.to_dict() for step in self.operations],
            "environment": dict(self.environment),
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serializa el registro a JSON legible y determinista (claves ordenadas)."""
        return json.dumps(
            self.to_dict(),
            indent=indent,
            sort_keys=True,
            ensure_ascii=False,
        )

    def save_json(self, output_path: Path | str, *, indent: int = 2) -> Path:
        """Exporta el registro de procedencia a un archivo JSON derivado.

        Protege contra sobrescritura accidental del archivo de entrada original.
        """
        target = Path(output_path)
        if target.resolve() == Path(self.input_path).resolve():
            raise ValueError(
                "No se permite sobrescribir el archivo original con el JSON de procedencia."
            )

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=indent) + "\n", encoding="utf-8")
        return target
