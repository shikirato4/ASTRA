"""Pruebas de arquitectura para garantizar la separación estricta motor-interfaz.

Regla (AGENTS.md §2):
- ``astra_core/`` es motor científico puro.
- Prohibido importar ``PySide6`` o cualquier módulo de ``astra_ui/`` dentro de ``astra_core/``.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

FORBIDDEN_ROOT_MODULES = frozenset({"PySide6", "astra_ui"})
REPO_ROOT = Path(__file__).resolve().parent.parent
ASTRA_CORE_DIR = REPO_ROOT / "astra_core"


def _iter_core_python_files() -> list[Path]:
    """Devuelve todos los archivos .py dentro de astra_core/ ordenados de forma determinista."""
    return sorted(ASTRA_CORE_DIR.rglob("*.py"))


def _extract_imported_roots(source_path: Path) -> set[str]:
    """Extrae los nombres raíz de todos los módulos importados en un archivo Python."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    imported: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.split(".")[0])

    return imported


def test_astra_core_has_no_forbidden_static_imports() -> None:
    """Verifica por AST que ningún archivo en astra_core importa PySide6 ni astra_ui."""
    core_files = _iter_core_python_files()
    assert core_files, f"No se encontraron archivos Python en {ASTRA_CORE_DIR}"

    violations: list[str] = []
    for py_file in core_files:
        imported_roots = _extract_imported_roots(py_file)
        forbidden_found = sorted(imported_roots & FORBIDDEN_ROOT_MODULES)
        if forbidden_found:
            rel_path = py_file.relative_to(REPO_ROOT).as_posix()
            violations.append(f"{rel_path}: {', '.join(forbidden_found)}")

    assert not violations, (
        "Se detectaron importaciones prohibidas en astra_core:\n" + "\n".join(violations)
    )


def test_astra_core_subpackages_import_without_ui_dependencies() -> None:
    """Verifica en un intérprete limpio que importar astra_core no carga PySide6 ni astra_ui."""
    check_code = (
        "import importlib, sys; "
        "mods = ('astra_core', 'astra_core.io', 'astra_core.planetary', "
        "'astra_core.provenance', 'astra_core.cli'); "
        "[importlib.import_module(m) for m in mods]; "
        "bad = [m for m in sys.modules if m.split('.')[0] in {'PySide6', 'astra_ui'}]; "
        "assert not bad, f'Módulos prohibidos cargados: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Falló la verificación aislada de importación de astra_core:\n{proc.stderr}"
    )
