# -*- mode: python ; coding: utf-8 -*-
"""Spec reproducible de PyInstaller para generar ASTRA-<version>-win64.exe."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(SPECPATH).resolve().parent
INIT_FILE = REPO_ROOT / "astra_core" / "__init__.py"
VERSION_MATCH = re.search(
    r'__version__\s*=\s*"([^"]+)"',
    INIT_FILE.read_text(encoding="utf-8"),
)
if not VERSION_MATCH:
    raise RuntimeError(f"No se pudo leer __version__ desde {INIT_FILE}")

ASTRA_VERSION = VERSION_MATCH.group(1)
EXE_NAME = f"ASTRA-{ASTRA_VERSION}-win64"
ICON_FILE = REPO_ROOT / "docs" / "assets" / "astra_icon.ico"

EXCLUDES = [
    "tkinter",
    "_tkinter",
    "matplotlib",
    "pytest",
    "_pytest",
    "unittest",
    "scipy",
    "astropy",
    "IPython",
    "jupyter",
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtGraphsWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebSockets",
]

HIDDEN_IMPORTS = [
    "astra_core",
    "astra_core.io.ser",
    "astra_core.io.load",
    "astra_core.io.export",
    "astra_core.planetary.quality",
    "astra_core.planetary.align",
    "astra_core.planetary.multipoint",
    "astra_core.planetary.drizzle",
    "astra_core.planetary.color",
    "astra_core.planetary.develop",
    "astra_core.planetary.stack",
    "astra_core.planetary.pipeline",
    "astra_core.provenance.record",
    "tifffile",
]

a = Analysis(
    [str(REPO_ROOT / "astra_ui" / "app.py")],
    pathex=[str(REPO_ROOT)],
    binaries=[],
    datas=[(str(ICON_FILE), "docs/assets")],
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name=EXE_NAME,
    icon=str(ICON_FILE),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
)
