"""Punto de entrada de la aplicación de escritorio ASTRA (PySide6).

Uso:
    astra-ui
    python -m astra_ui.app
    python -m astra_ui.app --version
    python -m astra_ui.app --self-check
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

import astra_core
import astra_ui
from astra_core import __version__ as ASTRA_VERSION
from astra_ui.main_window import DARK_STYLESHEET, AstraMainWindow


def get_resource_base_dir() -> Path:
    """Devuelve la ruta base de recursos tanto en desarrollo como empaquetado (PyInstaller)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent.parent


def get_app_icon_path() -> Path:
    """Devuelve la ruta al ícono oficial ``astra_icon.ico``."""
    return get_resource_base_dir() / "docs" / "assets" / "astra_icon.ico"


def get_app_icon() -> QIcon:
    """Carga el ``QIcon`` de ASTRA si el archivo de recurso existe."""
    icon_path = get_app_icon_path()
    if icon_path.is_file():
        return QIcon(str(icon_path))
    return QIcon()


def _set_windows_app_user_model_id() -> None:
    """Registra el AppUserModelID en Windows para mostrar el ícono propio en la barra de tareas."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(  # type: ignore[attr-defined]
            f"ASTRA.AstrophotographyEngine.{ASTRA_VERSION}"
        )
    except Exception:
        pass


def create_application(argv: Sequence[str] | None = None) -> QApplication:
    """Crea o reutiliza la instancia de ``QApplication`` con el tema oscuro de ASTRA."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing

    _set_windows_app_user_model_id()

    args = list(sys.argv if argv is None else argv)
    app = QApplication(args)
    app.setApplicationName("ASTRA")
    app.setApplicationVersion(ASTRA_VERSION)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLESHEET)

    icon = get_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    return app


def _parse_app_flags(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_known_args(list(argv))


def main(argv: Sequence[str] | None = None) -> int:
    """Lanza la ventana principal de ASTRA o ejecuta ``--version`` / ``--self-check``."""
    raw_args = list(sys.argv[1:] if argv is None else argv)
    flags, qt_args = _parse_app_flags(raw_args)

    if flags.version:
        print(f"ASTRA {ASTRA_VERSION}")
        return 0

    app = create_application([sys.argv[0], *qt_args])
    window = AstraMainWindow()
    icon = get_app_icon()
    if not icon.isNull():
        window.setWindowIcon(icon)

    if flags.self_check:
        assert astra_core.__version__ == astra_ui.__version__ == ASTRA_VERSION
        assert get_resource_base_dir().exists()
        assert get_app_icon_path().is_file()
        window.close()
        app.processEvents()
        print(f"ASTRA {ASTRA_VERSION} self-check OK")
        return 0

    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
