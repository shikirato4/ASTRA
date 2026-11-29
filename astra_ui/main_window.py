"""Ventana principal de ASTRA v0.1 con modos ASTRA Guided y ASTRA Laboratory.

Ambos modos consumen exclusivamente el motor científico ``astra_core`` sin
duplicar lógica de procesamiento.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from astra_core import __version__ as ASTRA_VERSION
from astra_core.io.load import load_stacked_image
from astra_core.io.ser import SerColorId, SerError, SerHeader, SerReader
from astra_core.planetary.drizzle import (
    DEFAULT_DRIZZLE_PIXFRAC,
    DrizzleMetrics,
    compute_drizzle_output_shape,
    estimate_drizzle_memory_bytes,
)
from astra_core.planetary.multipoint import recommend_ap_size
from astra_ui.viewer import ComparisonViewer, ConfidenceMapViewer
from astra_ui.worker import PipelineJobConfig, PipelineOutcome, PipelineWorker

_RAM_WARNING_THRESHOLD_BYTES = 2 * 1024 * 1024 * 1024  # 2.0 GiB

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0f141c;
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", "Ubuntu", sans-serif;
    font-size: 13px;
}
QFrame#topBar {
    background-color: #131a24;
    border-bottom: 1px solid #243041;
}
QFrame#cardFrame {
    background-color: #161e2a;
    border: 1px solid #253244;
    border-radius: 8px;
}
QLabel#brandTitle {
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #f0f6fc;
    background: transparent;
}
QLabel#versionBadge {
    background-color: #1f2d40;
    color: #7cc0ff;
    border: 1px solid #2f4663;
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#sectionTitle, QLabel#paneTitle {
    font-size: 14px;
    font-weight: 600;
    color: #d6e4f0;
    background: transparent;
}
QLabel#mutedNotice {
    color: #93a4ba;
    font-size: 12px;
    background: transparent;
}
QLabel#warningNotice {
    color: #ffcf70;
    background-color: #2b2212;
    border: 1px solid #6b4f1d;
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 12px;
}
QLabel#monoValue {
    font-family: "Cascadia Code", "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 12px;
    color: #9fd0ff;
    background: transparent;
}
QLabel#imageCanvas {
    background-color: #090d12;
    color: #6d7f96;
}
QPushButton {
    background-color: #212d3d;
    color: #e6edf3;
    border: 1px solid #324359;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2b3a4f;
    border-color: #466184;
}
QPushButton:disabled {
    background-color: #18202b;
    color: #5d6c80;
    border-color: #222d3b;
}
QPushButton#primaryBtn {
    background-color: #2b7de9;
    border: 1px solid #4893f7;
    color: #ffffff;
    font-weight: 600;
    padding: 9px 16px;
}
QPushButton#primaryBtn:hover {
    background-color: #3a8bf4;
}
QPushButton#primaryBtn:disabled {
    background-color: #1d3a5c;
    border-color: #24476e;
    color: #7d96b3;
}
QPushButton#cancelBtn {
    background-color: #4a1e24;
    border: 1px solid #7d2e38;
    color: #ffd6db;
    font-weight: 600;
}
QPushButton#cancelBtn:hover {
    background-color: #61262e;
}
QPushButton#modeBtn {
    background-color: #18212e;
    border: 1px solid #2b3a4e;
    color: #9eb0c7;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton#modeBtn:checked {
    background-color: #235390;
    border: 1px solid #4e97f5;
    color: #ffffff;
}
QPushButton[presetButton="true"]:checked {
    background-color: #2b4162;
    border: 1px solid #58a6ff;
    color: #ffffff;
    font-weight: 600;
}
QPushButton[presetButton="true"]:checked:hover {
    background-color: #344e75;
    border-color: #79b8ff;
}
QLineEdit, QComboBox, QDoubleSpinBox, QPlainTextEdit, QTreeWidget, QTableWidget {
    background-color: #101721;
    color: #e6edf3;
    border: 1px solid #2b3a4e;
    border-radius: 6px;
    padding: 5px 8px;
}
QHeaderView::section {
    background-color: #1a2433;
    color: #b7c6da;
    border: 1px solid #253244;
    padding: 5px;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #253244;
    border-radius: 6px;
    background-color: #121923;
    padding: 8px;
}
QTabBar::tab {
    background-color: #161f2c;
    color: #93a4ba;
    border: 1px solid #253244;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 14px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background-color: #1f2c3d;
    color: #f0f6fc;
    font-weight: 600;
}
QProgressBar {
    background-color: #101721;
    border: 1px solid #2b3a4e;
    border-radius: 6px;
    text-align: center;
    color: #e6edf3;
    height: 20px;
}
QProgressBar::chunk {
    background-color: #2b7de9;
    border-radius: 5px;
}
QScrollArea#leftScrollArea {
    background-color: transparent;
    border: none;
}
QScrollBar:vertical {
    background-color: #0f141c;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background-color: #2a374a;
    border-radius: 5px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background-color: #3a4d66;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
"""


@dataclass(frozen=True, slots=True)
class GuidedPreset:
    """Preset documentado para ASTRA Guided."""

    key: str
    label: str
    keep_percent: float
    description: str


GUIDED_PRESETS: tuple[GuidedPreset, ...] = (
    GuidedPreset(
        key="conservative",
        label="Conservador (15%)",
        keep_percent=15.0,
        description=(
            "Selecciona únicamente el 15% de frames más nítidos (Sobel). "
            "Recomendado cuando el seeing atmosférico es variable y se prioriza nitidez en detalles finos."
        ),
    ),
    GuidedPreset(
        key="balanced",
        label="Equilibrado (25%)",
        keep_percent=25.0,
        description=(
            "Equilibrio clásico entre nitidez y reducción de ruido (25% mejores frames, TIFF 16-bit sin pérdidas). "
            "Punto de partida recomendado para planetaria y lunar."
        ),
    ),
    GuidedPreset(
        key="high_snr",
        label="Alta señal (40%)",
        keep_percent=40.0,
        description=(
            "Apila el 40% de frames para maximizar la relación señal/ruido (SNR). "
            "Útil con seeing estable o capturas tenues que toleran mayor integración."
        ),
    ),
)

_STAGE_LABELS = {
    "hash": "SHA-256 (streaming)",
    "quality": "Evaluación de calidad",
    "align_stack": "Alineación FFT y apilado",
    "export": "Exportación y procedencia",
}


def _populate_json_tree(parent: QTreeWidgetItem | QTreeWidget, value: Any, key: str = "") -> None:
    """Construye recursivamente el visor estructurado del JSON de procedencia."""
    if isinstance(value, dict):
        node = QTreeWidgetItem(parent, [key, f"{{{len(value)} campos}}"]) if key else None
        target = node if node is not None else parent
        for child_key, child_val in value.items():
            _populate_json_tree(target, child_val, str(child_key))
        if node is not None:
            node.setExpanded(key in ("input", "environment"))
    elif isinstance(value, list):
        node = QTreeWidgetItem(parent, [key, f"[{len(value)} elementos]"])
        # Limitar expansión visual de listas muy largas en el árbol (el JSON completo está abajo)
        preview_limit = 25
        for idx, item in enumerate(value[:preview_limit]):
            _populate_json_tree(node, item, f"[{idx}]")
        if len(value) > preview_limit:
            QTreeWidgetItem(node, ["...", f"({len(value) - preview_limit} elementos adicionales en el JSON)"])
    else:
        QTreeWidgetItem(parent, [key, str(value)])


class AstraMainWindow(QMainWindow):
    """Ventana principal de escritorio de ASTRA v0.1 (Guided + Laboratory)."""

    MODE_GUIDED = "guided"
    MODE_LABORATORY = "laboratory"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        major_minor = ".".join(ASTRA_VERSION.split(".")[:2])
        self.setWindowTitle(f"ASTRA {ASTRA_VERSION} — Planetaria / Lunar v{major_minor}")
        self.setMinimumSize(920, 620)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            init_w = max(920, min(1360, int(avail.width() * 0.88)))
            init_h = max(620, min(860, int(avail.height() * 0.88)))
            self.resize(init_w, init_h)
        else:
            self.resize(1280, 820)

        self._current_mode = self.MODE_GUIDED
        self._ser_path: Path | None = None
        self._header: SerHeader | None = None
        self._suggested_ap_size: int = 128
        self._worker: PipelineWorker | None = None
        self._run_started_at: float | None = None
        self._last_outcome: PipelineOutcome | None = None
        self._last_confidence_map: np.ndarray | None = None
        self._last_drizzle_metrics: DrizzleMetrics | None = None

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(100)
        self._elapsed_timer.timeout.connect(self._update_elapsed_label)

        self._build_ui()
        self.set_mode(self.MODE_GUIDED)

    @property
    def current_mode(self) -> str:
        return self._current_mode

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 1. Barra superior con marca y selector visible Guided / Laboratory
        top_bar = QFrame()
        top_bar.setObjectName("topBar")
        self.top_bar = top_bar
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(12, 8, 12, 8)
        top_layout.setSpacing(10)

        brand_label = QLabel("ASTRA")
        brand_label.setObjectName("brandTitle")
        top_layout.addWidget(brand_label)

        version_badge = QLabel(f"v{ASTRA_VERSION}")
        version_badge.setObjectName("versionBadge")
        top_layout.addWidget(version_badge)

        major_minor = ".".join(ASTRA_VERSION.split(".")[:2])
        subtitle = QLabel(f"Motor científico Planetaria / Lunar v{major_minor}")
        subtitle.setObjectName("mutedNotice")
        subtitle.setMinimumWidth(0)
        subtitle.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top_layout.addWidget(subtitle, 1)

        mode_label = QLabel("Modo:")
        mode_label.setObjectName("mutedNotice")
        top_layout.addWidget(mode_label)

        self.guided_mode_btn = QPushButton("ASTRA Guided")
        self.guided_mode_btn.setObjectName("modeBtn")
        self.guided_mode_btn.setCheckable(True)
        self.guided_mode_btn.clicked.connect(lambda: self.set_mode(self.MODE_GUIDED))

        self.lab_mode_btn = QPushButton("ASTRA Laboratory")
        self.lab_mode_btn.setObjectName("modeBtn")
        self.lab_mode_btn.setCheckable(True)
        self.lab_mode_btn.clicked.connect(lambda: self.set_mode(self.MODE_LABORATORY))

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self.guided_mode_btn)
        self._mode_group.addButton(self.lab_mode_btn)

        top_layout.addWidget(self.guided_mode_btn)
        top_layout.addWidget(self.lab_mode_btn)
        main_layout.addWidget(top_bar)

        # 2. Cuerpo principal dividido (Panel izquierdo de flujo/parámetros + Área derecha de resultados)
        body_container = QWidget()
        body_layout = QVBoxLayout(body_container)
        body_layout.setContentsMargins(14, 14, 14, 14)
        body_layout.setSpacing(12)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)

        # Panel izquierdo envuelto en QScrollArea limpio y responsivo
        self.left_scroll = QScrollArea()
        self.left_scroll.setObjectName("leftScrollArea")
        self.left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.left_scroll.setWidgetResizable(True)
        self.left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.left_scroll.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        self.left_panel = QWidget()
        self.left_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        left_layout = QVBoxLayout(self.left_panel)
        left_layout.setContentsMargins(0, 0, 6, 8)
        left_layout.setSpacing(10)

        self.mode_stack = QStackedWidget()
        self.mode_stack.addWidget(self._build_guided_panel())
        self.mode_stack.addWidget(self._build_laboratory_panel())
        left_layout.addWidget(self.mode_stack)

        # Conectar señales de presets solo después de construir Guided y Laboratory
        for preset in GUIDED_PRESETS:
            radio = self._preset_radios[preset.key]
            radio.toggled.connect(
                lambda checked, p=preset: self._on_preset_selected(p) if checked else None
            )
        self._preset_radios["balanced"].setChecked(True)

        # Tarjeta compartida de progreso, tiempo y cancelación
        left_layout.addWidget(self._build_progress_card())
        left_layout.addStretch(1)

        self.left_scroll.setWidget(self.left_panel)
        min_left_w = max(340, self.left_panel.minimumSizeHint().width() + 18)
        self.left_scroll.setMinimumWidth(min_left_w)
        self.main_splitter.addWidget(self.left_scroll)

        # Área derecha con pestañas: Comparación, Mapa de confianza, Inspección SER + Calidad, Procedencia JSON
        self.workspace_tabs = QTabWidget()
        self.viewer = ComparisonViewer()
        self.viewer.provenance_updated.connect(self._populate_provenance_views)
        self.confidence_viewer = ConfidenceMapViewer()
        self.workspace_tabs.addTab(self.viewer, "Comparación Antes / Después")
        self.workspace_tabs.addTab(self.confidence_viewer, "Mapa de confianza")
        self.workspace_tabs.addTab(self._build_inspector_tab(), "Inspección .SER y Calidad")
        self.workspace_tabs.addTab(self._build_provenance_tab(), "Procedencia científica (JSON)")

        self.main_splitter.addWidget(self.workspace_tabs)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        init_left = max(380, min_left_w)
        self.main_splitter.setSizes([init_left, max(540, self.width() - init_left)])
        self.main_splitter.splitterMoved.connect(lambda _p, _i: self.viewer._refresh_zoom())
        body_layout.addWidget(self.main_splitter, 1)

        main_layout.addWidget(body_container, 1)

    def _build_guided_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Paso 1: Selección de archivo .SER
        step1 = QFrame()
        step1.setObjectName("cardFrame")
        s1_layout = QVBoxLayout(step1)
        s1_layout.setSpacing(8)
        s1_title = QLabel("Paso 1 · Seleccionar captura .SER")
        s1_title.setObjectName("sectionTitle")
        s1_layout.addWidget(s1_title)

        file_row = QHBoxLayout()
        file_row.setSpacing(6)
        self.guided_ser_edit = QLineEdit()
        self.guided_ser_edit.setPlaceholderText("Selecciona un archivo .SER...")
        self.guided_ser_edit.setReadOnly(True)
        self.guided_ser_edit.setMinimumWidth(0)
        self.guided_ser_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        file_row.addWidget(self.guided_ser_edit, 1)

        self.guided_browse_btn = QPushButton("Explorar...")
        self.guided_browse_btn.clicked.connect(self._browse_ser_file)
        file_row.addWidget(self.guided_browse_btn)
        s1_layout.addLayout(file_row)

        self.guided_file_info = QLabel("Ningún archivo cargado. El archivo .SER original nunca se modifica.")
        self.guided_file_info.setObjectName("mutedNotice")
        self.guided_file_info.setWordWrap(True)
        self.guided_file_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        s1_layout.addWidget(self.guided_file_info)

        self.guided_open_stack_btn = QPushButton("Abrir apilado (TIFF/FITS)...")
        self.guided_open_stack_btn.setToolTip(
            "Carga un apilado existente directamente en el visor de Revelado sin re-apilar."
        )
        self.guided_open_stack_btn.clicked.connect(self._browse_stacked_image)
        s1_layout.addWidget(self.guided_open_stack_btn)
        layout.addWidget(step1)

        # Paso 2: Elegir preset documentado
        step2 = QFrame()
        step2.setObjectName("cardFrame")
        s2_layout = QVBoxLayout(step2)
        s2_layout.setSpacing(8)
        s2_title = QLabel("Paso 2 · Elegir preset documentado")
        s2_title.setObjectName("sectionTitle")
        s2_layout.addWidget(s2_title)

        self._preset_group = QButtonGroup(self)
        self._preset_radios: dict[str, QRadioButton] = {}
        for preset in GUIDED_PRESETS:
            radio = QRadioButton(preset.label)
            self._preset_group.addButton(radio)
            self._preset_radios[preset.key] = radio
            s2_layout.addWidget(radio)

        self.preset_desc_label = QLabel()
        self.preset_desc_label.setObjectName("mutedNotice")
        self.preset_desc_label.setWordWrap(True)
        self.preset_desc_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        s2_layout.addWidget(self.preset_desc_label)

        # Opciones compactas de Fase 2 en Guided (textos cortos para no empujar el ancho mínimo)
        self.guided_multipoint_cb = QCheckBox("Alineación multipunto (APs)")
        self.guided_multipoint_cb.setChecked(False)
        s2_layout.addWidget(self.guided_multipoint_cb)

        self.guided_ap_hint = QLabel("Tamaño de AP sugerido según resolución: 128 px.")
        self.guided_ap_hint.setObjectName("mutedNotice")
        self.guided_ap_hint.setWordWrap(True)
        self.guided_ap_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        s2_layout.addWidget(self.guided_ap_hint)

        self.guided_color_balance_cb = QCheckBox("Balance de color neutro automático")
        self.guided_color_balance_cb.setChecked(False)
        s2_layout.addWidget(self.guided_color_balance_cb)

        cb_note = QLabel(
            "Opcional (útil para tintes de PIPP/RAW). Ganancias RGB registradas en .provenance.json."
        )
        cb_note.setObjectName("mutedNotice")
        cb_note.setWordWrap(True)
        cb_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        s2_layout.addWidget(cb_note)

        # Superresolución (Drizzle) compacta en Guided (pixfrac=0.75, fill_holes=False)
        drizzle_row = QHBoxLayout()
        drizzle_row.setSpacing(6)
        drizzle_lbl = QLabel("Superresolución:")
        drizzle_row.addWidget(drizzle_lbl)
        self.guided_drizzle_combo = QComboBox()
        self.guided_drizzle_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.guided_drizzle_combo.setMinimumContentsLength(10)
        self.guided_drizzle_combo.setMinimumWidth(0)
        self.guided_drizzle_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.guided_drizzle_combo.addItem("1.0× (Nativo)", 1.0)
        self.guided_drizzle_combo.addItem("1.5× (Drizzle)", 1.5)
        self.guided_drizzle_combo.addItem("2.0× (Drizzle)", 2.0)
        self.guided_drizzle_combo.currentIndexChanged.connect(self._on_guided_drizzle_changed)
        drizzle_row.addWidget(self.guided_drizzle_combo, 1)
        s2_layout.addLayout(drizzle_row)

        self.guided_drizzle_ram_label = QLabel("")
        self.guided_drizzle_ram_label.setObjectName("mutedNotice")
        self.guided_drizzle_ram_label.setWordWrap(True)
        self.guided_drizzle_ram_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.guided_drizzle_ram_label.setVisible(False)
        s2_layout.addWidget(self.guided_drizzle_ram_label)

        # Ruta de salida derivada sugerida
        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        self.guided_output_edit = QLineEdit()
        self.guided_output_edit.setPlaceholderText("Archivo de salida derivado (.tiff)")
        self.guided_output_edit.setMinimumWidth(0)
        self.guided_output_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.guided_output_edit.textChanged.connect(self._sync_output_from_guided)
        out_row.addWidget(self.guided_output_edit, 1)

        self.guided_out_btn = QPushButton("Salida...")
        self.guided_out_btn.clicked.connect(self._browse_output_file)
        out_row.addWidget(self.guided_out_btn)
        s2_layout.addLayout(out_row)

        layout.addWidget(step2)

        # Paso 3: Procesar y comparar
        step3 = QFrame()
        step3.setObjectName("cardFrame")
        s3_layout = QVBoxLayout(step3)
        s3_layout.setSpacing(8)
        s3_title = QLabel("Paso 3 · Procesar y comparar")
        s3_title.setObjectName("sectionTitle")
        s3_layout.addWidget(s3_title)

        s3_hint = QLabel(
            "Ejecuta el mismo motor científico determinista que ASTRA Laboratory: "
            "evaluación Sobel en streaming, alineación FFT con ventana Hann, apilado float64 "
            "y registro completo de procedencia científica (.provenance.json)."
        )
        s3_hint.setObjectName("mutedNotice")
        s3_hint.setWordWrap(True)
        s3_hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        s3_layout.addWidget(s3_hint)

        self.guided_run_btn = QPushButton("Procesar y comparar")
        self.guided_run_btn.setObjectName("primaryBtn")
        self.guided_run_btn.clicked.connect(self._start_pipeline)
        s3_layout.addWidget(self.guided_run_btn)
        layout.addWidget(step3)

        layout.addStretch(1)
        return panel

    def _build_laboratory_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Archivos
        io_card = QFrame()
        io_card.setObjectName("cardFrame")
        io_layout = QVBoxLayout(io_card)
        io_layout.setSpacing(8)
        io_title = QLabel("Entrada / Salida derivada")
        io_title.setObjectName("sectionTitle")
        io_layout.addWidget(io_title)

        in_row = QHBoxLayout()
        in_row.setSpacing(6)
        self.lab_ser_edit = QLineEdit()
        self.lab_ser_edit.setPlaceholderText("Archivo .SER original (solo lectura)...")
        self.lab_ser_edit.setReadOnly(True)
        self.lab_ser_edit.setMinimumWidth(0)
        self.lab_ser_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        in_row.addWidget(self.lab_ser_edit, 1)
        self.lab_browse_btn = QPushButton("Abrir .SER")
        self.lab_browse_btn.clicked.connect(self._browse_ser_file)
        in_row.addWidget(self.lab_browse_btn)
        io_layout.addLayout(in_row)

        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        self.lab_output_edit = QLineEdit()
        self.lab_output_edit.setPlaceholderText("Ruta de salida derivada (.tiff / .fits)...")
        self.lab_output_edit.setMinimumWidth(0)
        self.lab_output_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.lab_output_edit.textChanged.connect(self._sync_output_from_lab)
        out_row.addWidget(self.lab_output_edit, 1)
        self.lab_out_btn = QPushButton("Destino...")
        self.lab_out_btn.clicked.connect(self._browse_output_file)
        out_row.addWidget(self.lab_out_btn)
        io_layout.addLayout(out_row)

        self.lab_open_stack_btn = QPushButton("Abrir apilado (TIFF/FITS)...")
        self.lab_open_stack_btn.setToolTip(
            "Carga un apilado existente directamente en el visor de Revelado con trazabilidad SHA-256."
        )
        self.lab_open_stack_btn.clicked.connect(self._browse_stacked_image)
        io_layout.addWidget(self.lab_open_stack_btn)
        layout.addWidget(io_card)

        # Parámetros completos
        params_card = QFrame()
        params_card.setObjectName("cardFrame")
        params_layout = QFormLayout(params_card)
        params_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        params_layout.setSpacing(8)

        params_header = QLabel("Parámetros del motor científico")
        params_header.setObjectName("sectionTitle")
        params_layout.addRow(params_header)

        def _make_compact_combo() -> QComboBox:
            combo = QComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            combo.setMinimumWidth(0)
            combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            return combo

        self.keep_spin = QDoubleSpinBox()
        self.keep_spin.setRange(1.0, 100.0)
        self.keep_spin.setDecimals(1)
        self.keep_spin.setSingleStep(5.0)
        self.keep_spin.setSuffix(" %")
        self.keep_spin.setValue(25.0)
        params_layout.addRow("Porcentaje:", self.keep_spin)

        self.metric_combo = _make_compact_combo()
        self.metric_combo.addItem("Sobel (gradiente)", "sobel_gradient_energy")
        self.metric_combo.addItem("Laplaciano (varianza)", "laplacian_variance")
        params_layout.addRow("Calidad:", self.metric_combo)

        self.format_combo = _make_compact_combo()
        self.format_combo.addItem("TIFF científico (.tiff)", "tiff")
        self.format_combo.addItem("FITS astronómico (.fits)", "fits")
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        params_layout.addRow("Formato:", self.format_combo)

        self.bit_depth_combo = _make_compact_combo()
        self.bit_depth_combo.addItem("16-bit (uint16)", 16)
        self.bit_depth_combo.addItem("32-bit (float32)", 32)
        params_layout.addRow("Profundidad:", self.bit_depth_combo)

        self.endian_combo = _make_compact_combo()
        self.endian_combo.addItem("Auto (PIPP/FireCapture)", "auto")
        self.endian_combo.addItem("Cabecera SER", "header")
        self.endian_combo.addItem("Little-endian", "little")
        self.endian_combo.addItem("Big-endian", "big")
        self.endian_combo.currentIndexChanged.connect(self._on_endian_mode_changed)
        params_layout.addRow("Endianness:", self.endian_combo)

        self.align_mode_combo = _make_compact_combo()
        self.align_mode_combo.addItem("Global (FFT)", "global")
        self.align_mode_combo.addItem("Multipunto (APs)", "multipoint")
        self.align_mode_combo.currentIndexChanged.connect(self._on_align_mode_changed)
        params_layout.addRow("Alineación:", self.align_mode_combo)

        ap_row = QHBoxLayout()
        ap_row.setSpacing(6)
        self.ap_size_spin = QSpinBox()
        self.ap_size_spin.setRange(48, 512)
        self.ap_size_spin.setSingleStep(16)
        self.ap_size_spin.setSuffix(" px")
        self.ap_size_spin.setValue(128)
        self.ap_size_spin.setMinimumWidth(0)
        ap_row.addWidget(self.ap_size_spin, 1)

        self.ap_suggest_btn = QPushButton("Sugerido")
        self.ap_suggest_btn.setToolTip("Aplicar tamaño de AP recomendado según la resolución del .SER")
        self.ap_suggest_btn.clicked.connect(self._apply_suggested_ap_size)
        ap_row.addWidget(self.ap_suggest_btn)
        params_layout.addRow("Tamaño AP:", ap_row)

        self.ap_overlap_spin = QDoubleSpinBox()
        self.ap_overlap_spin.setRange(0.25, 0.75)
        self.ap_overlap_spin.setDecimals(2)
        self.ap_overlap_spin.setSingleStep(0.05)
        self.ap_overlap_spin.setValue(0.50)
        params_layout.addRow("Solapamiento:", self.ap_overlap_spin)

        self.color_balance_combo = _make_compact_combo()
        self.color_balance_combo.addItem("Ninguno (crudo)", "none")
        self.color_balance_combo.addItem("Auto neutro", "auto_neutral")
        self.color_balance_combo.addItem("Manual (R/G/B)", "manual")
        self.color_balance_combo.currentIndexChanged.connect(self._on_color_balance_changed)
        params_layout.addRow("Color:", self.color_balance_combo)

        gains_row = QHBoxLayout()
        gains_row.setSpacing(4)
        self.gain_r_spin = QDoubleSpinBox()
        self.gain_g_spin = QDoubleSpinBox()
        self.gain_b_spin = QDoubleSpinBox()
        for prefix, spin in (("R ", self.gain_r_spin), ("G ", self.gain_g_spin), ("B ", self.gain_b_spin)):
            spin.setRange(0.10, 4.00)
            spin.setDecimals(2)
            spin.setSingleStep(0.05)
            spin.setPrefix(prefix)
            spin.setValue(1.00)
            spin.setMinimumWidth(0)
            spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            gains_row.addWidget(spin, 1)
        params_layout.addRow("Ganancias:", gains_row)

        # Controles Drizzle en Laboratory
        self.lab_drizzle_combo = _make_compact_combo()
        self.lab_drizzle_combo.addItem("1.0× (Nativo)", 1.0)
        self.lab_drizzle_combo.addItem("1.5× (Drizzle)", 1.5)
        self.lab_drizzle_combo.addItem("2.0× (Drizzle)", 2.0)
        self.lab_drizzle_combo.currentIndexChanged.connect(self._on_lab_drizzle_changed)
        params_layout.addRow("Drizzle:", self.lab_drizzle_combo)

        self.lab_pixfrac_spin = QDoubleSpinBox()
        self.lab_pixfrac_spin.setRange(0.40, 1.00)
        self.lab_pixfrac_spin.setDecimals(2)
        self.lab_pixfrac_spin.setSingleStep(0.05)
        self.lab_pixfrac_spin.setValue(DEFAULT_DRIZZLE_PIXFRAC)
        self.lab_pixfrac_spin.setToolTip(
            "Fracción de reducción de gota Drizzle (Fruchter & Hook, 2002). Recomendado: 0.70–0.80."
        )
        params_layout.addRow("pixfrac:", self.lab_pixfrac_spin)

        self.lab_fill_holes_cb = QCheckBox("Rellenar huecos sin cobertura (3×3)")
        self.lab_fill_holes_cb.setChecked(False)
        self.lab_fill_holes_cb.setToolTip(
            "Si se activa, los píxeles con weight=0 se interpolan con vecinos 3×3 válidos, "
            "manteniendo confidence_map=0.0 y registrando holes_filled en .provenance.json."
        )
        params_layout.addRow(self.lab_fill_holes_cb)

        self.lab_drizzle_ram_label = QLabel("")
        self.lab_drizzle_ram_label.setObjectName("mutedNotice")
        self.lab_drizzle_ram_label.setWordWrap(True)
        self.lab_drizzle_ram_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.lab_drizzle_ram_label.setVisible(False)
        params_layout.addRow(self.lab_drizzle_ram_label)

        self._on_align_mode_changed()
        self._on_color_balance_changed()
        self._on_lab_drizzle_changed()

        self.lab_run_btn = QPushButton("Ejecutar pipeline")
        self.lab_run_btn.setObjectName("primaryBtn")
        self.lab_run_btn.clicked.connect(self._start_pipeline)
        params_layout.addRow(self.lab_run_btn)

        layout.addWidget(params_card)
        layout.addStretch(1)
        return panel

    def _build_progress_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("cardFrame")
        layout = QVBoxLayout(card)
        layout.setSpacing(8)

        header_row = QHBoxLayout()
        self.stage_label = QLabel("Listo")
        self.stage_label.setObjectName("sectionTitle")
        self.stage_label.setMinimumWidth(0)
        self.stage_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header_row.addWidget(self.stage_label, 1)

        self.elapsed_label = QLabel("0.0 s")
        self.elapsed_label.setObjectName("monoValue")
        header_row.addWidget(self.elapsed_label)
        layout.addLayout(header_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)
        self.status_detail_label = QLabel("Selecciona un archivo .SER para comenzar.")
        self.status_detail_label.setObjectName("mutedNotice")
        self.status_detail_label.setWordWrap(True)
        self.status_detail_label.setMinimumWidth(0)
        self.status_detail_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bottom_row.addWidget(self.status_detail_label, 1)

        self.cancel_btn = QPushButton("Cancelar")
        self.cancel_btn.setObjectName("cancelBtn")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_pipeline)
        bottom_row.addWidget(self.cancel_btn)
        layout.addLayout(bottom_row)

        return card

    def _build_inspector_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        header_title = QLabel("Cabecera del archivo .SER (solo lectura)")
        header_title.setObjectName("sectionTitle")
        layout.addWidget(header_title)

        self.endian_warning_banner = QLabel("")
        self.endian_warning_banner.setObjectName("warningNotice")
        self.endian_warning_banner.setWordWrap(True)
        self.endian_warning_banner.setVisible(False)
        layout.addWidget(self.endian_warning_banner)

        self.header_table = QTableWidget(0, 2)
        self.header_table.setHorizontalHeaderLabels(["Campo", "Valor"])
        self.header_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.header_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.header_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.header_table, 1)

        quality_title = QLabel("Estadísticas de calidad y desplazamientos (Top frames)")
        quality_title.setObjectName("sectionTitle")
        layout.addWidget(quality_title)

        self.quality_summary_label = QLabel("Ejecuta el pipeline para ver puntajes y desplazamientos.")
        self.quality_summary_label.setObjectName("mutedNotice")
        self.quality_summary_label.setWordWrap(True)
        layout.addWidget(self.quality_summary_label)

        self.quality_table = QTableWidget(0, 4)
        self.quality_table.setHorizontalHeaderLabels(["Frame #", "Puntaje nitidez", "Estado", "Desplazamiento (dy, dx)"])
        self.quality_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.quality_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.quality_table, 1)
        return tab

    def _build_provenance_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        tree_title = QLabel("Visor estructurado de procedencia científica")
        tree_title.setObjectName("sectionTitle")
        layout.addWidget(tree_title)

        self.provenance_tree = QTreeWidget()
        self.provenance_tree.setHeaderLabels(["Clave", "Valor"])
        self.provenance_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.provenance_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.provenance_tree, 1)

        raw_title = QLabel("JSON reproducible (.provenance.json)")
        raw_title.setObjectName("sectionTitle")
        layout.addWidget(raw_title)

        self.provenance_raw_text = QPlainTextEdit()
        self.provenance_raw_text.setReadOnly(True)
        self.provenance_raw_text.setPlaceholderText("El JSON de procedencia aparecerá aquí tras ejecutar el pipeline.")
        layout.addWidget(self.provenance_raw_text, 1)
        return tab

    # --- Gestión de modos y sincronización ---

    def set_mode(self, mode: str) -> None:
        if mode not in (self.MODE_GUIDED, self.MODE_LABORATORY):
            raise ValueError(f"Modo desconocido: {mode!r}")

        self._current_mode = mode
        is_guided = mode == self.MODE_GUIDED
        self.guided_mode_btn.setChecked(is_guided)
        self.lab_mode_btn.setChecked(not is_guided)
        self.mode_stack.setCurrentIndex(0 if is_guided else 1)

    def _on_preset_selected(self, preset: GuidedPreset) -> None:
        self.preset_desc_label.setText(preset.description)
        if hasattr(self, "keep_spin"):
            self.keep_spin.setValue(preset.keep_percent)

    def _sync_output_from_guided(self, text: str) -> None:
        if hasattr(self, "lab_output_edit") and self.lab_output_edit.text() != text:
            self.lab_output_edit.blockSignals(True)
            self.lab_output_edit.setText(text)
            self.lab_output_edit.blockSignals(False)

    def _sync_output_from_lab(self, text: str) -> None:
        if self.guided_output_edit.text() != text:
            self.guided_output_edit.blockSignals(True)
            self.guided_output_edit.setText(text)
            self.guided_output_edit.blockSignals(False)

    def _on_format_changed(self) -> None:
        fmt = self.format_combo.currentData()
        # Ajustar profundidad por defecto (16 para TIFF, 32 para FITS) y extensión sugerida
        default_depth = 16 if fmt == "tiff" else 32
        depth_idx = self.bit_depth_combo.findData(default_depth)
        if depth_idx >= 0:
            self.bit_depth_combo.setCurrentIndex(depth_idx)

        current_out = self.lab_output_edit.text().strip()
        if current_out:
            p = Path(current_out)
            new_suffix = ".tiff" if fmt == "tiff" else ".fits"
            if p.suffix.lower() in (".tiff", ".tif", ".fits", ".fit"):
                self.lab_output_edit.setText(str(p.with_suffix(new_suffix)))

    def _on_endian_mode_changed(self) -> None:
        if self._ser_path is not None and self._ser_path.is_file():
            self._inspect_loaded_ser(self._ser_path)

    def _on_align_mode_changed(self) -> None:
        is_mp = self.align_mode_combo.currentData() == "multipoint"
        self.ap_size_spin.setEnabled(is_mp)
        self.ap_suggest_btn.setEnabled(is_mp)
        self.ap_overlap_spin.setEnabled(is_mp)

    def _on_color_balance_changed(self) -> None:
        is_manual = self.color_balance_combo.currentData() == "manual"
        self.gain_r_spin.setEnabled(is_manual)
        self.gain_g_spin.setEnabled(is_manual)
        self.gain_b_spin.setEnabled(is_manual)

    def _apply_suggested_ap_size(self) -> None:
        self.ap_size_spin.setValue(self._suggested_ap_size)

    def _on_guided_drizzle_changed(self) -> None:
        self._update_drizzle_ram_estimate()

    def _on_lab_drizzle_changed(self) -> None:
        scale = float(self.lab_drizzle_combo.currentData() or 1.0)
        drizzle_on = scale > 1.0
        self.lab_pixfrac_spin.setEnabled(drizzle_on)
        self.lab_fill_holes_cb.setEnabled(drizzle_on)
        self._update_drizzle_ram_estimate()

    def _format_drizzle_ram_notice(self, frame_shape: tuple[int, ...], scale: float) -> tuple[str, bool]:
        """Devuelve ``(texto, supera_umbral_2gib)`` usando ``astra_core``."""
        out_shape = compute_drizzle_output_shape(frame_shape, scale)
        est_bytes = estimate_drizzle_memory_bytes(frame_shape, scale)
        h_out, w_out = out_shape[:2]
        if est_bytes >= 1024**3:
            ram_str = f"~{est_bytes / (1024.0**3):.2f} GiB RAM"
        else:
            ram_str = f"~{est_bytes / (1024.0**2):.1f} MiB RAM"
        is_high = est_bytes > _RAM_WARNING_THRESHOLD_BYTES
        if is_high:
            return (
                f"{w_out}×{h_out} px · {ram_str} — Aviso: supera 2.0 GiB; "
                "se recomienda 1.5× o verificar RAM disponible antes de procesar.",
                True,
            )
        return (f"Salida estimada: {w_out}×{h_out} px · {ram_str}.", False)

    def _apply_ram_label(self, label: QLabel, scale: float) -> None:
        if self._header is None or scale <= 1.0:
            label.clear()
            label.setVisible(False)
            return
        text, is_warning = self._format_drizzle_ram_notice(self._header.frame_shape, scale)
        label.setText(text)
        label.setObjectName("warningNotice" if is_warning else "mutedNotice")
        label.style().unpolish(label)
        label.style().polish(label)
        label.setVisible(True)

    def _update_drizzle_ram_estimate(self) -> None:
        if hasattr(self, "guided_drizzle_ram_label"):
            g_scale = float(self.guided_drizzle_combo.currentData() or 1.0)
            self._apply_ram_label(self.guided_drizzle_ram_label, g_scale)
        if hasattr(self, "lab_drizzle_ram_label"):
            l_scale = float(self.lab_drizzle_combo.currentData() or 1.0)
            self._apply_ram_label(self.lab_drizzle_ram_label, l_scale)

    # --- Carga e inspección de .SER ---

    def _browse_ser_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar captura astronómica .SER",
            str(self._ser_path.parent) if self._ser_path else "",
            "Archivos SER (*.ser *.SER);;Todos los archivos (*)",
        )
        if selected:
            self.load_ser_file(Path(selected))

    def _browse_stacked_image(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir imagen apilada (TIFF / FITS)",
            str(self._ser_path.parent) if self._ser_path else "",
            "Imágenes apiladas (*.tif *.tiff *.fit *.fits);;Capturas SER (*.ser *.SER);;Todos los archivos (*)",
        )
        if selected:
            self.load_stacked_image_file(Path(selected))

    def load_stacked_image_file(self, image_path: Path | str) -> bool:
        """Carga un apilado previo (TIFF/FITS) en Revelado; redirige automáticamente si es ``.SER``."""
        path = Path(image_path)
        if path.suffix.lower() == ".ser":
            ok = self.load_ser_file(path)
            if ok:
                self.status_detail_label.setText(
                    f"Captura .SER detectada y cargada en el pipeline: {path.name}"
                )
            return ok

        try:
            loaded = load_stacked_image(path)
        except Exception as exc:
            QMessageBox.critical(self, "Error al abrir imagen apilada", str(exc))
            return False

        prov = self.viewer.set_loaded_stacked_image(loaded)
        self._populate_provenance_views(prov.to_json())
        self.confidence_viewer.clear()
        self.workspace_tabs.setCurrentIndex(0)
        self.status_detail_label.setText(
            f"Apilado cargado para revelado: {path.name} ({loaded.image.shape[1]}×{loaded.image.shape[0]} px)"
        )
        return True

    def _browse_output_file(self) -> None:
        fmt = self.format_combo.currentData() if self._current_mode == self.MODE_LABORATORY else "tiff"
        file_filter = (
            "TIFF científico (*.tiff *.tif);;FITS astronómico (*.fits *.fit)"
            if fmt == "tiff"
            else "FITS astronómico (*.fits *.fit);;TIFF científico (*.tiff *.tif)"
        )
        initial = self.lab_output_edit.text().strip()
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Elegir archivo de salida derivado",
            initial,
            file_filter,
        )
        if selected:
            self.lab_output_edit.setText(selected)

    def _inspect_loaded_ser(self, path: Path) -> bool:
        endian_mode = (
            str(self.endian_combo.currentData())
            if self._current_mode == self.MODE_LABORATORY
            else "auto"
        )
        try:
            with SerReader(path, endian_mode=endian_mode) as reader:
                header = reader.header
                endian_diag = reader.get_endianness_diagnostics()
        except (SerError, OSError) as exc:
            QMessageBox.critical(self, "Error al leer .SER", str(exc))
            return False

        self._header = header
        self._suggested_ap_size = recommend_ap_size(header.image_width, header.image_height)
        self.guided_ap_hint.setText(
            f"Tamaño de AP sugerido para {header.image_width}×{header.image_height}: {self._suggested_ap_size} px."
        )
        self.ap_size_spin.setValue(self._suggested_ap_size)
        size_mib = path.stat().st_size / (1024 * 1024)
        warning_text = endian_diag.get("endianness_warning")
        info_suffix = (
            " · [Endianness 16-bit corregido automáticamente]"
            if endian_diag.get("endianness_overridden")
            else ""
        )
        self.guided_file_info.setText(
            f"{header.image_width}×{header.image_height} px · {header.frame_count} frames · "
            f"{header.pixel_depth_per_plane}-bit {header.color_id.name} · {size_mib:.2f} MiB"
            f"{info_suffix} (el archivo original permanece intacto)."
        )
        self._populate_header_table(header, size_mib, endian_diag)
        if warning_text:
            self.endian_warning_banner.setText(str(warning_text))
            self.endian_warning_banner.setVisible(True)
        else:
            self.endian_warning_banner.clear()
            self.endian_warning_banner.setVisible(False)
        self._update_drizzle_ram_estimate()
        return True

    def load_ser_file(self, ser_path: Path | str) -> bool:
        """Carga e inspecciona la cabecera de un archivo ``.SER`` en modo solo lectura."""
        path = Path(ser_path)
        if not self._inspect_loaded_ser(path):
            return False

        self._ser_path = path
        path_str = str(path)
        self.guided_ser_edit.setText(path_str)
        self.lab_ser_edit.setText(path_str)

        # Sugerir salida derivada sin sobrescribir jamás el original
        fmt = self.format_combo.currentData() if self._current_mode == self.MODE_LABORATORY else "tiff"
        suffix = ".tiff" if fmt == "tiff" else ".fits"
        suggested_out = path.with_name(f"{path.stem}_astra_stack{suffix}")
        self.lab_output_edit.setText(str(suggested_out))

        self.status_detail_label.setText(f"Archivo listo: {path.name}")
        return True

    def _populate_header_table(
        self,
        header: SerHeader,
        size_mib: float,
        endian_diag: dict[str, Any],
    ) -> None:
        rows = [
            ("FileID", header.file_id),
            ("ColorID", f"{header.color_id.name} ({int(header.color_id)})"),
            ("Dimensiones", f"{header.image_width} × {header.image_height} px"),
            ("Profundidad", f"{header.pixel_depth_per_plane} bits/plano"),
            ("Endianness cabecera", str(endian_diag.get("header_endianness", "n/a"))),
            (
                "Endianness efectivo",
                f"{endian_diag.get('effective_endianness', 'n/a')} "
                f"(modo={endian_diag.get('endian_mode', 'auto')})",
            ),
            ("Frames", str(header.frame_count)),
            ("Tamaño por frame", f"{header.frame_size_bytes:,} B"),
            ("Tamaño total en disco", f"{size_mib:.2f} MiB"),
            ("Observador", header.observer or "—"),
            ("Instrumento", header.instrument or "—"),
            ("Telescopio", header.telescope or "—"),
            ("Fecha UTC", header.date_time_utc_iso or str(header.date_time_utc)),
            ("Timestamps por frame", "Sí" if header.has_timestamps else "No"),
        ]
        if endian_diag.get("endianness_warning"):
            rows.append(("Advertencia endianness", str(endian_diag["endianness_warning"])))

        self.header_table.setRowCount(len(rows))
        for row_idx, (field_name, value) in enumerate(rows):
            self.header_table.setItem(row_idx, 0, QTableWidgetItem(field_name))
            self.header_table.setItem(row_idx, 1, QTableWidgetItem(value))

    # --- Ejecución asíncrona del pipeline ---

    def build_current_job_config(self) -> PipelineJobConfig:
        """Construye la configuración unificada para ``astra_core`` desde Guided o Laboratory."""
        if self._ser_path is None:
            raise ValueError("Primero debes seleccionar un archivo .SER válido.")

        output_text = (
            self.guided_output_edit.text().strip()
            if self._current_mode == self.MODE_GUIDED
            else self.lab_output_edit.text().strip()
        )
        if not output_text:
            raise ValueError("Especifica una ruta de archivo de salida derivado.")

        if self._current_mode == self.MODE_GUIDED:
            keep_percent = 25.0
            for preset in GUIDED_PRESETS:
                if self._preset_radios[preset.key].isChecked():
                    keep_percent = preset.keep_percent
                    break
            return PipelineJobConfig(
                ser_path=self._ser_path,
                output_path=Path(output_text),
                keep_percent=keep_percent,
                output_format="tiff",
                quality_method="sobel_gradient_energy",
                bit_depth=16,
                endian_mode="auto",
                alignment_mode=(
                    "multipoint" if self.guided_multipoint_cb.isChecked() else "global"
                ),
                ap_size=self._suggested_ap_size,
                ap_overlap=0.5,
                color_balance=(
                    "auto_neutral" if self.guided_color_balance_cb.isChecked() else "none"
                ),
                color_gains=(1.0, 1.0, 1.0),
                drizzle_scale=float(self.guided_drizzle_combo.currentData() or 1.0),
                drizzle_pixfrac=DEFAULT_DRIZZLE_PIXFRAC,
                drizzle_fill_holes=False,
            )

        return PipelineJobConfig(
            ser_path=self._ser_path,
            output_path=Path(output_text),
            keep_percent=float(self.keep_spin.value()),
            output_format=str(self.format_combo.currentData()),
            quality_method=str(self.metric_combo.currentData()),
            bit_depth=int(self.bit_depth_combo.currentData()),
            endian_mode=str(self.endian_combo.currentData()),
            alignment_mode=str(self.align_mode_combo.currentData()),
            ap_size=int(self.ap_size_spin.value()),
            ap_overlap=float(self.ap_overlap_spin.value()),
            color_balance=str(self.color_balance_combo.currentData()),
            color_gains=(
                float(self.gain_r_spin.value()),
                float(self.gain_g_spin.value()),
                float(self.gain_b_spin.value()),
            ),
            drizzle_scale=float(self.lab_drizzle_combo.currentData() or 1.0),
            drizzle_pixfrac=float(self.lab_pixfrac_spin.value()),
            drizzle_fill_holes=bool(self.lab_fill_holes_cb.isChecked()),
        )

    def _start_pipeline(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return

        try:
            config = self.build_current_job_config()
        except ValueError as exc:
            QMessageBox.warning(self, "Configuración incompleta", str(exc))
            return

        self._set_running_state(True)
        self.progress_bar.setValue(0)
        self.stage_label.setText("Iniciando...")
        self.status_detail_label.setText(f"Procesando {config.ser_path.name}...")
        self._run_started_at = time.perf_counter()
        self._elapsed_timer.start()

        self._worker = PipelineWorker(config, self)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.finished_ok.connect(self._on_worker_finished)
        self._worker.cancelled.connect(self._on_worker_cancelled)
        self._worker.failed.connect(self._on_worker_failed)
        self._worker.start()

    def _cancel_pipeline(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.cancel_btn.setEnabled(False)
            self.stage_label.setText("Cancelando...")
            self.status_detail_label.setText("Deteniendo de forma segura sin alterar el archivo original...")
            self._worker.request_cancel()

    def _set_running_state(self, running: bool) -> None:
        self.guided_run_btn.setEnabled(not running)
        self.lab_run_btn.setEnabled(not running)
        self.guided_browse_btn.setEnabled(not running)
        self.lab_browse_btn.setEnabled(not running)
        self.guided_mode_btn.setEnabled(not running)
        self.lab_mode_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)

    def _update_elapsed_label(self) -> None:
        if self._run_started_at is not None:
            elapsed = time.perf_counter() - self._run_started_at
            self.elapsed_label.setText(f"{elapsed:.1f} s")

    def _on_worker_progress(self, stage: str, current: int, total: int, message: str) -> None:
        stage_title = _STAGE_LABELS.get(stage, stage)
        self.stage_label.setText(stage_title)
        self.status_detail_label.setText(message)
        if total > 0:
            pct = max(0, min(100, int((current * 100) / total)))
            self.progress_bar.setValue(pct)

    def _on_worker_finished(self, outcome: PipelineOutcome) -> None:
        self._elapsed_timer.stop()
        self._update_elapsed_label()
        self._set_running_state(False)
        self._last_outcome = outcome

        result = outcome.result
        self._last_confidence_map = result.confidence_map
        self._last_drizzle_metrics = result.drizzle_metrics
        self.progress_bar.setValue(100)
        self.stage_label.setText("Completado")
        self.status_detail_label.setText(
            f"Apilado guardado en {result.output_path.name} + {result.provenance_path.name}"
        )

        # Actualizar visor Antes / Después (el apilado ya viene normalizado a RGB desde astra_core)
        self.viewer.set_result(
            outcome.reference_frame,
            result,
            before_is_bgr=(outcome.color_id is SerColorId.BGR),
            after_is_bgr=False,
        )
        self.confidence_viewer.set_confidence_data(
            result.confidence_map,
            result.drizzle_metrics,
            source_path=Path(result.provenance.input_path),
            stack_output_path=result.output_path,
        )
        if result.endianness_warning:
            self.endian_warning_banner.setText(result.endianness_warning)
            self.endian_warning_banner.setVisible(True)

        # Actualizar tabla de calidad y desplazamientos
        self._populate_quality_table(result)

        # Actualizar visor de procedencia JSON
        self._populate_provenance_views(result.provenance.to_json())

        # Mostrar comparación inmediatamente
        self.workspace_tabs.setCurrentIndex(0)

    def _on_worker_cancelled(self, reason: str) -> None:
        self._elapsed_timer.stop()
        self._update_elapsed_label()
        self._set_running_state(False)
        self.progress_bar.setValue(0)
        self.stage_label.setText("Cancelado")
        self.status_detail_label.setText(reason or "Proceso cancelado limpiamente.")

    def _on_worker_failed(self, error_msg: str) -> None:
        self._elapsed_timer.stop()
        self._update_elapsed_label()
        self._set_running_state(False)
        self.stage_label.setText("Error")
        self.status_detail_label.setText(error_msg)
        QMessageBox.critical(self, "Error en el pipeline ASTRA", error_msg)

    def _populate_quality_table(self, result) -> None:
        scores = [q.score for q in result.quality_scores]
        sel = result.selection
        mp_suffix = ""
        if result.multipoint_diagnostics is not None:
            mp = result.multipoint_diagnostics
            mp_suffix = (
                f" | Multipunto: {mp.active_ap_count}/{mp.total_grid_aps} APs "
                f"(size={mp.ap_size} px, rechazos={mp.rejected_local_shifts}, "
                f"despl. medio={mp.mean_local_shift_px:.2f} px)"
            )
        self.quality_summary_label.setText(
            f"Puntajes ({sel.total_frames} frames): mín={min(scores):.2f} · "
            f"mediana={float(np.median(scores)):.2f} · media={float(np.mean(scores)):.2f} · "
            f"máx={max(scores):.2f} | Seleccionados: {sel.selected_count} · Referencia: #{sel.reference_index}"
            f"{mp_suffix}"
        )

        selected_set = set(sel.selected_indices)
        ranked = sorted(result.quality_scores, key=lambda q: (-q.score, q.frame_index))
        top_rows = ranked[:50]
        self.quality_table.setRowCount(len(top_rows))
        for row_idx, item in enumerate(top_rows):
            status = (
                "Referencia"
                if item.frame_index == sel.reference_index
                else ("Seleccionado" if item.frame_index in selected_set else "Descartado")
            )
            shift = result.shifts.get(item.frame_index)
            if shift is None:
                shift_text = "—"
            elif isinstance(shift.dy, float) or isinstance(shift.dx, float):
                shift_text = f"({shift.dy:+.2f}, {shift.dx:+.2f}) px"
            else:
                shift_text = f"({shift.dy:+d}, {shift.dx:+d}) px"
            self.quality_table.setItem(row_idx, 0, QTableWidgetItem(str(item.frame_index)))
            self.quality_table.setItem(row_idx, 1, QTableWidgetItem(f"{item.score:.2f}"))
            self.quality_table.setItem(row_idx, 2, QTableWidgetItem(status))
            self.quality_table.setItem(row_idx, 3, QTableWidgetItem(shift_text))

    def _populate_provenance_views(self, json_text: str) -> None:
        self.provenance_raw_text.setPlainText(json_text)
        self.provenance_tree.clear()
        parsed = json.loads(json_text)
        _populate_json_tree(self.provenance_tree, parsed)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(3000)
        super().closeEvent(event)
