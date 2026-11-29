"""Visor responsivo Antes / Después, panel de revelado asíncrono y exportación."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from astra_core import __version__ as ASTRA_VERSION
from astra_core.io.export import export_fits, export_png, export_tiff
from astra_core.planetary.develop import DevelopResult, develop_planetary_image
from astra_core.planetary.stack import PlanetaryPipelineResult

PREVIEW_MAX_DIM = 1400


def _downsample_for_preview(image: np.ndarray, *, max_dim: int = PREVIEW_MAX_DIM) -> np.ndarray:
    """Genera una copia ligera ``float32`` con lado mayor <= ``max_dim`` para vista previa fluida."""
    arr = np.asarray(image)
    h, w = arr.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return np.ascontiguousarray(arr, dtype=np.float32)
    stride = max(2, int(math.ceil(largest / max_dim)))
    return np.ascontiguousarray(arr[::stride, ::stride], dtype=np.float32)


def array_to_display_qimage(
    image: np.ndarray,
    *,
    auto_stretch: bool = True,
    is_bgr: bool = False,
) -> QImage:
    """Convierte un array NumPy científico a ``QImage`` (thread-safe) únicamente para pantalla.

    Cuando ``auto_stretch=True``, usa un percentil alto conservador (``p99.95`` /
    máximo real) con estirado suave ``asinh`` solo para visualización en pantalla,
    evitando quemar los cráteres brillantes de la Luna y sin alterar jamás los
    datos científicos guardados.
    """
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 3 and is_bgr:
        arr = arr[:, :, ::-1]

    work = arr.astype(np.float32, copy=False)
    if auto_stretch:
        sy = max(1, work.shape[0] // 256)
        sx = max(1, work.shape[1] // 256)
        sample = work[::sy, ::sx]
        low = float(np.percentile(sample, 0.5))
        high = max(float(np.percentile(sample, 99.95)), float(np.max(work)) if work.size else 0.0)
        if high > low:
            norm = np.clip(
                (work - np.float32(low)) / np.float32(high - low),
                np.float32(0.0),
                np.float32(1.0),
            )
            k = np.float32(2.0)
            scaled = np.arcsinh(k * norm) / np.arcsinh(k)
        else:
            max_val = float(np.max(work)) if work.size else 0.0
            scaled = work / np.float32(max_val) if max_val > 0.0 else np.zeros_like(work)
        u8 = np.clip(np.rint(scaled * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
    else:
        if arr.dtype == np.uint8:
            u8 = arr.copy()
        elif arr.dtype == np.uint16:
            u8 = np.clip(np.rint(work / np.float32(257.0)), 0.0, 255.0).astype(np.uint8)
        else:
            max_val = float(np.max(work)) if work.size else 0.0
            denom = 65535.0 if max_val > 255.0 else (255.0 if max_val > 1.0 else max(max_val, 1.0))
            u8 = np.clip(
                np.rint((work / np.float32(denom)) * np.float32(255.0)),
                0.0,
                255.0,
            ).astype(np.uint8)

    u8 = np.ascontiguousarray(u8)
    if u8.ndim == 2:
        height, width = u8.shape
        return QImage(u8.data, width, height, width, QImage.Format.Format_Grayscale8).copy()
    if u8.ndim == 3 and u8.shape[2] == 3:
        height, width, _ = u8.shape
        return QImage(u8.data, width, height, width * 3, QImage.Format.Format_RGB888).copy()
    raise ValueError(f"Forma de imagen no soportada para visor: {u8.shape}")


def array_to_display_pixmap(
    image: np.ndarray,
    *,
    auto_stretch: bool = True,
    is_bgr: bool = False,
) -> QPixmap:
    """Convierte un array NumPy científico a ``QPixmap`` únicamente para pantalla."""
    return QPixmap.fromImage(
        array_to_display_qimage(image, auto_stretch=auto_stretch, is_bgr=is_bgr)
    )


class _PreviewWorkerSignals(QObject):
    finished = Signal(int, object, object, object, object)
    failed = Signal(int, str)


class _PreviewDevelopTask(QRunnable):
    """Ejecuta el revelado de vista previa + conversión a ``QImage`` fuera del hilo UI."""

    def __init__(
        self,
        request_id: int,
        latest_id_getter,
        base_image: np.ndarray,
        *,
        run_rgb_align: bool,
        cached_rgb_shifts: dict[str, dict[str, int | float]] | None,
        params: dict[str, Any],
        auto_stretch: bool,
        is_bgr: bool,
    ) -> None:
        super().__init__()
        self._request_id = request_id
        self._latest_id_getter = latest_id_getter
        self._base_image = base_image
        self._run_rgb_align = run_rgb_align
        self._cached_rgb_shifts = cached_rgb_shifts
        self._params = params
        self._auto_stretch = auto_stretch
        self._is_bgr = is_bgr
        self.signals = _PreviewWorkerSignals()

    def run(self) -> None:
        if self._request_id != self._latest_id_getter():
            return
        try:
            rgb_aligned_cache: np.ndarray | None = None
            rgb_shifts = self._cached_rgb_shifts
            work_base = self._base_image

            # Calcular y devolver caché de RGB Align una sola vez si se acaba de activar
            if self._run_rgb_align:
                aligned_res = develop_planetary_image(
                    work_base,
                    rgb_align=True,
                    detail_strength=0.0,
                    mineral_saturation=1.0,
                    highlight_protection=0.0,
                    output_dtype=np.float32,
                )
                rgb_aligned_cache = aligned_res.image
                rgb_shifts = aligned_res.rgb_align_shifts
                work_base = rgb_aligned_cache

            if self._request_id != self._latest_id_getter():
                return

            has_tonal = (
                self._params["detail_strength"] > 0.0
                or abs(self._params["mineral_saturation"] - 1.0) > 1e-6
                or self._params["highlight_protection"] > 0.0
            )
            if has_tonal:
                dev = develop_planetary_image(
                    work_base,
                    rgb_align=False,
                    detail_strength=self._params["detail_strength"],
                    mineral_saturation=self._params["mineral_saturation"],
                    highlight_protection=self._params["highlight_protection"],
                    output_dtype=np.float32,
                )
                display_arr = dev.image
            else:
                display_arr = work_base

            if self._request_id != self._latest_id_getter():
                return

            qimg = array_to_display_qimage(
                display_arr,
                auto_stretch=self._auto_stretch,
                is_bgr=self._is_bgr,
            )
            self.signals.finished.emit(
                self._request_id,
                qimg,
                rgb_aligned_cache,
                rgb_shifts,
                self._params,
            )
        except Exception as exc:  # pragma: no cover
            self.signals.failed.emit(self._request_id, str(exc))


class _ExportWorkerSignals(QObject):
    finished = Signal(str, str, str)
    failed = Signal(str)


class _FullResExportTask(QRunnable):
    """Ejecuta el revelado y la exportación a resolución completa en segundo plano."""

    def __init__(
        self,
        raw_image: np.ndarray,
        result: PlanetaryPipelineResult,
        out_path: Path,
        selected_filter: str,
        *,
        develop_active: bool,
        develop_params: dict[str, Any],
    ) -> None:
        super().__init__()
        self._raw_image = raw_image
        self._result = result
        self._out_path = out_path
        self._selected_filter = selected_filter
        self._develop_active = develop_active
        self._develop_params = develop_params
        self.signals = _ExportWorkerSignals()

    def run(self) -> None:
        try:
            source_ser = Path(self._result.provenance.input_path)
            if self._develop_active:
                full_dev: DevelopResult | None = develop_planetary_image(
                    self._raw_image,
                    **self._develop_params,
                    output_dtype=np.float64,
                )
                export_array = full_dev.image
            else:
                full_dev = None
                export_array = self._raw_image

            input_depth = int(
                self._result.provenance.input_metadata.get("pixel_depth_per_plane", 16)
            )
            out_path = self._out_path
            suffix = out_path.suffix.lower()

            if suffix == ".png" or "PNG" in self._selected_filter:
                if suffix != ".png":
                    out_path = out_path.with_suffix(".png")
                saved = export_png(
                    export_array,
                    out_path,
                    bit_depth=8,
                    input_bit_depth=input_depth,
                    source_path=source_ser,
                )
                export_algo = "export_png"
            elif suffix in (".fits", ".fit") or "FITS" in self._selected_filter:
                if suffix not in (".fits", ".fit"):
                    out_path = out_path.with_suffix(".fits")
                saved = export_fits(
                    export_array,
                    out_path,
                    bit_depth=32,
                    input_bit_depth=input_depth,
                    source_path=source_ser,
                    algorithm="planetary_develop_v0.1",
                    keep_percent=self._result.selection.keep_percent,
                    source_sha256=self._result.provenance.input_sha256,
                )
                export_algo = "export_fits"
            else:
                if suffix not in (".tiff", ".tif"):
                    out_path = out_path.with_suffix(".tiff")
                saved = export_tiff(
                    export_array,
                    out_path,
                    bit_depth=16,
                    input_bit_depth=input_depth,
                    source_path=source_ser,
                    metadata={"developed": full_dev is not None},
                )
                export_algo = "export_tiff"

            prov_copy = copy.deepcopy(self._result.provenance)
            if full_dev is not None:
                prov_copy.add_operation(
                    algorithm="planetary_develop",
                    version=ASTRA_VERSION,
                    parameters=full_dev.to_provenance_dict(),
                    warnings=full_dev.warnings,
                )
            prov_copy.add_operation(
                algorithm=export_algo,
                version=ASTRA_VERSION,
                parameters={"output_name": saved.name},
            )
            prov_out = saved.with_name(f"{saved.stem}.provenance.json")
            prov_copy.save_json(prov_out)
            self.signals.finished.emit(saved.name, prov_out.name, prov_copy.to_json())
        except Exception as exc:  # pragma: no cover
            self.signals.failed.emit(str(exc))


class _ImagePane(QFrame):
    """Panel desplazable con escalado rápido inmediato y pase final suave sobre QPixmap cacheado."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("cardFrame")
        self._pixmap: QPixmap | None = None
        self._zoom_factor = 1.0
        self._fit_to_view = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self._title_label = QLabel(title)
        self._title_label.setObjectName("paneTitle")
        layout.addWidget(self._title_label)

        self._image_label = QLabel("Sin imagen cargada")
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setObjectName("imageCanvas")

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._scroll.setWidget(self._image_label)
        self._scroll.setMinimumHeight(180)
        layout.addWidget(self._scroll, 1)

    @property
    def displayed_pixmap_size(self) -> tuple[int, int]:
        pm = self._image_label.pixmap()
        if pm is None or pm.isNull():
            return (0, 0)
        return (pm.width(), pm.height())

    def set_pixmap(
        self,
        pixmap: QPixmap | None,
        zoom_factor: float,
        *,
        fit_to_view: bool,
        smooth: bool = True,
    ) -> None:
        self._pixmap = pixmap
        self.update_zoom(zoom_factor, fit_to_view=fit_to_view, smooth=smooth)

    def update_zoom(
        self,
        zoom_factor: float,
        *,
        fit_to_view: bool,
        smooth: bool = False,
    ) -> None:
        self._zoom_factor = zoom_factor
        self._fit_to_view = fit_to_view
        if self._pixmap is None or self._pixmap.isNull():
            self._image_label.setPixmap(QPixmap())
            self._image_label.setText("Sin imagen cargada")
            return

        self._image_label.setText("")
        mode = (
            Qt.TransformationMode.SmoothTransformation
            if smooth
            else Qt.TransformationMode.FastTransformation
        )
        if fit_to_view:
            viewport = self._scroll.viewport().size()
            target_w = max(64, viewport.width() - 12)
            target_h = max(64, viewport.height() - 12)
            scaled = self._pixmap.scaled(
                target_w,
                target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                mode,
            )
            self._image_label.setPixmap(scaled)
        else:
            target_w = max(1, int(round(self._pixmap.width() * zoom_factor)))
            target_h = max(1, int(round(self._pixmap.height() * zoom_factor)))
            scaled = self._pixmap.scaled(
                target_w,
                target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                mode,
            )
            self._image_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_to_view and self._pixmap is not None and not self._pixmap.isNull():
            self.update_zoom(self._zoom_factor, fit_to_view=True, smooth=False)


class ComparisonViewer(QWidget):
    """Visor responsivo Antes / Después con vista previa 1400 px en hilo secundario y exportación completa."""

    VIEW_SIDE_BY_SIDE = "side_by_side"
    VIEW_BEFORE = "before"
    VIEW_AFTER = "after"

    provenance_updated = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._before_full_array: np.ndarray | None = None
        self._raw_after_array: np.ndarray | None = None
        self._before_preview: np.ndarray | None = None
        self._after_preview_base: np.ndarray | None = None
        self._after_preview_rgb_aligned: np.ndarray | None = None
        self._cached_rgb_align_shifts: dict[str, dict[str, int | float]] | None = None

        self._before_pixmap_cached: QPixmap | None = None
        self._after_pixmap_cached: QPixmap | None = None
        self._result: PlanetaryPipelineResult | None = None
        self._before_is_bgr = False
        self._after_is_bgr = False
        self._zoom = 1.0
        self._fit_to_view = True
        self._latest_request_id = 0
        self._thread_pool = QThreadPool.globalInstance()

        # Debounce ágil de 50 ms para deslizadores (el cálculo corre fuera del hilo UI)
        self._develop_timer = QTimer(self)
        self._develop_timer.setSingleShot(True)
        self._develop_timer.setInterval(50)
        self._develop_timer.timeout.connect(self._dispatch_preview_develop)

        # Pase final con SmoothTransformation 120 ms tras soltar resize / QSplitter
        self._smooth_scale_timer = QTimer(self)
        self._smooth_scale_timer.setSingleShot(True)
        self._smooth_scale_timer.setInterval(120)
        self._smooth_scale_timer.timeout.connect(self._apply_smooth_zoom_pass)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # Barra superior de controles del visor
        controls = QHBoxLayout()
        controls.setSpacing(6)

        controls.addWidget(QLabel("Vista:"))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.view_mode_combo.setMinimumWidth(185)
        self.view_mode_combo.addItem("Lado a lado (Antes / Después)", self.VIEW_SIDE_BY_SIDE)
        self.view_mode_combo.addItem("Solo Antes (mejor frame)", self.VIEW_BEFORE)
        self.view_mode_combo.addItem("Solo Después (apilado)", self.VIEW_AFTER)
        self.view_mode_combo.currentIndexChanged.connect(self._apply_view_mode)
        controls.addWidget(self.view_mode_combo)

        self.toggle_btn = QPushButton("Alternar")
        self.toggle_btn.setToolTip("Alternar entre vista Antes y vista Después")
        self.toggle_btn.clicked.connect(self._toggle_before_after)
        controls.addWidget(self.toggle_btn)

        self.zoom_out_btn = QPushButton("−")
        self.zoom_out_btn.setMinimumWidth(28)
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        controls.addWidget(self.zoom_out_btn)

        self.zoom_label = QLabel("Zoom: Auto")
        self.zoom_label.setObjectName("monoValue")
        self.zoom_label.setMinimumWidth(72)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        controls.addWidget(self.zoom_label)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setMinimumWidth(28)
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        controls.addWidget(self.zoom_in_btn)

        self.fit_btn = QPushButton("Ajustar")
        self.fit_btn.clicked.connect(self.fit_view)
        controls.addWidget(self.fit_btn)

        self.reset_zoom_btn = QPushButton("100%")
        self.reset_zoom_btn.clicked.connect(self.reset_zoom)
        controls.addWidget(self.reset_zoom_btn)

        controls.addStretch(1)

        self.auto_stretch_checkbox = QCheckBox("Auto-stretch (pantalla)")
        self.auto_stretch_checkbox.setChecked(True)
        self.auto_stretch_checkbox.toggled.connect(self._on_auto_stretch_toggled)
        controls.addWidget(self.auto_stretch_checkbox)
        root.addLayout(controls)

        # QSplitter vertical: ~65% imágenes Antes/Después, ~35% Revelado + Resumen
        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        self.vertical_splitter.setChildrenCollapsible(False)
        self.vertical_splitter.splitterMoved.connect(self._on_splitter_moved)

        panes_widget = QWidget()
        panes_row = QHBoxLayout(panes_widget)
        panes_row.setContentsMargins(0, 0, 0, 0)
        panes_row.setSpacing(8)
        self.before_pane = _ImagePane("Antes — Mejor frame individual")
        self.after_pane = _ImagePane("Después — Resultado ASTRA")
        panes_row.addWidget(self.before_pane, 1)
        panes_row.addWidget(self.after_pane, 1)
        self.vertical_splitter.addWidget(panes_widget)

        bottom_scroll = QScrollArea()
        bottom_scroll.setObjectName("leftScrollArea")
        bottom_scroll.setFrameShape(QFrame.Shape.NoFrame)
        bottom_scroll.setWidgetResizable(True)
        bottom_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        bottom_container = QWidget()
        bottom_layout = QVBoxLayout(bottom_container)
        bottom_layout.setContentsMargins(0, 4, 4, 4)
        bottom_layout.setSpacing(8)

        bottom_layout.addWidget(self._build_develop_card())
        bottom_layout.addWidget(self._build_summary_card())

        bottom_scroll.setWidget(bottom_container)
        self.vertical_splitter.addWidget(bottom_scroll)
        self.vertical_splitter.setStretchFactor(0, 13)
        self.vertical_splitter.setStretchFactor(1, 7)
        self.vertical_splitter.setSizes([460, 250])

        root.addWidget(self.vertical_splitter, 1)
        self._apply_view_mode()
        self._set_develop_enabled(False)

    def _build_develop_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("cardFrame")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        title = QLabel("Revelado post-apilado (no destructivo)")
        title.setObjectName("sectionTitle")
        top_row.addWidget(title)

        top_row.addStretch(1)

        self.open_folder_btn = QPushButton("Abrir carpeta")
        self.open_folder_btn.setEnabled(False)
        self.open_folder_btn.clicked.connect(self._open_output_folder)
        top_row.addWidget(self.open_folder_btn)

        self.export_btn = QPushButton("Exportar imagen...")
        self.export_btn.setObjectName("primaryBtn")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_developed_image)
        top_row.addWidget(self.export_btn)
        layout.addLayout(top_row)

        presets_grid = QGridLayout()
        presets_grid.setHorizontalSpacing(6)
        presets_grid.setVerticalSpacing(4)
        self.preset_raw_btn = QPushButton("Crudo")
        self.preset_balanced_btn = QPushButton("Detalle equilibrado")
        self.preset_max_btn = QPushButton("Máximo detalle")
        self.preset_mineral_btn = QPushButton("Luna Mineral")
        self.reset_develop_btn = QPushButton("Restablecer")

        self.preset_raw_btn.clicked.connect(lambda: self.apply_develop_preset("raw"))
        self.preset_balanced_btn.clicked.connect(lambda: self.apply_develop_preset("balanced"))
        self.preset_max_btn.clicked.connect(lambda: self.apply_develop_preset("max_detail"))
        self.preset_mineral_btn.clicked.connect(lambda: self.apply_develop_preset("mineral_moon"))
        self.reset_develop_btn.clicked.connect(lambda: self.apply_develop_preset("raw"))

        presets_grid.addWidget(self.preset_raw_btn, 0, 0)
        presets_grid.addWidget(self.preset_balanced_btn, 0, 1)
        presets_grid.addWidget(self.preset_max_btn, 0, 2)
        presets_grid.addWidget(self.preset_mineral_btn, 1, 0)
        presets_grid.addWidget(self.reset_develop_btn, 1, 1)
        layout.addLayout(presets_grid)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)

        self.rgb_align_cb = QCheckBox("Alinear canales RGB (dispersión atmosférica)")
        self.rgb_align_cb.toggled.connect(self._schedule_develop)
        grid.addWidget(self.rgb_align_cb, 0, 0, 1, 3)

        self.detail_slider = QSlider(Qt.Orientation.Horizontal)
        self.detail_slider.setRange(0, 200)
        self.detail_slider.setValue(0)
        self.detail_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.detail_val_label = QLabel("0.00")
        self.detail_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("Detalle (Wavelets):"), 1, 0)
        grid.addWidget(self.detail_slider, 1, 1)
        grid.addWidget(self.detail_val_label, 1, 2)

        self.mineral_slider = QSlider(Qt.Orientation.Horizontal)
        self.mineral_slider.setRange(100, 600)
        self.mineral_slider.setValue(100)
        self.mineral_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.mineral_val_label = QLabel("1.00×")
        self.mineral_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("Color Mineral (Saturación):"), 2, 0)
        grid.addWidget(self.mineral_slider, 2, 1)
        grid.addWidget(self.mineral_val_label, 2, 2)

        self.highlight_slider = QSlider(Qt.Orientation.Horizontal)
        self.highlight_slider.setRange(0, 100)
        self.highlight_slider.setValue(0)
        self.highlight_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.highlight_val_label = QLabel("0.00")
        self.highlight_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("Protección altas luces:"), 3, 0)
        grid.addWidget(self.highlight_slider, 3, 1)
        grid.addWidget(self.highlight_val_label, 3, 2)

        layout.addLayout(grid)

        self.develop_status_label = QLabel(
            "El revelado actúa sobre el apilado en memoria sin modificar el .SER original ni el apilado crudo."
        )
        self.develop_status_label.setObjectName("mutedNotice")
        self.develop_status_label.setWordWrap(True)
        layout.addWidget(self.develop_status_label)
        return card

    def _build_summary_card(self) -> QFrame:
        summary_frame = QFrame()
        summary_frame.setObjectName("cardFrame")
        summary_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        form = QFormLayout(summary_frame)
        form.setContentsMargins(12, 8, 12, 8)
        form.setSpacing(5)

        self.output_path_value = QLabel("—")
        self.output_path_value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.output_path_value.setWordWrap(True)

        self.provenance_path_value = QLabel("—")
        self.provenance_path_value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.provenance_path_value.setWordWrap(True)

        self.sha256_value = QLabel("—")
        self.sha256_value.setObjectName("monoValue")
        self.sha256_value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.sha256_value.setWordWrap(True)

        self.frames_value = QLabel("—")
        self.frames_value.setWordWrap(True)
        self.multipoint_value = QLabel("—")
        self.multipoint_value.setWordWrap(True)
        self.color_balance_value = QLabel("—")
        self.color_balance_value.setWordWrap(True)
        self.timings_value = QLabel("—")
        self.timings_value.setWordWrap(True)

        self.warnings_value = QLabel("Sin advertencias")
        self.warnings_value.setObjectName("mutedNotice")
        self.warnings_value.setWordWrap(True)

        form.addRow("Imagen derivada:", self.output_path_value)
        form.addRow("Procedencia JSON:", self.provenance_path_value)
        form.addRow("SHA-256 original:", self.sha256_value)
        form.addRow("Frames:", self.frames_value)
        form.addRow("Alineación (APs):", self.multipoint_value)
        form.addRow("Balance de color:", self.color_balance_value)
        form.addRow("Tiempos por etapa:", self.timings_value)
        form.addRow("Avisos científicos:", self.warnings_value)
        return summary_frame

    def _set_develop_enabled(self, enabled: bool) -> None:
        for w in (
            self.preset_raw_btn,
            self.preset_balanced_btn,
            self.preset_max_btn,
            self.preset_mineral_btn,
            self.reset_develop_btn,
            self.rgb_align_cb,
            self.detail_slider,
            self.mineral_slider,
            self.highlight_slider,
            self.export_btn,
            self.open_folder_btn,
        ):
            w.setEnabled(enabled)

    def get_develop_params(self) -> dict[str, Any]:
        return {
            "rgb_align": self.rgb_align_cb.isChecked(),
            "detail_strength": self.detail_slider.value() / 100.0,
            "mineral_saturation": self.mineral_slider.value() / 100.0,
            "highlight_protection": self.highlight_slider.value() / 100.0,
        }

    def is_develop_active(self) -> bool:
        p = self.get_develop_params()
        return (
            p["rgb_align"]
            or p["detail_strength"] > 0.0
            or abs(p["mineral_saturation"] - 1.0) > 1e-6
            or p["highlight_protection"] > 0.0
        )

    def apply_develop_preset(self, preset_key: str) -> None:
        presets = {
            "raw": (False, 0, 100, 0),
            "balanced": (False, 75, 100, 25),
            "max_detail": (False, 150, 100, 45),
            "mineral_moon": (True, 90, 350, 35),
        }
        rgb_align, detail_v, mineral_v, hl_v = presets.get(preset_key, presets["raw"])
        for w in (self.rgb_align_cb, self.detail_slider, self.mineral_slider, self.highlight_slider):
            w.blockSignals(True)
        self.rgb_align_cb.setChecked(rgb_align)
        self.detail_slider.setValue(detail_v)
        self.mineral_slider.setValue(mineral_v)
        self.highlight_slider.setValue(hl_v)
        for w in (self.rgb_align_cb, self.detail_slider, self.mineral_slider, self.highlight_slider):
            w.blockSignals(False)

        self._update_develop_labels()
        self._dispatch_preview_develop()

    def _update_develop_labels(self) -> None:
        self.detail_val_label.setText(f"{self.detail_slider.value() / 100.0:.2f}")
        self.mineral_val_label.setText(f"{self.mineral_slider.value() / 100.0:.2f}×")
        self.highlight_val_label.setText(f"{self.highlight_slider.value() / 100.0:.2f}")

    def _on_develop_slider_changed(self) -> None:
        self._update_develop_labels()
        self._schedule_develop()

    def _schedule_develop(self) -> None:
        if self._after_preview_base is None:
            return
        self._develop_timer.start()

    def _rebuild_before_pixmap_cache(self) -> None:
        if self._before_preview is None:
            self._before_pixmap_cached = None
        else:
            self._before_pixmap_cached = array_to_display_pixmap(
                self._before_preview,
                auto_stretch=self.auto_stretch_checkbox.isChecked(),
                is_bgr=self._before_is_bgr,
            )
        self.before_pane.set_pixmap(
            self._before_pixmap_cached,
            self._zoom,
            fit_to_view=self._fit_to_view,
            smooth=True,
        )

    def _on_auto_stretch_toggled(self) -> None:
        self._rebuild_before_pixmap_cache()
        self._dispatch_preview_develop()

    def _dispatch_preview_develop(self) -> None:
        """Lanza el revelado de la vista previa (<=1400 px) en hilo secundario con coalescing."""
        if self._after_preview_base is None:
            return

        self._latest_request_id += 1
        req_id = self._latest_request_id
        params = self.get_develop_params()
        want_rgb_align = bool(params["rgb_align"])

        if want_rgb_align and self._after_preview_rgb_aligned is not None:
            base_for_task = self._after_preview_rgb_aligned
            run_rgb_align = False
        else:
            base_for_task = self._after_preview_base
            run_rgb_align = want_rgb_align

        task = _PreviewDevelopTask(
            request_id=req_id,
            latest_id_getter=lambda: self._latest_request_id,
            base_image=base_for_task,
            run_rgb_align=run_rgb_align,
            cached_rgb_shifts=self._cached_rgb_align_shifts if want_rgb_align else None,
            params=params,
            auto_stretch=self.auto_stretch_checkbox.isChecked(),
            is_bgr=self._after_is_bgr,
        )
        task.signals.finished.connect(self._on_preview_develop_ready)
        task.signals.failed.connect(self._on_preview_develop_failed)
        self._thread_pool.start(task)

    def _run_preview_develop(self) -> None:
        """Alias compatible que despacha el revelado asíncrono de vista previa."""
        self._dispatch_preview_develop()

    def _on_preview_develop_ready(
        self,
        request_id: int,
        qimg: QImage,
        rgb_aligned_cache: np.ndarray | None,
        rgb_shifts: dict[str, dict[str, int | float]] | None,
        params: dict[str, Any],
    ) -> None:
        # Guardar caché de RGB Align aunque llegue otra actualización de sliders
        if rgb_aligned_cache is not None:
            self._after_preview_rgb_aligned = rgb_aligned_cache
            self._cached_rgb_align_shifts = rgb_shifts

        # Descartar resultados obsoletos si el usuario siguió moviendo deslizadores
        if request_id != self._latest_request_id:
            return

        self._after_pixmap_cached = QPixmap.fromImage(qimg)
        self.after_pane.set_pixmap(
            self._after_pixmap_cached,
            self._zoom,
            fit_to_view=self._fit_to_view,
            smooth=True,
        )

        if not (
            params["rgb_align"]
            or params["detail_strength"] > 0.0
            or abs(params["mineral_saturation"] - 1.0) > 1e-6
            or params["highlight_protection"] > 0.0
        ):
            self.develop_status_label.setText(
                "Mostrando apilado crudo sin revelado post-apilado."
            )
            return

        extra = ""
        if params["rgb_align"] and rgb_shifts:
            r_s = rgb_shifts["red"]
            b_s = rgb_shifts["blue"]
            extra = (
                f" · RGB Align (cacheado) R=({r_s['dy']:+d},{r_s['dx']:+d}), "
                f"B=({b_s['dy']:+d},{b_s['dx']:+d}) px"
            )
        is_downsampled = (
            self._raw_after_array is not None
            and self._after_preview_base is not None
            and self._after_preview_base.shape != self._raw_after_array.shape
        )
        res_note = (
            " (vista previa rápida ≤1400 px; al exportar se procesa a resolución completa)"
            if is_downsampled
            else ""
        )
        self.develop_status_label.setText(
            f"Revelado activo: Wavelets={params['detail_strength']:.2f}, "
            f"Mineral={params['mineral_saturation']:.2f}×, "
            f"Altas luces={params['highlight_protection']:.2f}{extra}{res_note}."
        )

    def _on_preview_develop_failed(self, request_id: int, error_msg: str) -> None:
        if request_id != self._latest_request_id:
            return
        self.develop_status_label.setText(f"Error en vista previa de revelado: {error_msg}")

    def set_result(
        self,
        before_frame: np.ndarray,
        result: PlanetaryPipelineResult,
        *,
        before_is_bgr: bool = False,
        after_is_bgr: bool = False,
    ) -> None:
        """Actualiza el visor Antes/Después con caché ligero <=1400 px para fluidez 60 FPS."""
        self._result = result
        self._before_full_array = np.asarray(before_frame)
        self._raw_after_array = np.asarray(result.stacked_image)
        self._before_is_bgr = before_is_bgr
        self._after_is_bgr = after_is_bgr

        # Construir una sola vez vistas previas ligeras (lado mayor <= 1400 px, float32)
        self._before_preview = _downsample_for_preview(self._before_full_array, max_dim=PREVIEW_MAX_DIM)
        self._after_preview_base = _downsample_for_preview(self._raw_after_array, max_dim=PREVIEW_MAX_DIM)
        self._after_preview_rgb_aligned = None
        self._cached_rgb_align_shifts = None

        # Cachear QPixmap de Antes una sola vez
        self._rebuild_before_pixmap_cache()

        # Renderizar Después inicial de forma síncrona rápida sobre la vista previa ligera
        self._after_pixmap_cached = array_to_display_pixmap(
            self._after_preview_base,
            auto_stretch=self.auto_stretch_checkbox.isChecked(),
            is_bgr=self._after_is_bgr,
        )
        self.after_pane.set_pixmap(
            self._after_pixmap_cached,
            self._zoom,
            fit_to_view=self._fit_to_view,
            smooth=True,
        )

        self._set_develop_enabled(True)
        for w in (self.rgb_align_cb, self.detail_slider, self.mineral_slider, self.highlight_slider):
            w.blockSignals(True)
        self.rgb_align_cb.setChecked(False)
        self.detail_slider.setValue(0)
        self.mineral_slider.setValue(100)
        self.highlight_slider.setValue(0)
        for w in (self.rgb_align_cb, self.detail_slider, self.mineral_slider, self.highlight_slider):
            w.blockSignals(False)
        self._update_develop_labels()
        self.develop_status_label.setText(
            "Mostrando apilado crudo sin revelado post-apilado."
        )

        sel = result.selection
        timings = result.stage_timings
        self.output_path_value.setText(str(result.output_path))
        self.provenance_path_value.setText(str(result.provenance_path))
        self.sha256_value.setText(result.provenance.input_sha256)
        self.frames_value.setText(
            f"{sel.selected_count} apilados / {sel.discarded_count} descartados "
            f"(de {sel.total_frames} totales, {sel.keep_percent:.1f}%, referencia #{sel.reference_index})"
        )
        if result.multipoint_diagnostics is not None:
            mp = result.multipoint_diagnostics
            self.multipoint_value.setText(
                f"Multipunto ({mp.ap_size} px, overlap {mp.ap_overlap:.2f}) · "
                f"{mp.active_ap_count}/{mp.total_grid_aps} APs activos · "
                f"rechazos: {mp.rejected_local_shifts} · "
                f"despl. local medio: {mp.mean_local_shift_px:.2f} px (máx {mp.max_local_shift_px:.2f} px)"
            )
        else:
            self.multipoint_value.setText("Global (FFT)")

        cb = result.color_balance
        if cb is not None and cb.applied:
            self.color_balance_value.setText(
                f"{cb.mode} · ganancias: R={cb.gain_r:.3f}, G={cb.gain_g:.3f}, B={cb.gain_b:.3f}"
            )
        elif cb is not None and cb.warning:
            self.color_balance_value.setText(f"{cb.mode} (omitido)")
        else:
            self.color_balance_value.setText("Ninguno (datos crudos)")

        self.timings_value.setText(
            f"SHA-256: {timings.get('hash', 0.0):.3f} s  |  "
            f"Calidad: {timings.get('quality', 0.0):.3f} s  |  "
            f"Alineación+Apilado: {timings.get('align_stack', 0.0):.3f} s  |  "
            f"Exportación: {timings.get('export', 0.0):.3f} s  |  "
            f"Total: {timings.get('total', 0.0):.3f} s"
        )

        notices: list[str] = []
        if result.endianness_warning:
            notices.append(result.endianness_warning)
        if result.channel_order_converted:
            notices.append(
                f"Orden de canales normalizado automáticamente ({result.channel_order_converted})."
            )
        if cb is not None and cb.warning:
            notices.append(cb.warning)

        if notices:
            self.warnings_value.setText(" ".join(notices))
            self.warnings_value.setObjectName("warningNotice")
        else:
            self.warnings_value.setText("Sin advertencias")
            self.warnings_value.setObjectName("mutedNotice")
        self.warnings_value.style().unpolish(self.warnings_value)
        self.warnings_value.style().polish(self.warnings_value)

    def _open_output_folder(self) -> None:
        if self._result is None:
            return
        folder = self._result.output_path.parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _export_developed_image(self) -> None:
        if self._result is None or self._raw_after_array is None:
            return

        suggested = self._result.output_path.with_name(
            f"{self._result.output_path.stem}_developed.tiff"
        )
        selected_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Exportar imagen revelada",
            str(suggested),
            "TIFF 16-bit científico (*.tiff *.tif);;PNG listo para compartir (*.png);;FITS astronómico (*.fits *.fit)",
        )
        if not selected_path:
            return

        out_path = Path(selected_path)
        source_ser = Path(self._result.provenance.input_path)
        if out_path.resolve() in (source_ser.resolve(), self._result.output_path.resolve()):
            QMessageBox.warning(
                self,
                "Ruta protegida",
                "Elige un nombre de archivo nuevo para no sobrescribir ni el .SER original ni el apilado crudo.",
            )
            return

        self.export_btn.setEnabled(False)
        self.develop_status_label.setText(
            f"Exportando a resolución completa ({self._raw_after_array.shape[1]}×{self._raw_after_array.shape[0]})..."
        )
        task = _FullResExportTask(
            raw_image=self._raw_after_array,
            result=self._result,
            out_path=out_path,
            selected_filter=selected_filter,
            develop_active=self.is_develop_active(),
            develop_params=self.get_develop_params(),
        )
        task.signals.finished.connect(self._on_full_res_export_done)
        task.signals.failed.connect(self._on_full_res_export_failed)
        self._thread_pool.start(task)

    def _on_full_res_export_done(self, image_name: str, prov_name: str, prov_json: str) -> None:
        self.export_btn.setEnabled(True)
        self.develop_status_label.setText(
            f"Exportado a resolución completa: {image_name} + {prov_name}"
        )
        self.provenance_updated.emit(prov_json)

    def _on_full_res_export_failed(self, error_msg: str) -> None:
        self.export_btn.setEnabled(True)
        QMessageBox.critical(self, "Error al exportar imagen", error_msg)

    def clear(self) -> None:
        self._latest_request_id += 1
        self._result = None
        self._before_full_array = None
        self._raw_after_array = None
        self._before_preview = None
        self._after_preview_base = None
        self._after_preview_rgb_aligned = None
        self._cached_rgb_align_shifts = None
        self._before_pixmap_cached = None
        self._after_pixmap_cached = None
        self._set_develop_enabled(False)
        self.before_pane.set_pixmap(None, self._zoom, fit_to_view=self._fit_to_view)
        self.after_pane.set_pixmap(None, self._zoom, fit_to_view=self._fit_to_view)
        self.output_path_value.setText("—")
        self.provenance_path_value.setText("—")
        self.sha256_value.setText("—")
        self.frames_value.setText("—")
        self.multipoint_value.setText("—")
        self.color_balance_value.setText("—")
        self.timings_value.setText("—")
        self.warnings_value.setText("Sin advertencias")

    def set_view_mode(self, mode: str) -> None:
        index = self.view_mode_combo.findData(mode)
        if index >= 0:
            self.view_mode_combo.setCurrentIndex(index)

    def _apply_view_mode(self) -> None:
        mode = self.view_mode_combo.currentData()
        self.before_pane.setVisible(mode in (self.VIEW_SIDE_BY_SIDE, self.VIEW_BEFORE))
        self.after_pane.setVisible(mode in (self.VIEW_SIDE_BY_SIDE, self.VIEW_AFTER))
        self._refresh_zoom(smooth=True)

    def _toggle_before_after(self) -> None:
        current = self.view_mode_combo.currentData()
        if current == self.VIEW_AFTER:
            self.set_view_mode(self.VIEW_BEFORE)
        else:
            self.set_view_mode(self.VIEW_AFTER)

    def zoom_in(self) -> None:
        self._fit_to_view = False
        self._zoom = min(8.0, round(self._zoom * 1.25, 2))
        self._refresh_zoom(smooth=True)

    def zoom_out(self) -> None:
        self._fit_to_view = False
        self._zoom = max(0.25, round(self._zoom / 1.25, 2))
        self._refresh_zoom(smooth=True)

    def reset_zoom(self) -> None:
        self._fit_to_view = False
        self._zoom = 1.0
        self._refresh_zoom(smooth=True)

    def fit_view(self) -> None:
        self._fit_to_view = True
        self._refresh_zoom(smooth=True)

    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        if self._fit_to_view:
            self._refresh_zoom(smooth=False)
            self._smooth_scale_timer.start()

    def _apply_smooth_zoom_pass(self) -> None:
        if self._fit_to_view:
            self._refresh_zoom(smooth=True)

    def _refresh_zoom(self, *, smooth: bool = False) -> None:
        self.zoom_label.setText(
            "Zoom: Auto" if self._fit_to_view else f"Zoom: {int(round(self._zoom * 100))}%"
        )
        self.before_pane.update_zoom(self._zoom, fit_to_view=self._fit_to_view, smooth=smooth)
        self.after_pane.update_zoom(self._zoom, fit_to_view=self._fit_to_view, smooth=smooth)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_to_view:
            self._refresh_zoom(smooth=False)
            self._smooth_scale_timer.start()
