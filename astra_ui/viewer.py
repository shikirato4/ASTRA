"""Visor responsivo Antes / Después, panel de revelado asíncrono y exportación."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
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
from astra_core.io.load import LoadedStackedImage
from astra_core.planetary.develop import (
    DevelopParams,
    DevelopResult,
    compute_rgb_histogram,
    develop_params_from_preset_dict,
    develop_params_to_preset_dict,
    develop_planetary_image,
    suggest_develop_params,
)
from astra_core.planetary.drizzle import (
    ConfidenceColormap,
    DrizzleMetrics,
    export_confidence_map,
    render_confidence_heatmap,
)
from astra_core.planetary.stack import PlanetaryPipelineResult
from astra_core.provenance.record import ProvenanceRecord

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
    finished = Signal(int, object, object, object, object, object, object)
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
        max_value: float | None,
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
        self._max_value = max_value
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
                    max_value=self._max_value,
                    output_dtype=np.float32,
                )
                rgb_aligned_cache = aligned_res.image
                rgb_shifts = aligned_res.rgb_align_shifts
                work_base = rgb_aligned_cache

            if self._request_id != self._latest_id_getter():
                return

            has_tonal = (
                bool(self._params.get("auto_neutralize_color", False))
                or self._params["detail_strength"] > 0.0
                or abs(self._params["mineral_saturation"] - 1.0) > 1e-6
                or self._params.get("black_point", 0.0) > 0.0
                or self._params.get("white_point", 1.0) < 1.0
                or abs(self._params.get("gamma", 1.0) - 1.0) > 1e-6
                or self._params["highlight_protection"] > 0.0
                or abs(float(self._params.get("temperature", 0.0))) > 1e-6
                or abs(float(self._params.get("tint", 0.0))) > 1e-6
                or abs(float(self._params.get("vibrance", 0.0))) > 1e-6
                or abs(float(self._params.get("sat_red_ochre", 0.0))) > 1e-6
                or abs(float(self._params.get("sat_yellow", 0.0))) > 1e-6
                or abs(float(self._params.get("sat_blue_cyan", 0.0))) > 1e-6
                or any(
                    abs(float(g) - 1.0) > 1e-6
                    for g in self._params.get("color_gains", (1.0, 1.0, 1.0))
                )
            )
            applied_meta: dict[str, Any] = {}
            if has_tonal:
                dev = develop_planetary_image(
                    work_base,
                    rgb_align=False,
                    auto_neutralize_color=bool(self._params.get("auto_neutralize_color", False)),
                    detail_strength=self._params["detail_strength"],
                    mineral_saturation=self._params["mineral_saturation"],
                    black_point=self._params.get("black_point", 0.0),
                    white_point=self._params.get("white_point", 1.0),
                    gamma=self._params.get("gamma", 1.0),
                    highlight_protection=self._params["highlight_protection"],
                    color_gains=tuple(self._params.get("color_gains", (1.0, 1.0, 1.0))),
                    temperature=float(self._params.get("temperature", 0.0)),
                    tint=float(self._params.get("tint", 0.0)),
                    vibrance=float(self._params.get("vibrance", 0.0)),
                    sat_red_ochre=float(self._params.get("sat_red_ochre", 0.0)),
                    sat_yellow=float(self._params.get("sat_yellow", 0.0)),
                    sat_blue_cyan=float(self._params.get("sat_blue_cyan", 0.0)),
                    max_value=self._max_value,
                    output_dtype=np.float32,
                )
                display_arr = dev.image
                applied_meta = dev.parameters
            else:
                display_arr = work_base

            if self._request_id != self._latest_id_getter():
                return

            hist_input = (
                display_arr[:, :, ::-1]
                if (self._is_bgr and display_arr.ndim == 3 and display_arr.shape[2] == 3)
                else display_arr
            )
            hist_data = compute_rgb_histogram(
                hist_input,
                bins=256,
                max_value=self._max_value,
            )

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
                applied_meta,
                hist_data,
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
        provenance: ProvenanceRecord,
        out_path: Path,
        selected_filter: str,
        *,
        keep_percent: float | None = None,
        develop_active: bool,
        develop_params: dict[str, Any],
    ) -> None:
        super().__init__()
        self._raw_image = raw_image
        self._provenance = provenance
        self._keep_percent = keep_percent
        self._out_path = out_path
        self._selected_filter = selected_filter
        self._develop_active = develop_active
        self._develop_params = develop_params
        self.signals = _ExportWorkerSignals()

    def run(self) -> None:
        try:
            source_path = Path(self._provenance.input_path)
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
                self._provenance.input_metadata.get("pixel_depth_per_plane", 16)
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
                    source_path=source_path,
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
                    source_path=source_path,
                    algorithm="planetary_develop_v0.2",
                    keep_percent=self._keep_percent,
                    source_sha256=self._provenance.input_sha256,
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
                    source_path=source_path,
                    metadata={"developed": full_dev is not None},
                )
                export_algo = "export_tiff"

            prov_copy = copy.deepcopy(self._provenance)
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
    """Panel desplazable 60 FPS con zoom por rueda y paneo sincronizado (clic y arrastrar)."""

    wheel_zoom_requested = Signal(float)
    pan_fraction_changed = Signal(float, float)

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("cardFrame")
        self._pixmap: QPixmap | None = None
        self._zoom_factor = 1.0
        self._fit_to_view = True
        self._empty_text = "Sin imagen cargada"
        self._dragging = False
        self._drag_last_pos = QPoint()
        self._syncing_pan = False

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
        self._scroll.setMinimumHeight(160)
        self._scroll.viewport().installEventFilter(self)
        self._scroll.horizontalScrollBar().valueChanged.connect(self._on_scrollbar_moved)
        self._scroll.verticalScrollBar().valueChanged.connect(self._on_scrollbar_moved)
        layout.addWidget(self._scroll, 1)

    @property
    def displayed_pixmap_size(self) -> tuple[int, int]:
        pm = self._image_label.pixmap()
        if pm is None or pm.isNull():
            return (0, 0)
        return (pm.width(), pm.height())

    def set_title(self, title: str) -> None:
        self._title_label.setText(title)

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        if self._pixmap is None or self._pixmap.isNull():
            self._image_label.setText(text)

    def get_pan_fraction(self) -> tuple[float, float]:
        """Devuelve el centro visible normalizado ``(fx, fy)`` en ``[0.0, 1.0]``."""
        hbar = self._scroll.horizontalScrollBar()
        vbar = self._scroll.verticalScrollBar()
        fx = (hbar.value() / hbar.maximum()) if hbar.maximum() > 0 else 0.5
        fy = (vbar.value() / vbar.maximum()) if vbar.maximum() > 0 else 0.5
        return (float(np.clip(fx, 0.0, 1.0)), float(np.clip(fy, 0.0, 1.0)))

    def set_pan_fraction(self, fx: float, fy: float) -> None:
        """Aplica una posición normalizada ``(fx, fy)`` sin disparar bucle de señales."""
        hbar = self._scroll.horizontalScrollBar()
        vbar = self._scroll.verticalScrollBar()
        self._syncing_pan = True
        try:
            if hbar.maximum() > 0:
                hbar.setValue(int(round(np.clip(fx, 0.0, 1.0) * hbar.maximum())))
            if vbar.maximum() > 0:
                vbar.setValue(int(round(np.clip(fy, 0.0, 1.0) * vbar.maximum())))
        finally:
            self._syncing_pan = False

    def _on_scrollbar_moved(self, _value: int) -> None:
        if self._syncing_pan or self._fit_to_view:
            return
        fx, fy = self.get_pan_fraction()
        self.pan_fraction_changed.emit(fx, fy)

    def eventFilter(self, obj, event) -> bool:
        if obj is self._scroll.viewport():
            etype = event.type()
            if etype == QEvent.Type.Wheel:
                delta = event.angleDelta().y()
                if delta != 0:
                    self.wheel_zoom_requested.emit(1.25 if delta > 0 else 0.8)
                    return True
            elif etype == QEvent.Type.MouseButtonPress:
                if event.button() == Qt.MouseButton.LeftButton and not self._fit_to_view:
                    self._dragging = True
                    self._drag_last_pos = event.position().toPoint()
                    self._scroll.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                    return True
            elif etype == QEvent.Type.MouseMove and self._dragging:
                cur_pos = event.position().toPoint()
                delta = cur_pos - self._drag_last_pos
                self._drag_last_pos = cur_pos
                hbar = self._scroll.horizontalScrollBar()
                vbar = self._scroll.verticalScrollBar()
                self._syncing_pan = True
                try:
                    hbar.setValue(hbar.value() - delta.x())
                    vbar.setValue(vbar.value() - delta.y())
                finally:
                    self._syncing_pan = False
                fx, fy = self.get_pan_fraction()
                self.pan_fraction_changed.emit(fx, fy)
                return True
            elif etype == QEvent.Type.MouseButtonRelease and self._dragging:
                self._dragging = False
                self._scroll.viewport().setCursor(
                    Qt.CursorShape.ArrowCursor
                    if self._fit_to_view
                    else Qt.CursorShape.OpenHandCursor
                )
                return True
        return super().eventFilter(obj, event)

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
        prev_fx, prev_fy = self.get_pan_fraction()
        self._zoom_factor = zoom_factor
        self._fit_to_view = fit_to_view
        self._scroll.viewport().setCursor(
            Qt.CursorShape.ArrowCursor if fit_to_view else Qt.CursorShape.OpenHandCursor
        )
        if self._pixmap is None or self._pixmap.isNull():
            self._image_label.setPixmap(QPixmap())
            self._image_label.setText(self._empty_text)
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
            self.set_pan_fraction(prev_fx, prev_fy)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_to_view and self._pixmap is not None and not self._pixmap.isNull():
            self.update_zoom(self._zoom_factor, fit_to_view=True, smooth=False)


class _SwipeCanvas(QWidget):
    """Lienzo interactivo 60 FPS para comparación tipo cortina (Antes ↔ Después)."""

    split_changed = Signal(float)
    wheel_zoom_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._before_pm: QPixmap | None = None
        self._after_pm: QPixmap | None = None
        self._split_ratio = 0.5
        self._dragging_split = False
        self._zoom = 1.0
        self._fit_to_view = True
        self.setMinimumHeight(160)
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.setMouseTracking(True)

    @property
    def split_ratio(self) -> float:
        return self._split_ratio

    def set_split_ratio(self, ratio: float) -> None:
        clamped = float(np.clip(ratio, 0.0, 1.0))
        if abs(clamped - self._split_ratio) > 1e-6:
            self._split_ratio = clamped
            self.split_changed.emit(clamped)
            self.update()

    def set_pixmaps(
        self,
        before_pm: QPixmap | None,
        after_pm: QPixmap | None,
        *,
        zoom: float = 1.0,
        fit_to_view: bool = True,
    ) -> None:
        self._before_pm = before_pm
        self._after_pm = after_pm
        self._zoom = zoom
        self._fit_to_view = fit_to_view
        self.update()

    def _compute_target_rect(self) -> QRect:
        ref_pm = self._after_pm if (self._after_pm is not None and not self._after_pm.isNull()) else self._before_pm
        if ref_pm is None or ref_pm.isNull():
            return QRect()
        cw = max(1, self.width() - 12)
        ch = max(1, self.height() - 12)
        if self._fit_to_view:
            scale = min(cw / max(1, ref_pm.width()), ch / max(1, ref_pm.height()))
        else:
            scale = self._zoom
        tw = max(1, int(round(ref_pm.width() * scale)))
        th = max(1, int(round(ref_pm.height() * scale)))
        x0 = (self.width() - tw) // 2
        y0 = (self.height() - th) // 2
        return QRect(x0, y0, tw, th)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#090d12"))
        target = self._compute_target_rect()
        if target.isEmpty():
            painter.setPen(QColor("#6d7f96"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Sin imagen cargada")
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        split_x = target.left() + int(round(target.width() * self._split_ratio))

        # Derecha: Después
        if self._after_pm is not None and not self._after_pm.isNull():
            painter.save()
            painter.setClipRect(QRect(split_x, target.top(), target.right() - split_x + 1, target.height()))
            painter.drawPixmap(target, self._after_pm)
            painter.restore()

        # Izquierda: Antes (alineado al mismo target rect incluso si 1.0x vs Drizzle 2.0x)
        if self._before_pm is not None and not self._before_pm.isNull():
            painter.save()
            painter.setClipRect(QRect(target.left(), target.top(), max(0, split_x - target.left()), target.height()))
            painter.drawPixmap(target, self._before_pm)
            painter.restore()

        # Línea divisoria y tirador central
        pen = QPen(QColor("#7cc0ff"), 2)
        painter.setPen(pen)
        painter.drawLine(split_x, target.top(), split_x, target.bottom())

        cy = target.center().y()
        handle_rect = QRect(split_x - 14, cy - 14, 28, 28)
        painter.setBrush(QColor(22, 30, 42, 220))
        painter.drawEllipse(handle_rect)
        painter.setPen(QColor("#e6edf3"))
        painter.drawText(handle_rect, Qt.AlignmentFlag.AlignCenter, "◄►")

        # Etiquetas discretas Antes / Después
        painter.setPen(QColor("#e6edf3"))
        badge_l = QRect(target.left() + 8, target.top() + 8, 62, 20)
        badge_r = QRect(target.right() - 78, target.top() + 8, 70, 20)
        painter.fillRect(badge_l, QColor(9, 13, 18, 175))
        painter.fillRect(badge_r, QColor(9, 13, 18, 175))
        painter.drawText(badge_l, Qt.AlignmentFlag.AlignCenter, "Antes")
        painter.drawText(badge_r, Qt.AlignmentFlag.AlignCenter, "Después")

    def _update_split_from_x(self, x_pos: float) -> None:
        target = self._compute_target_rect()
        if target.width() <= 0:
            return
        self.set_split_ratio((x_pos - target.left()) / float(target.width()))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging_split = True
            self._update_split_from_x(event.position().x())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging_split:
            self._update_split_from_x(event.position().x())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging_split:
            self._dragging_split = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self.wheel_zoom_requested.emit(1.25 if delta > 0 else 0.8)
            event.accept()
            return
        super().wheelEvent(event)


class _SwipeImagePane(QFrame):
    """Contenedor con título para el lienzo de comparación tipo Cortina (Swipe)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("cardFrame")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self._title_label = QLabel("Cortina interactiva — Arrastra para comparar Antes ↔ Después")
        self._title_label.setObjectName("paneTitle")
        layout.addWidget(self._title_label)

        self.canvas = _SwipeCanvas()
        layout.addWidget(self.canvas, 1)

    def set_pixmaps(
        self,
        before_pm: QPixmap | None,
        after_pm: QPixmap | None,
        *,
        zoom: float = 1.0,
        fit_to_view: bool = True,
    ) -> None:
        self.canvas.set_pixmaps(before_pm, after_pm, zoom=zoom, fit_to_view=fit_to_view)


class _RgbHistogramWidget(QWidget):
    """Widget compacto de histograma RGB en vivo dibujado con ``QPainter`` (escala ``log1p``)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(74)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._hist: dict[str, Any] | None = None
        self._black_point: float = 0.0
        self._white_point: float = 1.0

    @property
    def histogram_data(self) -> dict[str, Any] | None:
        return self._hist

    def set_histogram(
        self,
        hist_data: dict[str, Any] | None,
        *,
        black_point: float = 0.0,
        white_point: float = 1.0,
    ) -> None:
        self._hist = hist_data
        self._black_point = float(np.clip(black_point, 0.0, 1.0))
        self._white_point = float(np.clip(white_point, 0.0, 1.0))
        self.update()

    def set_level_markers(self, *, black_point: float, white_point: float) -> None:
        self._black_point = float(np.clip(black_point, 0.0, 1.0))
        self._white_point = float(np.clip(white_point, 0.0, 1.0))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(1, 1, -1, -1)
        if rect.width() < 12 or rect.height() < 12:
            painter.end()
            return

        # Fondo oscuro estilo ASTRA con borde sutil
        painter.setPen(QPen(QColor("#2c3444"), 1))
        painter.setBrush(QColor("#111621"))
        painter.drawRoundedRect(rect, 4, 4)

        inner = rect.adjusted(4, 4, -4, -4)
        w = float(inner.width())
        h = float(inner.height())

        # Líneas guía verticales en 25%, 50%, 75%
        painter.setPen(QPen(QColor(255, 255, 255, 18), 1, Qt.PenStyle.DotLine))
        for frac in (0.25, 0.5, 0.75):
            gx = inner.left() + frac * w
            painter.drawLine(QPointF(gx, inner.top()), QPointF(gx, inner.bottom()))

        if self._hist is None:
            painter.setPen(QColor("#6c7890"))
            painter.drawText(inner, Qt.AlignmentFlag.AlignCenter, "Histograma RGB")
            painter.end()
            return

        is_rgb = bool(self._hist.get("is_rgb", True))
        channels = (
            [
                ("r", QColor(235, 87, 87, 190), QColor(235, 87, 87, 52)),
                ("g", QColor(82, 210, 130, 190), QColor(82, 210, 130, 52)),
                ("b", QColor(90, 165, 250, 195), QColor(90, 165, 250, 52)),
            ]
            if is_rgb
            else [
                ("l", QColor(210, 218, 232, 210), QColor(180, 192, 212, 70)),
            ]
        )

        # Escala log1p compartida entre canales para que el cielo negro (bin 0) no aplaste la señal
        log_curves: list[tuple[np.ndarray, QColor, QColor]] = []
        global_max = 0.0
        for key, stroke_col, fill_col in channels:
            arr = self._hist.get(key)
            if arr is None or len(arr) < 2:
                continue
            logged = np.log1p(np.asarray(arr, dtype=np.float64))
            peak = float(np.max(logged)) if logged.size else 0.0
            if peak > global_max:
                global_max = peak
            log_curves.append((logged, stroke_col, fill_col))

        if global_max > 0.0:
            for logged, stroke_col, fill_col in log_curves:
                n = len(logged)
                norm_y = logged / global_max
                path = QPainterPath()
                fill_path = QPainterPath()
                fill_path.moveTo(inner.left(), inner.bottom())
                for i in range(n):
                    x = inner.left() + (i / (n - 1)) * w
                    y = inner.bottom() - float(norm_y[i]) * (h - 2.0)
                    if i == 0:
                        path.moveTo(x, y)
                    else:
                        path.lineTo(x, y)
                    fill_path.lineTo(x, y)
                fill_path.lineTo(inner.right(), inner.bottom())
                fill_path.closeSubpath()

                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(fill_col)
                painter.drawPath(fill_path)
                painter.setPen(QPen(stroke_col, 1.25))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)

        # Marcas verticales sutiles de Punto negro y Punto blanco
        if self._black_point > 0.0:
            bx = inner.left() + self._black_point * w
            painter.setPen(QPen(QColor(220, 228, 240, 150), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(bx, inner.top()), QPointF(bx, inner.bottom()))
        if self._white_point < 1.0:
            wx = inner.left() + self._white_point * w
            painter.setPen(QPen(QColor(250, 204, 21, 185), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(wx, inner.top()), QPointF(wx, inner.bottom()))

        # Indicador visual de recorte en altas luces (> 0.1%)
        clip_hi = float(self._hist.get("clipped_high_pct", 0.0))
        if clip_hi > 0.1:
            badge_text = f"Clip {clip_hi:.1f}%"
            fm = painter.fontMetrics()
            bw = fm.horizontalAdvance(badge_text) + 10
            bh = fm.height() + 2
            badge_rect = QRect(int(inner.right() - bw - 2), int(inner.top() + 1), bw, bh)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(217, 70, 58, 210))
            painter.drawRoundedRect(badge_rect, 3, 3)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)

        painter.end()


class ComparisonViewer(QWidget):
    """Visor responsivo Antes / Después con vista previa 1400 px en hilo secundario y exportación completa."""

    VIEW_SIDE_BY_SIDE = "side_by_side"
    VIEW_SWIPE = "swipe"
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
        self._auto_color_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._last_auto_diagnostics: dict[str, Any] | None = None
        self._image_max_value: float | None = None

        self._before_pixmap_cached: QPixmap | None = None
        self._after_pixmap_cached: QPixmap | None = None
        self._result: PlanetaryPipelineResult | None = None
        self._loaded_provenance: ProvenanceRecord | None = None
        self._loaded_stack_path: Path | None = None
        self._before_is_bgr = False
        self._after_is_bgr = False
        self._zoom = 1.0
        self._fit_to_view = True
        self._latest_request_id = 0
        self._thread_pool = QThreadPool.globalInstance()

        # Historial determinista Undo / Redo de DevelopParams (máx. 50 estados)
        self._history_max = 50
        self._undo_stack: list[tuple[DevelopParams, str | None]] = []
        self._redo_stack: list[tuple[DevelopParams, str | None]] = []
        self._active_preset_key: str | None = None
        self._restoring_history = False

        # Atajos de teclado estándar para Deshacer / Rehacer
        self._undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        self._undo_shortcut.activated.connect(self.undo_develop)
        self._redo_shortcut = QShortcut(QKeySequence.StandardKey.Redo, self)
        self._redo_shortcut.activated.connect(self.redo_develop)
        self._redo_ctrl_y_shortcut = QShortcut(QKeySequence("Ctrl+Y"), self)
        self._redo_ctrl_y_shortcut.activated.connect(self.redo_develop)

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

        # Barra superior de controles del visor (compacta para evitar recortes en 1280x800 y 1366x768)
        controls = QHBoxLayout()
        controls.setSpacing(4)

        controls.addWidget(QLabel("Vista:"))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.view_mode_combo.setMinimumContentsLength(6)
        self.view_mode_combo.setMinimumWidth(0)
        self.view_mode_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.view_mode_combo.addItem("Lado a lado (Antes / Después)", self.VIEW_SIDE_BY_SIDE)
        self.view_mode_combo.addItem("Cortina (Antes ↔ Después)", self.VIEW_SWIPE)
        self.view_mode_combo.addItem("Solo Antes (mejor frame)", self.VIEW_BEFORE)
        self.view_mode_combo.addItem("Solo Después (apilado)", self.VIEW_AFTER)
        self.view_mode_combo.currentIndexChanged.connect(self._apply_view_mode)
        controls.addWidget(self.view_mode_combo, 1)

        compact_btn_qss = "QPushButton { padding: 4px 8px; }"
        self.toggle_btn = QPushButton("Alternar")
        self.toggle_btn.setStyleSheet(compact_btn_qss)
        self.toggle_btn.setToolTip("Alternar entre vista Antes y vista Después")
        self.toggle_btn.clicked.connect(self._toggle_before_after)
        controls.addWidget(self.toggle_btn)

        self.zoom_out_btn = QPushButton("−")
        self.zoom_out_btn.setStyleSheet("QPushButton { padding: 4px 4px; }")
        self.zoom_out_btn.setFixedWidth(26)
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        controls.addWidget(self.zoom_out_btn)

        self.zoom_label = QLabel("Zoom: Auto")
        self.zoom_label.setObjectName("monoValue")
        self.zoom_label.setMinimumWidth(58)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        controls.addWidget(self.zoom_label)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_in_btn.setStyleSheet("QPushButton { padding: 4px 4px; }")
        self.zoom_in_btn.setFixedWidth(26)
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        controls.addWidget(self.zoom_in_btn)

        self.fit_btn = QPushButton("Ajustar")
        self.fit_btn.setStyleSheet(compact_btn_qss)
        self.fit_btn.setToolTip("Alternar rápidamente entre Encajar (Auto) y 100%")
        self.fit_btn.clicked.connect(self._toggle_fit_or_100)
        controls.addWidget(self.fit_btn)

        self.reset_zoom_btn = QPushButton("100%")
        self.reset_zoom_btn.setStyleSheet(compact_btn_qss)
        self.reset_zoom_btn.clicked.connect(self.reset_zoom)
        controls.addWidget(self.reset_zoom_btn)

        self.auto_stretch_checkbox = QCheckBox("Auto-stretch")
        self.auto_stretch_checkbox.setToolTip("Estirado visual asinh solo en pantalla (no altera datos)")
        self.auto_stretch_checkbox.setChecked(True)
        self.auto_stretch_checkbox.toggled.connect(self._on_auto_stretch_toggled)
        controls.addWidget(self.auto_stretch_checkbox)
        root.addLayout(controls)

        # QSplitter vertical: ~60% imágenes Antes/Después o Cortina, ~40% Revelado + Resumen
        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        self.vertical_splitter.setChildrenCollapsible(False)
        self.vertical_splitter.splitterMoved.connect(self._on_splitter_moved)

        panes_widget = QWidget()
        panes_row = QHBoxLayout(panes_widget)
        panes_row.setContentsMargins(0, 0, 0, 0)
        panes_row.setSpacing(8)
        self.before_pane = _ImagePane("Antes — Mejor frame individual")
        self.after_pane = _ImagePane("Después — Resultado ASTRA")
        self.swipe_pane = _SwipeImagePane()
        self.swipe_pane.setVisible(False)

        # Conectar rueda del ratón y paneo sincronizado entre Antes y Después
        self.before_pane.wheel_zoom_requested.connect(self._on_wheel_zoom)
        self.after_pane.wheel_zoom_requested.connect(self._on_wheel_zoom)
        self.swipe_pane.canvas.wheel_zoom_requested.connect(self._on_wheel_zoom)
        self.before_pane.pan_fraction_changed.connect(self.after_pane.set_pan_fraction)
        self.after_pane.pan_fraction_changed.connect(self.before_pane.set_pan_fraction)

        panes_row.addWidget(self.before_pane, 1)
        panes_row.addWidget(self.after_pane, 1)
        panes_row.addWidget(self.swipe_pane, 1)
        self.vertical_splitter.addWidget(panes_widget)

        bottom_scroll = QScrollArea()
        bottom_scroll.setObjectName("leftScrollArea")
        bottom_scroll.setFrameShape(QFrame.Shape.NoFrame)
        bottom_scroll.setWidgetResizable(True)
        bottom_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.bottom_scroll = bottom_scroll

        bottom_container = QWidget()
        bottom_layout = QVBoxLayout(bottom_container)
        bottom_layout.setContentsMargins(0, 4, 6, 14)
        bottom_layout.setSpacing(8)

        bottom_layout.addWidget(self._build_develop_card())
        bottom_layout.addWidget(self._build_summary_card())
        bottom_layout.addStretch(1)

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

        title = QLabel("Revelado post-apilado (no destructivo)")
        title.setObjectName("sectionTitle")
        title.setWordWrap(True)
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(title)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        self.open_folder_btn = QPushButton("Abrir carpeta")
        self.open_folder_btn.setMinimumWidth(0)
        self.open_folder_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.open_folder_btn.setEnabled(False)
        self.open_folder_btn.clicked.connect(self._open_output_folder)
        top_row.addWidget(self.open_folder_btn, 1)

        self.export_btn = QPushButton("Exportar imagen...")
        self.export_btn.setObjectName("primaryBtn")
        self.export_btn.setMinimumWidth(0)
        self.export_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self._export_developed_image)
        top_row.addWidget(self.export_btn, 1)
        layout.addLayout(top_row)

        # Fila compacta de Historial (Undo/Redo) y Presets de usuario (.json)
        tools_row = QHBoxLayout()
        tools_row.setSpacing(4)

        self.undo_btn = QPushButton("↶")
        self.undo_btn.setToolTip("Deshacer último cambio de revelado (Ctrl+Z)")
        self.undo_btn.setFixedWidth(32)
        self.undo_btn.setStyleSheet("QPushButton { padding: 3px 4px; }")
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self.undo_develop)
        tools_row.addWidget(self.undo_btn)

        self.redo_btn = QPushButton("↷")
        self.redo_btn.setToolTip("Rehacer cambio de revelado (Ctrl+Y)")
        self.redo_btn.setFixedWidth(32)
        self.redo_btn.setStyleSheet("QPushButton { padding: 3px 4px; }")
        self.redo_btn.setEnabled(False)
        self.redo_btn.clicked.connect(self.redo_develop)
        tools_row.addWidget(self.redo_btn)

        self.save_preset_btn = QPushButton("Guardar preset...")
        self.save_preset_btn.setToolTip("Guardar configuración actual de revelado en un archivo .json")
        self.save_preset_btn.setMinimumWidth(0)
        self.save_preset_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.save_preset_btn.setEnabled(False)
        self.save_preset_btn.clicked.connect(self._on_save_preset_clicked)
        tools_row.addWidget(self.save_preset_btn, 1)

        self.load_preset_btn = QPushButton("Cargar preset...")
        self.load_preset_btn.setToolTip("Cargar configuración de revelado desde un archivo .json")
        self.load_preset_btn.setMinimumWidth(0)
        self.load_preset_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.load_preset_btn.setEnabled(False)
        self.load_preset_btn.clicked.connect(self._on_load_preset_clicked)
        tools_row.addWidget(self.load_preset_btn, 1)
        layout.addLayout(tools_row)

        presets_grid = QGridLayout()
        presets_grid.setHorizontalSpacing(6)
        presets_grid.setVerticalSpacing(4)
        self.preset_raw_btn = QPushButton("Crudo")
        self.preset_balanced_btn = QPushButton("Equilibrado")
        self.preset_max_btn = QPushButton("Máximo detalle")
        self.preset_mineral_btn = QPushButton("Luna Mineral")
        self.auto_develop_btn = QPushButton("Auto-revelado")
        self.auto_develop_btn.setToolTip(
            "Auto-revelado científico: calcula parámetros deterministas a partir del ruido MAD, "
            "dispersión RGB, percentil 99.5% y balance neutro (sin IA generativa)."
        )
        self.reset_develop_btn = QPushButton("Restablecer")

        for btn in (
            self.preset_raw_btn,
            self.preset_balanced_btn,
            self.preset_max_btn,
            self.preset_mineral_btn,
            self.auto_develop_btn,
            self.reset_develop_btn,
        ):
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        self._preset_buttons: dict[str, QPushButton] = {
            "raw": self.preset_raw_btn,
            "balanced": self.preset_balanced_btn,
            "max_detail": self.preset_max_btn,
            "mineral_moon": self.preset_mineral_btn,
            "auto": self.auto_develop_btn,
        }
        for preset_btn in self._preset_buttons.values():
            preset_btn.setCheckable(True)
            preset_btn.setProperty("presetButton", True)

        self.preset_raw_btn.clicked.connect(lambda: self.apply_develop_preset("raw"))
        self.preset_balanced_btn.clicked.connect(lambda: self.apply_develop_preset("balanced"))
        self.preset_max_btn.clicked.connect(lambda: self.apply_develop_preset("max_detail"))
        self.preset_mineral_btn.clicked.connect(lambda: self.apply_develop_preset("mineral_moon"))
        self.auto_develop_btn.clicked.connect(self.apply_auto_develop)
        self.reset_develop_btn.clicked.connect(lambda: self.apply_develop_preset("raw"))

        presets_grid.addWidget(self.preset_raw_btn, 0, 0)
        presets_grid.addWidget(self.preset_balanced_btn, 0, 1)
        presets_grid.addWidget(self.preset_max_btn, 1, 0)
        presets_grid.addWidget(self.preset_mineral_btn, 1, 1)
        presets_grid.addWidget(self.auto_develop_btn, 2, 0)
        presets_grid.addWidget(self.reset_develop_btn, 2, 1)
        layout.addLayout(presets_grid)

        # Histograma RGB en vivo (log1p, marcas de P. negro / P. blanco y aviso de recorte)
        self.histogram_widget = _RgbHistogramWidget()
        layout.addWidget(self.histogram_widget)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)

        self.rgb_align_cb = QCheckBox("Alinear canales RGB")
        self.rgb_align_cb.setToolTip("Corrige dispersión atmosférica alineando canales R y B respecto a G")
        self.rgb_align_cb.setMinimumWidth(0)
        self.rgb_align_cb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.rgb_align_cb.toggled.connect(self._on_rgb_align_toggled)
        grid.addWidget(self.rgb_align_cb, 0, 0, 1, 3)

        self.auto_neutralize_cb = QCheckBox("Balance de color neutro (quitar tinte)")
        self.auto_neutralize_cb.setToolTip(
            "Neutraliza el pedestal de fondo por canal (R, G, B) y balancea la señal real "
            "para eliminar tintes magenta/verdes antes de Wavelets y Luna Mineral."
        )
        self.auto_neutralize_cb.setMinimumWidth(0)
        self.auto_neutralize_cb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.auto_neutralize_cb.toggled.connect(self._on_auto_neutralize_toggled)
        grid.addWidget(self.auto_neutralize_cb, 1, 0, 1, 3)

        self.detail_slider = QSlider(Qt.Orientation.Horizontal)
        self.detail_slider.setRange(0, 200)
        self.detail_slider.setValue(0)
        self.detail_slider.setMinimumWidth(60)
        self.detail_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.detail_val_label = QLabel("0.00")
        self.detail_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("Wavelets:"), 2, 0)
        grid.addWidget(self.detail_slider, 2, 1)
        grid.addWidget(self.detail_val_label, 2, 2)

        self.mineral_slider = QSlider(Qt.Orientation.Horizontal)
        self.mineral_slider.setRange(100, 600)
        self.mineral_slider.setValue(100)
        self.mineral_slider.setMinimumWidth(60)
        self.mineral_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.mineral_val_label = QLabel("1.00×")
        self.mineral_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("Mineral:"), 3, 0)
        grid.addWidget(self.mineral_slider, 3, 1)
        grid.addWidget(self.mineral_val_label, 3, 2)

        self.black_point_slider = QSlider(Qt.Orientation.Horizontal)
        self.black_point_slider.setRange(0, 250)
        self.black_point_slider.setValue(0)
        self.black_point_slider.setMinimumWidth(60)
        self.black_point_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.black_point_val_label = QLabel("0.000")
        self.black_point_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("P. negro:"), 4, 0)
        grid.addWidget(self.black_point_slider, 4, 1)
        grid.addWidget(self.black_point_val_label, 4, 2)

        self.white_point_slider = QSlider(Qt.Orientation.Horizontal)
        self.white_point_slider.setRange(10, 100)
        self.white_point_slider.setSingleStep(1)
        self.white_point_slider.setValue(100)
        self.white_point_slider.setMinimumWidth(60)
        self.white_point_slider.setToolTip(
            "Punto blanco científico (0.10–1.00): expande el rango dinámico real en capturas oscuras sin depender de Auto-stretch."
        )
        self.white_point_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.white_point_val_label = QLabel("1.00")
        self.white_point_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("P. blanco:"), 5, 0)
        grid.addWidget(self.white_point_slider, 5, 1)
        grid.addWidget(self.white_point_val_label, 5, 2)

        self.gamma_slider = QSlider(Qt.Orientation.Horizontal)
        self.gamma_slider.setRange(50, 200)
        self.gamma_slider.setValue(100)
        self.gamma_slider.setMinimumWidth(60)
        self.gamma_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.gamma_val_label = QLabel("1.00")
        self.gamma_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("Gamma:"), 6, 0)
        grid.addWidget(self.gamma_slider, 6, 1)
        grid.addWidget(self.gamma_val_label, 6, 2)

        self.highlight_slider = QSlider(Qt.Orientation.Horizontal)
        self.highlight_slider.setRange(0, 100)
        self.highlight_slider.setValue(0)
        self.highlight_slider.setMinimumWidth(60)
        self.highlight_slider.valueChanged.connect(self._on_develop_slider_changed)
        self.highlight_val_label = QLabel("0.00")
        self.highlight_val_label.setObjectName("monoValue")
        grid.addWidget(QLabel("Altas luces:"), 7, 0)
        grid.addWidget(self.highlight_slider, 7, 1)
        grid.addWidget(self.highlight_val_label, 7, 2)

        layout.addLayout(grid)

        # Sección desplegable de Color avanzado (colapsada por defecto)
        self.advanced_color_toggle_btn = QPushButton(
            "▸ Color avanzado (Temp / Matiz / Intensidad / Selectivo)"
        )
        self.advanced_color_toggle_btn.setCheckable(True)
        self.advanced_color_toggle_btn.setChecked(False)
        self.advanced_color_toggle_btn.setMinimumWidth(0)
        self.advanced_color_toggle_btn.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.advanced_color_toggle_btn.setStyleSheet("text-align: left; padding: 4px 8px;")
        self.advanced_color_toggle_btn.toggled.connect(self._on_advanced_color_toggled)
        layout.addWidget(self.advanced_color_toggle_btn)

        self.advanced_color_panel = QFrame()
        self.advanced_color_panel.setObjectName("advancedColorPanel")
        adv_layout = QVBoxLayout(self.advanced_color_panel)
        adv_layout.setContentsMargins(6, 4, 6, 4)
        adv_layout.setSpacing(4)

        adv_grid = QGridLayout()
        adv_grid.setHorizontalSpacing(8)
        adv_grid.setVerticalSpacing(4)
        adv_grid.setColumnStretch(1, 1)

        def _make_color_slider(tooltip: str) -> tuple[QSlider, QLabel]:
            sl = QSlider(Qt.Orientation.Horizontal)
            sl.setRange(-100, 100)
            sl.setSingleStep(1)
            sl.setValue(0)
            sl.setMinimumWidth(60)
            sl.setToolTip(tooltip)
            sl.valueChanged.connect(self._on_develop_slider_changed)
            lbl = QLabel("0")
            lbl.setObjectName("monoValue")
            return sl, lbl

        self.temperature_slider, self.temperature_val_label = _make_color_slider(
            "Temperatura (Frío ↔ Cálido): ajuste multiplicativo en R y B preservando luminancia y cielo negro."
        )
        adv_grid.addWidget(QLabel("Temperatura:"), 0, 0)
        adv_grid.addWidget(self.temperature_slider, 0, 1)
        adv_grid.addWidget(self.temperature_val_label, 0, 2)

        self.tint_slider, self.tint_val_label = _make_color_slider(
            "Matiz (Verde ↔ Magenta): ajuste fino en G compensado en R/B preservando luminancia."
        )
        adv_grid.addWidget(QLabel("Matiz:"), 1, 0)
        adv_grid.addWidget(self.tint_slider, 1, 1)
        adv_grid.addWidget(self.tint_val_label, 1, 2)

        self.vibrance_slider, self.vibrance_val_label = _make_color_slider(
            "Intensidad (Vibrance): realza colores sutiles sin recortar canales ya saturados ni colorear el cielo."
        )
        adv_grid.addWidget(QLabel("Intensidad:"), 2, 0)
        adv_grid.addWidget(self.vibrance_slider, 2, 1)
        adv_grid.addWidget(self.vibrance_val_label, 2, 2)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        adv_grid.addWidget(sep, 3, 0, 1, 3)

        self.sat_red_ochre_slider, self.sat_red_ochre_val_label = _make_color_slider(
            "Saturación selectiva en Rojos / Ocres / Naranjas (sin alterar matiz, con protección de cielo)."
        )
        adv_grid.addWidget(QLabel("Rojos / Ocres:"), 4, 0)
        adv_grid.addWidget(self.sat_red_ochre_slider, 4, 1)
        adv_grid.addWidget(self.sat_red_ochre_val_label, 4, 2)

        self.sat_yellow_slider, self.sat_yellow_val_label = _make_color_slider(
            "Saturación selectiva en Amarillos / Dorados (sin alterar matiz, con protección de cielo)."
        )
        adv_grid.addWidget(QLabel("Amarillos:"), 5, 0)
        adv_grid.addWidget(self.sat_yellow_slider, 5, 1)
        adv_grid.addWidget(self.sat_yellow_val_label, 5, 2)

        self.sat_blue_cyan_slider, self.sat_blue_cyan_val_label = _make_color_slider(
            "Saturación selectiva en Azules / Cianes (mares lunares ricos en titanio, con protección de cielo)."
        )
        adv_grid.addWidget(QLabel("Azules / Cianes:"), 6, 0)
        adv_grid.addWidget(self.sat_blue_cyan_slider, 6, 1)
        adv_grid.addWidget(self.sat_blue_cyan_val_label, 6, 2)

        adv_layout.addLayout(adv_grid)

        self.reset_color_btn = QPushButton("Restablecer color")
        self.reset_color_btn.setToolTip(
            "Devuelve a 0 los 6 controles de Color avanzado sin tocar Wavelets ni Niveles."
        )
        self.reset_color_btn.setMinimumWidth(0)
        self.reset_color_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.reset_color_btn.clicked.connect(self.reset_advanced_color)
        adv_layout.addWidget(self.reset_color_btn)

        self.advanced_color_panel.setVisible(False)
        layout.addWidget(self.advanced_color_panel)

        # Coalescencia inteligente de Undo/Redo: registrar snapshot al soltar cualquier deslizador
        for sl in (
            self.detail_slider,
            self.mineral_slider,
            self.black_point_slider,
            self.white_point_slider,
            self.gamma_slider,
            self.highlight_slider,
            self.temperature_slider,
            self.tint_slider,
            self.vibrance_slider,
            self.sat_red_ochre_slider,
            self.sat_yellow_slider,
            self.sat_blue_cyan_slider,
        ):
            sl.sliderReleased.connect(self._commit_history_snapshot)

        self.develop_status_label = QLabel(
            "El revelado actúa sobre el apilado en memoria sin modificar el archivo original."
        )
        self.develop_status_label.setObjectName("mutedNotice")
        self.develop_status_label.setWordWrap(True)
        self.develop_status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.MinimumExpanding
        )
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

        for val_lbl in (
            self.output_path_value,
            self.provenance_path_value,
            self.sha256_value,
            self.frames_value,
            self.multipoint_value,
            self.color_balance_value,
            self.timings_value,
            self.warnings_value,
        ):
            val_lbl.setMinimumWidth(0)
            val_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        form.addRow("Imagen derivada:", self.output_path_value)
        form.addRow("Procedencia JSON:", self.provenance_path_value)
        form.addRow("SHA-256 original:", self.sha256_value)
        form.addRow("Frames:", self.frames_value)
        form.addRow("Alineación (APs):", self.multipoint_value)
        form.addRow("Balance de color:", self.color_balance_value)
        form.addRow("Tiempos por etapa:", self.timings_value)
        form.addRow("Avisos científicos:", self.warnings_value)
        return summary_frame

    def _on_advanced_color_toggled(self, checked: bool) -> None:
        prefix = "▾" if checked else "▸"
        self.advanced_color_toggle_btn.setText(
            f"{prefix} Color avanzado (Temp / Matiz / Intensidad / Selectivo)"
        )
        self.advanced_color_panel.setVisible(checked)

    def _advanced_color_sliders(self) -> tuple[QSlider, ...]:
        return (
            self.temperature_slider,
            self.tint_slider,
            self.vibrance_slider,
            self.sat_red_ochre_slider,
            self.sat_yellow_slider,
            self.sat_blue_cyan_slider,
        )

    def reset_advanced_color(self) -> None:
        """Restablece a 0 solo los 6 deslizadores de Color avanzado sin tocar Wavelets/Niveles."""
        for sl in self._advanced_color_sliders():
            sl.blockSignals(True)
            sl.setValue(0)
            sl.blockSignals(False)
        self._last_auto_diagnostics = None
        self._update_develop_labels()
        self._commit_history_snapshot()
        self._dispatch_preview_develop()

    def _current_develop_params_obj(self) -> DevelopParams:
        p = self.get_develop_params()
        gains = tuple(float(g) for g in p["color_gains"])
        return DevelopParams(
            rgb_align=bool(p["rgb_align"]),
            auto_neutralize_color=bool(p["auto_neutralize_color"]),
            detail_strength=float(p["detail_strength"]),
            mineral_saturation=float(p["mineral_saturation"]),
            black_point=float(p["black_point"]),
            white_point=float(p["white_point"]),
            gamma=float(p["gamma"]),
            highlight_protection=float(p["highlight_protection"]),
            color_gains=(gains[0], gains[1], gains[2]),
            temperature=float(p["temperature"]),
            tint=float(p["tint"]),
            vibrance=float(p["vibrance"]),
            sat_red_ochre=float(p["sat_red_ochre"]),
            sat_yellow=float(p["sat_yellow"]),
            sat_blue_cyan=float(p["sat_blue_cyan"]),
        )

    def _update_history_buttons(self) -> None:
        has_image = self._after_preview_base is not None
        self.undo_btn.setEnabled(has_image and len(self._undo_stack) > 1)
        self.redo_btn.setEnabled(has_image and len(self._redo_stack) > 0)

    def can_undo(self) -> bool:
        return self._after_preview_base is not None and len(self._undo_stack) > 1

    def can_redo(self) -> bool:
        return self._after_preview_base is not None and len(self._redo_stack) > 0

    def _reset_history(self, preset_key: str | None = "raw") -> None:
        self._undo_stack = [(self._current_develop_params_obj(), preset_key)]
        self._redo_stack = []
        self._update_history_buttons()

    def _commit_history_snapshot(self) -> None:
        if self._restoring_history or self._after_preview_base is None:
            return
        current = (self._current_develop_params_obj(), self._active_preset_key)
        if self._undo_stack and self._undo_stack[-1][0] == current[0]:
            return
        self._undo_stack.append(current)
        if len(self._undo_stack) > self._history_max:
            self._undo_stack = self._undo_stack[-self._history_max :]
        self._redo_stack.clear()
        self._update_history_buttons()

    def _apply_develop_params_to_widgets(
        self,
        params: DevelopParams,
        *,
        preset_key: str | None = None,
    ) -> None:
        self._auto_color_gains = tuple(float(g) for g in params.color_gains)  # type: ignore[assignment]
        self._last_auto_diagnostics = None
        widgets = (
            self.rgb_align_cb,
            self.auto_neutralize_cb,
            self.detail_slider,
            self.mineral_slider,
            self.black_point_slider,
            self.white_point_slider,
            self.gamma_slider,
            self.highlight_slider,
            *self._advanced_color_sliders(),
        )
        for w in widgets:
            w.blockSignals(True)
        self.rgb_align_cb.setChecked(bool(params.rgb_align))
        self.auto_neutralize_cb.setChecked(bool(params.auto_neutralize_color))
        self.detail_slider.setValue(int(round(np.clip(params.detail_strength, 0.0, 2.0) * 100)))
        self.mineral_slider.setValue(int(round(np.clip(params.mineral_saturation, 1.0, 6.0) * 100)))
        self.black_point_slider.setValue(int(round(np.clip(params.black_point, 0.0, 0.25) * 1000)))
        self.white_point_slider.setValue(int(round(np.clip(params.white_point, 0.10, 1.00) * 100)))
        self.gamma_slider.setValue(int(round(np.clip(params.gamma, 0.50, 2.00) * 100)))
        self.highlight_slider.setValue(int(round(np.clip(params.highlight_protection, 0.0, 1.0) * 100)))
        self.temperature_slider.setValue(int(round(np.clip(params.temperature, -100.0, 100.0))))
        self.tint_slider.setValue(int(round(np.clip(params.tint, -100.0, 100.0))))
        self.vibrance_slider.setValue(int(round(np.clip(params.vibrance, -100.0, 100.0))))
        self.sat_red_ochre_slider.setValue(int(round(np.clip(params.sat_red_ochre, -100.0, 100.0))))
        self.sat_yellow_slider.setValue(int(round(np.clip(params.sat_yellow, -100.0, 100.0))))
        self.sat_blue_cyan_slider.setValue(int(round(np.clip(params.sat_blue_cyan, -100.0, 100.0))))
        for w in widgets:
            w.blockSignals(False)

        self._set_active_preset_button(preset_key)
        self._update_develop_labels()
        self.histogram_widget.set_level_markers(
            black_point=self.black_point_slider.value() / 1000.0,
            white_point=self.white_point_slider.value() / 100.0,
        )

    def undo_develop(self) -> bool:
        """Deshace el último cambio de revelado (Ctrl+Z)."""
        if not self.can_undo():
            return False
        self._restoring_history = True
        try:
            popped = self._undo_stack.pop()
            self._redo_stack.append(popped)
            prev_params, prev_preset = self._undo_stack[-1]
            self._apply_develop_params_to_widgets(prev_params, preset_key=prev_preset)
        finally:
            self._restoring_history = False
        self._update_history_buttons()
        self._dispatch_preview_develop()
        return True

    def redo_develop(self) -> bool:
        """Rehace el cambio de revelado deshecho (Ctrl+Y)."""
        if not self.can_redo():
            return False
        self._restoring_history = True
        try:
            next_state = self._redo_stack.pop()
            self._undo_stack.append(next_state)
            next_params, next_preset = next_state
            self._apply_develop_params_to_widgets(next_params, preset_key=next_preset)
        finally:
            self._restoring_history = False
        self._update_history_buttons()
        self._dispatch_preview_develop()
        return True

    def save_develop_preset_to_path(self, path: Path | str, name: str = "") -> Path:
        """Guarda los parámetros actuales de revelado en un archivo JSON auditable."""
        target = Path(path)
        if target.suffix.lower() != ".json":
            target = target.with_suffix(".json")
        preset_name = name.strip() or target.stem
        payload = develop_params_to_preset_dict(self._current_develop_params_obj(), name=preset_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    def load_develop_preset_from_path(self, path: Path | str) -> DevelopParams:
        """Carga y aplica un preset de revelado ``.json`` validando esquema y rangos."""
        src = Path(path)
        try:
            raw_text = src.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
        except Exception as exc:
            raise ValueError(f"No se pudo leer el archivo JSON de preset: {exc}") from exc
        params = develop_params_from_preset_dict(payload)
        self._apply_develop_params_to_widgets(params, preset_key=None)
        self._commit_history_snapshot()
        self._dispatch_preview_develop()
        preset_name = str(payload.get("name") or src.stem)
        self.develop_status_label.setText(f"Preset cargado: {preset_name}")
        self.develop_status_label.setToolTip(f"Preset cargado desde {src}")
        return params

    def _on_save_preset_clicked(self) -> None:
        if self._after_preview_base is None:
            return
        default_dir = (
            self._loaded_stack_path.parent
            if self._loaded_stack_path is not None
            else (
                self._result.output_path.parent
                if self._result is not None
                else Path.home()
            )
        )
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar preset de revelado ASTRA",
            str(default_dir / "mi_preset_astra.json"),
            "Presets ASTRA (*.json)",
        )
        if not selected:
            return
        try:
            saved = self.save_develop_preset_to_path(Path(selected))
            self.develop_status_label.setText(f"Preset guardado: {saved.name}")
            self.develop_status_label.setToolTip(str(saved))
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Error al guardar preset",
                f"No se pudo guardar el preset de revelado:\n{exc}",
            )

    def _on_load_preset_clicked(self) -> None:
        if self._after_preview_base is None:
            return
        default_dir = (
            self._loaded_stack_path.parent
            if self._loaded_stack_path is not None
            else (
                self._result.output_path.parent
                if self._result is not None
                else Path.home()
            )
        )
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Cargar preset de revelado ASTRA",
            str(default_dir),
            "Presets ASTRA (*.json);;Todos los archivos (*)",
        )
        if not selected:
            return
        try:
            self.load_develop_preset_from_path(Path(selected))
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Preset inválido",
                f"No se pudo cargar el preset seleccionado:\n{exc}",
            )

    def _set_develop_enabled(self, enabled: bool) -> None:
        for w in (
            self.preset_raw_btn,
            self.preset_balanced_btn,
            self.preset_max_btn,
            self.preset_mineral_btn,
            self.auto_develop_btn,
            self.reset_develop_btn,
            self.save_preset_btn,
            self.load_preset_btn,
            self.rgb_align_cb,
            self.auto_neutralize_cb,
            self.detail_slider,
            self.mineral_slider,
            self.black_point_slider,
            self.white_point_slider,
            self.gamma_slider,
            self.highlight_slider,
            self.advanced_color_toggle_btn,
            self.temperature_slider,
            self.tint_slider,
            self.vibrance_slider,
            self.sat_red_ochre_slider,
            self.sat_yellow_slider,
            self.sat_blue_cyan_slider,
            self.reset_color_btn,
            self.export_btn,
            self.open_folder_btn,
        ):
            w.setEnabled(enabled)
        self._update_history_buttons()

    def get_develop_params(self) -> dict[str, Any]:
        return {
            "rgb_align": self.rgb_align_cb.isChecked(),
            "auto_neutralize_color": self.auto_neutralize_cb.isChecked(),
            "detail_strength": self.detail_slider.value() / 100.0,
            "mineral_saturation": self.mineral_slider.value() / 100.0,
            "black_point": self.black_point_slider.value() / 1000.0,
            "white_point": self.white_point_slider.value() / 100.0,
            "gamma": self.gamma_slider.value() / 100.0,
            "highlight_protection": self.highlight_slider.value() / 100.0,
            "color_gains": self._auto_color_gains,
            "temperature": float(self.temperature_slider.value()),
            "tint": float(self.tint_slider.value()),
            "vibrance": float(self.vibrance_slider.value()),
            "sat_red_ochre": float(self.sat_red_ochre_slider.value()),
            "sat_yellow": float(self.sat_yellow_slider.value()),
            "sat_blue_cyan": float(self.sat_blue_cyan_slider.value()),
        }

    def is_develop_active(self) -> bool:
        p = self.get_develop_params()
        return (
            p["rgb_align"]
            or p["auto_neutralize_color"]
            or p["detail_strength"] > 0.0
            or abs(p["mineral_saturation"] - 1.0) > 1e-6
            or p["black_point"] > 0.0
            or p["white_point"] < 1.0
            or abs(p["gamma"] - 1.0) > 1e-6
            or p["highlight_protection"] > 0.0
            or abs(p["temperature"]) > 1e-6
            or abs(p["tint"]) > 1e-6
            or abs(p["vibrance"]) > 1e-6
            or abs(p["sat_red_ochre"]) > 1e-6
            or abs(p["sat_yellow"]) > 1e-6
            or abs(p["sat_blue_cyan"]) > 1e-6
            or any(abs(g - 1.0) > 1e-6 for g in p["color_gains"])
        )

    def _set_active_preset_button(self, preset_key: str | None) -> None:
        """Marca exclusivamente el botón de preset activo (o desmarca todos si ``None``)."""
        self._active_preset_key = preset_key
        for key, btn in self._preset_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == preset_key)
            btn.blockSignals(False)

    def _on_rgb_align_toggled(self, _checked: bool) -> None:
        self._set_active_preset_button(None)
        self._last_auto_diagnostics = None
        self._commit_history_snapshot()
        self._schedule_develop()

    def _on_auto_neutralize_toggled(self, checked: bool) -> None:
        if not checked:
            self._auto_color_gains = (1.0, 1.0, 1.0)
        self._set_active_preset_button(None)
        self._last_auto_diagnostics = None
        self._commit_history_snapshot()
        self._schedule_develop()

    def apply_develop_preset(self, preset_key: str) -> None:
        # (rgb_align, auto_neutralize, detail, mineral, black_point, gamma, highlight)
        presets = {
            "raw": (False, False, 0, 100, 0, 100, 0),
            "balanced": (False, True, 75, 100, 0, 100, 25),
            "max_detail": (False, True, 150, 100, 0, 100, 45),
            "mineral_moon": (True, True, 90, 350, 0, 100, 35),
        }
        effective_key = preset_key if preset_key in presets else "raw"
        rgb_align, auto_neut, detail_v, mineral_v, bp_v, gamma_v, hl_v = presets[effective_key]
        # Limpiar ganancias fijas previas para que auto_neutralize_color=True recalcule
        # siempre las ganancias exactas sobre la imagen actual (incluyendo tras RGB Align).
        self._auto_color_gains = (1.0, 1.0, 1.0)
        self._last_auto_diagnostics = None
        widgets = (
            self.rgb_align_cb,
            self.auto_neutralize_cb,
            self.detail_slider,
            self.mineral_slider,
            self.black_point_slider,
            self.white_point_slider,
            self.gamma_slider,
            self.highlight_slider,
            *self._advanced_color_sliders(),
        )
        for w in widgets:
            w.blockSignals(True)
        self.rgb_align_cb.setChecked(rgb_align)
        self.auto_neutralize_cb.setChecked(auto_neut)
        self.detail_slider.setValue(detail_v)
        self.mineral_slider.setValue(mineral_v)
        self.black_point_slider.setValue(bp_v)
        self.white_point_slider.setValue(100)
        self.gamma_slider.setValue(gamma_v)
        self.highlight_slider.setValue(hl_v)
        for sl in self._advanced_color_sliders():
            sl.setValue(0)
        for w in widgets:
            w.blockSignals(False)

        self._set_active_preset_button(effective_key)
        self._update_develop_labels()
        self._commit_history_snapshot()
        self._dispatch_preview_develop()

    def apply_auto_develop(self) -> dict[str, Any] | None:
        """Ejecuta ``suggest_develop_params`` de ``astra_core``, ajusta los deslizadores y muestra diagnóstico."""
        if self._after_preview_base is None:
            return None
        suggested, diagnostics = suggest_develop_params(
            self._after_preview_base,
            max_value=self._image_max_value,
        )
        self._auto_color_gains = suggested.color_gains
        self._last_auto_diagnostics = diagnostics
        want_neutralize = bool(suggested.auto_neutralize_color) or (
            self._after_preview_base.ndim == 3
        )

        widgets = (
            self.rgb_align_cb,
            self.auto_neutralize_cb,
            self.detail_slider,
            self.mineral_slider,
            self.black_point_slider,
            self.white_point_slider,
            self.gamma_slider,
            self.highlight_slider,
            *self._advanced_color_sliders(),
        )
        for w in widgets:
            w.blockSignals(True)
        self.rgb_align_cb.setChecked(bool(suggested.rgb_align))
        self.auto_neutralize_cb.setChecked(want_neutralize)
        self.detail_slider.setValue(int(round(np.clip(suggested.detail_strength, 0.0, 2.0) * 100)))
        self.mineral_slider.setValue(int(round(np.clip(suggested.mineral_saturation, 1.0, 6.0) * 100)))
        self.black_point_slider.setValue(int(round(np.clip(suggested.black_point, 0.0, 0.25) * 1000)))
        self.white_point_slider.setValue(int(round(np.clip(suggested.white_point, 0.10, 1.00) * 100)))
        self.gamma_slider.setValue(int(round(np.clip(suggested.gamma, 0.50, 2.00) * 100)))
        self.highlight_slider.setValue(int(round(np.clip(suggested.highlight_protection, 0.0, 1.0) * 100)))
        for sl in self._advanced_color_sliders():
            sl.setValue(0)
        for w in widgets:
            w.blockSignals(False)

        self._set_active_preset_button("auto")
        self._update_develop_labels()
        self._commit_history_snapshot()
        summary = f"Auto-revelado científico: {diagnostics['summary']}"
        self.develop_status_label.setText(summary)
        self.develop_status_label.setToolTip(summary)
        self._dispatch_preview_develop()
        return diagnostics

    @staticmethod
    def _fmt_signed_int(val: int) -> str:
        return f"{val:+d}" if val != 0 else "0"

    def _update_develop_labels(self) -> None:
        self.detail_val_label.setText(f"{self.detail_slider.value() / 100.0:.2f}")
        self.mineral_val_label.setText(f"{self.mineral_slider.value() / 100.0:.2f}×")
        self.black_point_val_label.setText(f"{self.black_point_slider.value() / 1000.0:.3f}")
        self.white_point_val_label.setText(f"{self.white_point_slider.value() / 100.0:.2f}")
        self.gamma_val_label.setText(f"{self.gamma_slider.value() / 100.0:.2f}")
        self.highlight_val_label.setText(f"{self.highlight_slider.value() / 100.0:.2f}")
        self.temperature_val_label.setText(self._fmt_signed_int(self.temperature_slider.value()))
        self.tint_val_label.setText(self._fmt_signed_int(self.tint_slider.value()))
        self.vibrance_val_label.setText(self._fmt_signed_int(self.vibrance_slider.value()))
        self.sat_red_ochre_val_label.setText(self._fmt_signed_int(self.sat_red_ochre_slider.value()))
        self.sat_yellow_val_label.setText(self._fmt_signed_int(self.sat_yellow_slider.value()))
        self.sat_blue_cyan_val_label.setText(self._fmt_signed_int(self.sat_blue_cyan_slider.value()))

    def _on_develop_slider_changed(self) -> None:
        self._set_active_preset_button(None)
        self._last_auto_diagnostics = None
        self._update_develop_labels()
        self.histogram_widget.set_level_markers(
            black_point=self.black_point_slider.value() / 1000.0,
            white_point=self.white_point_slider.value() / 100.0,
        )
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
            max_value=self._image_max_value,
            auto_stretch=self.auto_stretch_checkbox.isChecked(),
            is_bgr=self._after_is_bgr,
        )
        task.signals.finished.connect(self._on_preview_develop_ready)
        task.signals.failed.connect(self._on_preview_develop_failed)
        self._thread_pool.start(task)

    def _run_preview_develop(self) -> None:
        """Alias compatible que despacha el revelado asíncrono de vista previa."""
        self._dispatch_preview_develop()

    def _format_neutralize_diag(self, applied_meta: dict[str, Any]) -> str:
        bg = applied_meta.get("neutralize_bg_pedestal_norm")
        wb = applied_meta.get("color_gains")
        mf = applied_meta.get("neutralize_mask_fraction")
        if bg is None or wb is None:
            return ""
        mask_str = f" · mask={float(mf) * 100.0:.1f}%" if mf is not None else ""
        return (
            f"BG=({bg[0]:.3f},{bg[1]:.3f},{bg[2]:.3f}) · "
            f"WB=({wb[0]:.2f},{wb[1]:.2f},{wb[2]:.2f}){mask_str}"
        )

    def _on_preview_develop_ready(
        self,
        request_id: int,
        qimg: QImage,
        rgb_aligned_cache: np.ndarray | None,
        rgb_shifts: dict[str, dict[str, int | float]] | None,
        params: dict[str, Any],
        applied_meta: dict[str, Any] | None = None,
        hist_data: dict[str, Any] | None = None,
    ) -> None:
        # Guardar caché de RGB Align aunque llegue otra actualización de sliders
        if rgb_aligned_cache is not None:
            self._after_preview_rgb_aligned = rgb_aligned_cache
            self._cached_rgb_align_shifts = rgb_shifts

        # Descartar resultados obsoletos si el usuario siguió moviendo deslizadores
        if request_id != self._latest_request_id:
            return

        if hist_data is not None:
            self.histogram_widget.set_histogram(
                hist_data,
                black_point=float(params.get("black_point", 0.0)),
                white_point=float(params.get("white_point", 1.0)),
            )

        self._after_pixmap_cached = QPixmap.fromImage(qimg)
        self.after_pane.set_pixmap(
            self._after_pixmap_cached,
            self._zoom,
            fit_to_view=self._fit_to_view,
            smooth=True,
        )
        self.swipe_pane.set_pixmaps(
            self._before_pixmap_cached,
            self._after_pixmap_cached,
            zoom=self._zoom,
            fit_to_view=self._fit_to_view,
        )

        if not (
            params["rgb_align"]
            or params.get("auto_neutralize_color", False)
            or params["detail_strength"] > 0.0
            or abs(params["mineral_saturation"] - 1.0) > 1e-6
            or params.get("black_point", 0.0) > 0.0
            or params.get("white_point", 1.0) < 1.0
            or abs(params.get("gamma", 1.0) - 1.0) > 1e-6
            or params["highlight_protection"] > 0.0
            or abs(float(params.get("temperature", 0.0))) > 1e-6
            or abs(float(params.get("tint", 0.0))) > 1e-6
            or abs(float(params.get("vibrance", 0.0))) > 1e-6
            or abs(float(params.get("sat_red_ochre", 0.0))) > 1e-6
            or abs(float(params.get("sat_yellow", 0.0))) > 1e-6
            or abs(float(params.get("sat_blue_cyan", 0.0))) > 1e-6
            or any(abs(float(g) - 1.0) > 1e-6 for g in params.get("color_gains", (1.0, 1.0, 1.0)))
        ):
            self.develop_status_label.setText(
                "Mostrando apilado crudo sin revelado post-apilado."
            )
            return

        neut_diag = self._format_neutralize_diag(applied_meta or {})
        if self._last_auto_diagnostics is not None:
            base_sum = f"Auto-revelado: {self._last_auto_diagnostics['summary']}"
            summary = f"{base_sum} · {neut_diag}" if neut_diag else base_sum
            self.develop_status_label.setText(summary)
            self.develop_status_label.setToolTip(summary)
            return

        extra = ""
        adv_parts: list[str] = []
        for label, key in (
            ("Temp", "temperature"),
            ("Matiz", "tint"),
            ("Vib", "vibrance"),
            ("Rojo", "sat_red_ochre"),
            ("Amar", "sat_yellow"),
            ("Azul", "sat_blue_cyan"),
        ):
            val = int(round(float(params.get(key, 0.0))))
            if val != 0:
                adv_parts.append(f"{label}={val:+d}")
        if adv_parts:
            extra += " · " + " · ".join(adv_parts)
        if neut_diag:
            extra += f" · {neut_diag}"
        elif params.get("auto_neutralize_color", False):
            extra += " · Balance neutro ON"
        if params["rgb_align"] and rgb_shifts:
            r_s = rgb_shifts["red"]
            b_s = rgb_shifts["blue"]
            extra += (
                f" · RGB Align R=({r_s['dy']:+d},{r_s['dx']:+d}), "
                f"B=({b_s['dy']:+d},{b_s['dx']:+d}) px"
            )
        is_downsampled = (
            self._raw_after_array is not None
            and self._after_preview_base is not None
            and self._after_preview_base.shape != self._raw_after_array.shape
        )
        res_note = (
            " (vista previa ≤1400 px; exportación a resolución completa)"
            if is_downsampled
            else ""
        )
        status_text = (
            f"Revelado activo: Wavelets={params['detail_strength']:.2f}, "
            f"Mineral={params['mineral_saturation']:.2f}×, "
            f"BP={params.get('black_point', 0.0):.3f}, "
            f"WP={params.get('white_point', 1.0):.2f}, "
            f"Gamma={params.get('gamma', 1.0):.2f}, "
            f"HL={params['highlight_protection']:.2f}{extra}{res_note}."
        )
        self.develop_status_label.setText(status_text)
        self.develop_status_label.setToolTip(status_text)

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
        self._loaded_provenance = None
        self._loaded_stack_path = None
        self._auto_color_gains = (1.0, 1.0, 1.0)
        self._last_auto_diagnostics = None
        in_depth = int(result.provenance.input_metadata.get("pixel_depth_per_plane", 16))
        self._image_max_value = 255.0 if in_depth == 8 else 65535.0
        self._before_full_array = np.asarray(before_frame)
        self._raw_after_array = np.asarray(result.stacked_image)
        self._before_is_bgr = before_is_bgr
        self._after_is_bgr = after_is_bgr

        # Construir una sola vez vistas previas ligeras (lado mayor <= 1400 px, float32)
        self._before_preview = _downsample_for_preview(self._before_full_array, max_dim=PREVIEW_MAX_DIM)
        self._after_preview_base = _downsample_for_preview(self._raw_after_array, max_dim=PREVIEW_MAX_DIM)
        self._after_preview_rgb_aligned = None
        self._cached_rgb_align_shifts = None

        h_in, w_in = self._before_full_array.shape[:2]
        h_out, w_out = self._raw_after_array.shape[:2]
        self.before_pane.set_title(f"Antes — Mejor frame ({w_in}×{h_in} px)")
        if result.drizzle_metrics is not None:
            dm = result.drizzle_metrics
            self.after_pane.set_title(
                f"Después — Drizzle {dm.drizzle_scale:.1f}× ({w_out}×{h_out} px)"
            )
        else:
            self.after_pane.set_title(f"Después — Resultado ASTRA ({w_out}×{h_out} px)")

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
        self.swipe_pane.set_pixmaps(
            self._before_pixmap_cached,
            self._after_pixmap_cached,
            zoom=self._zoom,
            fit_to_view=self._fit_to_view,
        )

        self._set_develop_enabled(True)
        reset_widgets = (
            self.rgb_align_cb,
            self.auto_neutralize_cb,
            self.detail_slider,
            self.mineral_slider,
            self.black_point_slider,
            self.white_point_slider,
            self.gamma_slider,
            self.highlight_slider,
            *self._advanced_color_sliders(),
        )
        for w in reset_widgets:
            w.blockSignals(True)
        self.rgb_align_cb.setChecked(False)
        self.auto_neutralize_cb.setChecked(False)
        self.detail_slider.setValue(0)
        self.mineral_slider.setValue(100)
        self.black_point_slider.setValue(0)
        self.white_point_slider.setValue(100)
        self.gamma_slider.setValue(100)
        self.highlight_slider.setValue(0)
        for sl in self._advanced_color_sliders():
            sl.setValue(0)
        for w in reset_widgets:
            w.blockSignals(False)
        self._set_active_preset_button("raw")
        self._update_develop_labels()
        self._reset_history("raw")
        hist_src = (
            self._after_preview_base[:, :, ::-1]
            if (self._after_is_bgr and self._after_preview_base.ndim == 3 and self._after_preview_base.shape[2] == 3)
            else self._after_preview_base
        )
        self.histogram_widget.set_histogram(
            compute_rgb_histogram(hist_src, bins=256, max_value=self._image_max_value),
            black_point=0.0,
            white_point=1.0,
        )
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
        if result.drizzle_metrics is not None:
            dm = result.drizzle_metrics
            self.multipoint_value.setText(
                f"Drizzle {dm.drizzle_scale:.1f}× (pixfrac {dm.drizzle_pixfrac:.2f}, FFT subpíxel) · "
                f"confianza media: {dm.mean_confidence:.3f} · huecos: {dm.zero_weight_fraction * 100.0:.3f}%"
            )
        elif result.multipoint_diagnostics is not None:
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

    def set_loaded_stacked_image(self, loaded: LoadedStackedImage) -> ProvenanceRecord:
        """Carga un apilado existente (TIFF/FITS) directamente en el visor de Revelado."""
        prov = ProvenanceRecord(
            input_path=loaded.path.as_posix(),
            input_name=loaded.path.name,
            input_sha256=loaded.sha256,
            input_metadata=dict(loaded.metadata),
        )
        prov.add_operation(
            algorithm=f"load_stacked_{loaded.format}",
            version=ASTRA_VERSION,
            parameters={
                "source_name": loaded.path.name,
                "format": loaded.format,
                "bit_depth": loaded.bit_depth,
            },
        )

        self._result = None
        self._loaded_provenance = prov
        self._loaded_stack_path = loaded.path
        self._auto_color_gains = (1.0, 1.0, 1.0)
        self._last_auto_diagnostics = None
        self._image_max_value = (
            65535.0
            if loaded.bit_depth == 16
            else (255.0 if loaded.bit_depth == 8 else None)
        )
        self._before_full_array = np.asarray(loaded.image)
        self._raw_after_array = np.asarray(loaded.image)
        self._before_is_bgr = False
        self._after_is_bgr = False

        self._before_preview = _downsample_for_preview(self._before_full_array, max_dim=PREVIEW_MAX_DIM)
        self._after_preview_base = _downsample_for_preview(self._raw_after_array, max_dim=PREVIEW_MAX_DIM)
        self._after_preview_rgb_aligned = None
        self._cached_rgb_align_shifts = None

        h, w = self._raw_after_array.shape[:2]
        self.before_pane.set_title(f"Antes — Apilado original ({w}×{h} px)")
        self.after_pane.set_title(f"Después — Revelado ({w}×{h} px)")

        self._rebuild_before_pixmap_cache()
        self._after_pixmap_cached = array_to_display_pixmap(
            self._after_preview_base,
            auto_stretch=self.auto_stretch_checkbox.isChecked(),
            is_bgr=False,
        )
        self.after_pane.set_pixmap(
            self._after_pixmap_cached,
            self._zoom,
            fit_to_view=self._fit_to_view,
            smooth=True,
        )
        self.swipe_pane.set_pixmaps(
            self._before_pixmap_cached,
            self._after_pixmap_cached,
            zoom=self._zoom,
            fit_to_view=self._fit_to_view,
        )

        # Detectar dominante fuerte en TIFF/FITS cargado (p. ej. magenta PIPP/RAW):
        # Antes conserva el original crudo; Después activa neutralización no destructiva automáticamente.
        auto_cast_detected = False
        cast_dev = 0.0
        if self._after_preview_base.ndim == 3:
            _sug, load_diag = suggest_develop_params(
                self._after_preview_base,
                max_value=self._image_max_value,
            )
            cast_dev = float(load_diag.get("color_cast_deviation", 0.0))
            auto_cast_detected = cast_dev > 0.15

        self._set_develop_enabled(True)
        reset_widgets = (
            self.rgb_align_cb,
            self.auto_neutralize_cb,
            self.detail_slider,
            self.mineral_slider,
            self.black_point_slider,
            self.white_point_slider,
            self.gamma_slider,
            self.highlight_slider,
            *self._advanced_color_sliders(),
        )
        for w_ctrl in reset_widgets:
            w_ctrl.blockSignals(True)
        self.rgb_align_cb.setChecked(False)
        self.auto_neutralize_cb.setChecked(auto_cast_detected)
        self.detail_slider.setValue(0)
        self.mineral_slider.setValue(100)
        self.black_point_slider.setValue(0)
        self.white_point_slider.setValue(100)
        self.gamma_slider.setValue(100)
        self.highlight_slider.setValue(0)
        for sl in self._advanced_color_sliders():
            sl.setValue(0)
        for w_ctrl in reset_widgets:
            w_ctrl.blockSignals(False)
        self._set_active_preset_button(None if auto_cast_detected else "raw")
        self._update_develop_labels()
        self._reset_history(None if auto_cast_detected else "raw")
        self.histogram_widget.set_histogram(
            compute_rgb_histogram(self._after_preview_base, bins=256, max_value=self._image_max_value),
            black_point=0.0,
            white_point=1.0,
        )
        if auto_cast_detected:
            self.develop_status_label.setText(
                f"Dominante de color detectada (desv. {cast_dev:.2f}): Balance de color neutro "
                "activado en Después (Antes muestra el original crudo)."
            )
            self._dispatch_preview_develop()
        else:
            self.develop_status_label.setText(
                f"Apilado cargado ({loaded.format.upper()} {loaded.bit_depth}-bit): listo para revelar y exportar."
            )

        self.output_path_value.setText(str(loaded.path))
        self.provenance_path_value.setText("Se generará al exportar imagen revelada")
        self.sha256_value.setText(loaded.sha256)
        self.frames_value.setText(f"Apilado externo ({w}×{h} px, {loaded.bit_depth}-bit {loaded.format.upper()})")
        self.multipoint_value.setText("Apilado previo cargado directamente")
        self.color_balance_value.setText("Ninguno (datos crudos)")
        self.timings_value.setText("Carga directa sin re-apilado")
        self.warnings_value.setText("Sin advertencias")
        self.warnings_value.setObjectName("mutedNotice")
        self.warnings_value.style().unpolish(self.warnings_value)
        self.warnings_value.style().polish(self.warnings_value)
        return prov

    def _open_output_folder(self) -> None:
        base_path = self._result.output_path if self._result is not None else self._loaded_stack_path
        if base_path is None:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(base_path.parent)))

    def _export_developed_image(self) -> None:
        active_prov = (
            self._result.provenance if self._result is not None else self._loaded_provenance
        )
        base_out = (
            self._result.output_path if self._result is not None else self._loaded_stack_path
        )
        if active_prov is None or base_out is None or self._raw_after_array is None:
            return

        suggested = base_out.with_name(f"{base_out.stem}_developed.tiff")
        selected_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Exportar imagen revelada",
            str(suggested),
            "TIFF 16-bit científico (*.tiff *.tif);;PNG listo para compartir (*.png);;FITS astronómico (*.fits *.fit)",
        )
        if not selected_path:
            return

        out_path = Path(selected_path)
        source_path = Path(active_prov.input_path)
        if out_path.resolve() in (source_path.resolve(), base_out.resolve()):
            QMessageBox.warning(
                self,
                "Ruta protegida",
                "Elige un nombre de archivo nuevo para no sobrescribir ni el archivo original ni el apilado crudo.",
            )
            return

        self.export_btn.setEnabled(False)
        self.develop_status_label.setText(
            f"Exportando a resolución completa ({self._raw_after_array.shape[1]}×{self._raw_after_array.shape[0]})..."
        )
        task = _FullResExportTask(
            raw_image=self._raw_after_array,
            provenance=active_prov,
            out_path=out_path,
            selected_filter=selected_filter,
            keep_percent=self._result.selection.keep_percent if self._result is not None else None,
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
        self._loaded_provenance = None
        self._loaded_stack_path = None
        self._auto_color_gains = (1.0, 1.0, 1.0)
        self._last_auto_diagnostics = None
        self._before_full_array = None
        self._raw_after_array = None
        self._before_preview = None
        self._after_preview_base = None
        self._after_preview_rgb_aligned = None
        self._cached_rgb_align_shifts = None
        self._before_pixmap_cached = None
        self._after_pixmap_cached = None
        self._set_active_preset_button(None)
        self._set_develop_enabled(False)
        self.before_pane.set_pixmap(None, self._zoom, fit_to_view=self._fit_to_view)
        self.after_pane.set_pixmap(None, self._zoom, fit_to_view=self._fit_to_view)
        self.swipe_pane.set_pixmaps(None, None, zoom=self._zoom, fit_to_view=self._fit_to_view)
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
        is_swipe = mode == self.VIEW_SWIPE
        self.before_pane.setVisible(mode in (self.VIEW_SIDE_BY_SIDE, self.VIEW_BEFORE))
        self.after_pane.setVisible(mode in (self.VIEW_SIDE_BY_SIDE, self.VIEW_AFTER))
        self.swipe_pane.setVisible(is_swipe)
        self._refresh_zoom(smooth=True)

    def _toggle_before_after(self) -> None:
        current = self.view_mode_combo.currentData()
        if current == self.VIEW_AFTER:
            self.set_view_mode(self.VIEW_BEFORE)
        else:
            self.set_view_mode(self.VIEW_AFTER)

    def _toggle_fit_or_100(self) -> None:
        """Alterna rápidamente entre Encajar (Auto) y Zoom 100%."""
        if self._fit_to_view:
            self.reset_zoom()
        else:
            self.fit_view()

    def _on_wheel_zoom(self, factor: float) -> None:
        if self._fit_to_view:
            self._fit_to_view = False
            self._zoom = 1.0
        self._zoom = float(np.clip(round(self._zoom * factor, 3), 0.25, 8.0))
        self._refresh_zoom(smooth=False)
        self._smooth_scale_timer.start()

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
        self._refresh_zoom(smooth=True)

    def _refresh_zoom(self, *, smooth: bool = False) -> None:
        self.zoom_label.setText(
            "Zoom: Auto" if self._fit_to_view else f"Zoom: {int(round(self._zoom * 100))}%"
        )
        self.before_pane.update_zoom(self._zoom, fit_to_view=self._fit_to_view, smooth=smooth)
        self.after_pane.update_zoom(self._zoom, fit_to_view=self._fit_to_view, smooth=smooth)
        self.swipe_pane.set_pixmaps(
            self._before_pixmap_cached,
            self._after_pixmap_cached,
            zoom=self._zoom,
            fit_to_view=self._fit_to_view,
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_to_view:
            self._refresh_zoom(smooth=False)
            self._smooth_scale_timer.start()


class _ConfidenceExportSignals(QObject):
    finished = Signal(str)
    failed = Signal(str)


class _ConfidenceExportTask(QRunnable):
    """Exporta el mapa de confianza en segundo plano llamando a ``astra_core``."""

    def __init__(
        self,
        confidence_map: np.ndarray,
        output_path: Path,
        *,
        colormap: ConfidenceColormap,
        source_path: Path | None,
        metadata: dict[str, Any] | None,
    ) -> None:
        super().__init__()
        self._confidence_map = confidence_map
        self._output_path = output_path
        self._colormap = colormap
        self._source_path = source_path
        self._metadata = metadata
        self.signals = _ConfidenceExportSignals()

    def run(self) -> None:
        try:
            saved = export_confidence_map(
                self._confidence_map,
                self._output_path,
                colormap=self._colormap,
                source_path=self._source_path,
                metadata=self._metadata,
            )
            self.signals.finished.emit(saved.name)
        except Exception as exc:  # pragma: no cover
            self.signals.failed.emit(str(exc))


class ConfidenceMapViewer(QWidget):
    """Visor responsivo 60 FPS para el mapa de confianza píxel a píxel de Drizzle."""

    COLORMAP_HEATMAP = "heatmap"
    COLORMAP_GRAYSCALE = "grayscale"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._confidence_full: np.ndarray | None = None
        self._confidence_preview: np.ndarray | None = None
        self._metrics: DrizzleMetrics | None = None
        self._source_path: Path | None = None
        self._stack_output_path: Path | None = None
        self._pixmap_cached: QPixmap | None = None
        self._thread_pool = QThreadPool.globalInstance()

        self._smooth_scale_timer = QTimer(self)
        self._smooth_scale_timer.setSingleShot(True)
        self._smooth_scale_timer.setInterval(120)
        self._smooth_scale_timer.timeout.connect(self._apply_smooth_pass)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # Barra superior compacta: modo de color + exportar
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        top_bar.addWidget(QLabel("Vista:"))
        self.colormap_combo = QComboBox()
        self.colormap_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.colormap_combo.setMinimumContentsLength(10)
        self.colormap_combo.setMinimumWidth(0)
        self.colormap_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.colormap_combo.addItem("Mapa de calor científico", self.COLORMAP_HEATMAP)
        self.colormap_combo.addItem("Escala de grises", self.COLORMAP_GRAYSCALE)
        self.colormap_combo.currentIndexChanged.connect(self._rebuild_preview_pixmap)
        top_bar.addWidget(self.colormap_combo, 1)

        top_bar.addStretch(1)

        self.export_confidence_btn = QPushButton("Exportar mapa de confianza...")
        self.export_confidence_btn.setObjectName("primaryBtn")
        self.export_confidence_btn.setEnabled(False)
        self.export_confidence_btn.clicked.connect(self._export_confidence_map)
        top_bar.addWidget(self.export_confidence_btn)
        root.addLayout(top_bar)

        # Leyenda simple 0.0 -> 1.0
        legend_row = QHBoxLayout()
        legend_row.setSpacing(8)
        low_lbl = QLabel("0.0 (baja / huecos)")
        low_lbl.setObjectName("mutedNotice")
        legend_row.addWidget(low_lbl)

        self.legend_bar = QFrame()
        self.legend_bar.setFixedHeight(12)
        self.legend_bar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        legend_row.addWidget(self.legend_bar, 1)

        high_lbl = QLabel("1.0 (alta confianza)")
        high_lbl.setObjectName("mutedNotice")
        legend_row.addWidget(high_lbl)
        root.addLayout(legend_row)

        # Visor principal con escalado fluido <= 1400 px
        self.preview_pane = _ImagePane("Mapa de confianza píxel a píxel")
        self.preview_pane.set_empty_text(
            "Sin mapa de confianza. Ejecuta el pipeline con Drizzle (1.5× o 2.0×) para generarlo."
        )
        root.addWidget(self.preview_pane, 1)

        # Tarjeta compacta de métricas físicas
        metrics_card = QFrame()
        metrics_card.setObjectName("cardFrame")
        metrics_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        grid = QGridLayout(metrics_card)
        grid.setContentsMargins(12, 8, 12, 8)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)

        self.metric_scale_val = QLabel("—")
        self.metric_pixfrac_val = QLabel("—")
        self.metric_mean_conf_val = QLabel("—")
        self.metric_median_cov_val = QLabel("—")
        self.metric_min_cov_val = QLabel("—")
        self.metric_zero_frac_val = QLabel("—")
        for lbl in (
            self.metric_scale_val,
            self.metric_pixfrac_val,
            self.metric_mean_conf_val,
            self.metric_median_cov_val,
            self.metric_min_cov_val,
            self.metric_zero_frac_val,
        ):
            lbl.setObjectName("monoValue")
            lbl.setWordWrap(True)

        grid.addWidget(QLabel("Escala:"), 0, 0)
        grid.addWidget(self.metric_scale_val, 0, 1)
        grid.addWidget(QLabel("pixfrac:"), 0, 2)
        grid.addWidget(self.metric_pixfrac_val, 0, 3)

        grid.addWidget(QLabel("Confianza media:"), 1, 0)
        grid.addWidget(self.metric_mean_conf_val, 1, 1)
        grid.addWidget(QLabel("Cobertura mediana:"), 1, 2)
        grid.addWidget(self.metric_median_cov_val, 1, 3)

        grid.addWidget(QLabel("Cobertura mínima:"), 2, 0)
        grid.addWidget(self.metric_min_cov_val, 2, 1)
        grid.addWidget(QLabel("% sin cobertura (weight = 0):"), 2, 2)
        grid.addWidget(self.metric_zero_frac_val, 2, 3)

        self.status_label = QLabel(
            "El mapa de confianza deriva exclusivamente de cobertura real y consistencia temporal (Welford)."
        )
        self.status_label.setObjectName("mutedNotice")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        grid.addWidget(self.status_label, 3, 0, 1, 4)

        root.addWidget(metrics_card)
        self._update_legend_style()

    def _update_legend_style(self) -> None:
        mode = self.colormap_combo.currentData()
        if mode == self.COLORMAP_GRAYSCALE:
            grad = "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #000000, stop:1 #ffffff)"
        else:
            grad = (
                "qlineargradient(x1:0, y1:0, x2:1, y2:0, "
                "stop:0.0 #0c0826, stop:0.2 #57106e, stop:0.4 #bc3754, "
                "stop:0.6 #f98e09, stop:0.8 #fcd225, stop:1.0 #fcffa4)"
            )
        self.legend_bar.setStyleSheet(
            f"background: {grad}; border: 1px solid #2b3a4e; border-radius: 4px;"
        )

    def set_confidence_data(
        self,
        confidence_map: np.ndarray | None,
        metrics: DrizzleMetrics | None = None,
        *,
        source_path: Path | None = None,
        stack_output_path: Path | None = None,
    ) -> None:
        """Carga el mapa de confianza y métricas del último apilado Drizzle."""
        self._source_path = source_path
        self._stack_output_path = stack_output_path
        self._metrics = metrics

        if confidence_map is None:
            self.clear()
            return

        self._confidence_full = np.asarray(confidence_map, dtype=np.float32)
        self._confidence_preview = _downsample_for_preview(
            self._confidence_full, max_dim=PREVIEW_MAX_DIM
        )
        h_full, w_full = self._confidence_full.shape[:2]
        self.preview_pane.set_title(f"Mapa de confianza ({w_full}×{h_full} px)")
        self.export_confidence_btn.setEnabled(True)

        if metrics is not None:
            self.metric_scale_val.setText(f"{metrics.drizzle_scale:.1f}×")
            self.metric_pixfrac_val.setText(f"{metrics.drizzle_pixfrac:.2f}")
            self.metric_mean_conf_val.setText(f"{metrics.mean_confidence:.3f}")
            self.metric_median_cov_val.setText(f"{metrics.median_coverage:.2f}")
            self.metric_min_cov_val.setText(f"{metrics.min_coverage:.2f}")
            self.metric_zero_frac_val.setText(
                f"{metrics.zero_weight_fraction * 100.0:.3f}% ({metrics.zero_weight_pixels:,} px)"
            )
        else:
            mean_c = float(np.mean(self._confidence_full, dtype=np.float64))
            zero_px = int(np.count_nonzero(self._confidence_full <= 0.0))
            zero_pct = (zero_px / max(1, self._confidence_full.size)) * 100.0
            self.metric_scale_val.setText("—")
            self.metric_pixfrac_val.setText("—")
            self.metric_mean_conf_val.setText(f"{mean_c:.3f}")
            self.metric_median_cov_val.setText("—")
            self.metric_min_cov_val.setText("—")
            self.metric_zero_frac_val.setText(f"{zero_pct:.3f}% ({zero_px:,} px)")

        self._rebuild_preview_pixmap()

    def clear(self) -> None:
        self._confidence_full = None
        self._confidence_preview = None
        self._metrics = None
        self._pixmap_cached = None
        self.export_confidence_btn.setEnabled(False)
        self.preview_pane.set_title("Mapa de confianza píxel a píxel")
        self.preview_pane.set_empty_text(
            "Sin mapa de confianza. Ejecuta el pipeline con Drizzle (1.5× o 2.0×) para generarlo."
        )
        self.preview_pane.set_pixmap(None, 1.0, fit_to_view=True, smooth=True)
        for lbl in (
            self.metric_scale_val,
            self.metric_pixfrac_val,
            self.metric_mean_conf_val,
            self.metric_median_cov_val,
            self.metric_min_cov_val,
            self.metric_zero_frac_val,
        ):
            lbl.setText("—")
        self.status_label.setText(
            "Ejecuta un apilado con Drizzle (1.5× o 2.0×) para generar y exportar el mapa de confianza."
        )

    def _rebuild_preview_pixmap(self) -> None:
        self._update_legend_style()
        if self._confidence_preview is None:
            return
        mode = self.colormap_combo.currentData()
        if mode == self.COLORMAP_GRAYSCALE:
            u8 = np.clip(np.rint(self._confidence_preview * 255.0), 0.0, 255.0).astype(np.uint8)
            u8 = np.ascontiguousarray(u8)
            h, w = u8.shape
            qimg = QImage(u8.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        else:
            rgb = render_confidence_heatmap(self._confidence_preview)
            rgb = np.ascontiguousarray(rgb)
            h, w, _ = rgb.shape
            qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

        self._pixmap_cached = QPixmap.fromImage(qimg)
        self.preview_pane.set_pixmap(self._pixmap_cached, 1.0, fit_to_view=True, smooth=True)

    def _export_confidence_map(self) -> None:
        if self._confidence_full is None:
            return
        if self._stack_output_path is not None:
            suggested = self._stack_output_path.with_name(
                f"{self._stack_output_path.stem}_confidence.tiff"
            )
        else:
            suggested = Path("astra_confidence_map.tiff")

        selected_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Exportar mapa de confianza",
            str(suggested),
            "TIFF 16-bit científico (*.tiff *.tif);;PNG mapa de calor / grises (*.png)",
        )
        if not selected_path:
            return

        out_path = Path(selected_path)
        suffix = out_path.suffix.lower()
        if "PNG" in selected_filter and suffix != ".png":
            out_path = out_path.with_suffix(".png")
        elif "TIFF" in selected_filter and suffix not in (".tiff", ".tif"):
            out_path = out_path.with_suffix(".tiff")

        protected = {p.resolve() for p in (self._source_path, self._stack_output_path) if p is not None}
        if out_path.resolve() in protected:
            QMessageBox.warning(
                self,
                "Ruta protegida",
                "Elige un nombre nuevo para no sobrescribir el .SER original ni el apilado.",
            )
            return

        cmap: ConfidenceColormap = (
            "grayscale"
            if self.colormap_combo.currentData() == self.COLORMAP_GRAYSCALE
            else "heatmap"
        )
        self.export_confidence_btn.setEnabled(False)
        self.status_label.setText(f"Exportando mapa de confianza a {out_path.name}...")
        task = _ConfidenceExportTask(
            self._confidence_full,
            out_path,
            colormap=cmap,
            source_path=self._source_path,
            metadata=self._metrics.to_dict() if self._metrics is not None else None,
        )
        task.signals.finished.connect(self._on_export_done)
        task.signals.failed.connect(self._on_export_failed)
        self._thread_pool.start(task)

    def _on_export_done(self, filename: str) -> None:
        self.export_confidence_btn.setEnabled(True)
        self.status_label.setText(f"Mapa de confianza exportado: {filename}")

    def _on_export_failed(self, error_msg: str) -> None:
        self.export_confidence_btn.setEnabled(True)
        self.status_label.setText(f"Error al exportar mapa de confianza: {error_msg}")
        QMessageBox.critical(self, "Error al exportar mapa de confianza", error_msg)

    def _apply_smooth_pass(self) -> None:
        if self._pixmap_cached is not None and not self._pixmap_cached.isNull():
            self.preview_pane.update_zoom(1.0, fit_to_view=True, smooth=True)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._pixmap_cached is not None and not self._pixmap_cached.isNull():
            self.preview_pane.update_zoom(1.0, fit_to_view=True, smooth=False)
            self._smooth_scale_timer.start()
