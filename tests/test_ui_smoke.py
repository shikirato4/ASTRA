"""Pruebas smoke headless (offscreen) para la interfaz PySide6 ``astra_ui``."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop

from astra_core.planetary.drizzle import DrizzleMetrics
from astra_core.provenance.record import compute_sha256
from astra_ui.app import create_application, main as ui_main
from astra_ui.main_window import AstraMainWindow
from astra_ui.viewer import ComparisonViewer, ConfidenceMapViewer
from astra_ui.worker import PipelineJobConfig, PipelineOutcome, PipelineWorker
from benchmarks.benchmark_planetary import generate_synthetic_ser_streaming


@pytest.fixture(scope="module")
def qapp():
    return create_application(["astra-ui-test"])


def test_main_window_instantiation_and_mode_switching(qapp) -> None:
    window = AstraMainWindow()
    try:
        assert window.current_mode == AstraMainWindow.MODE_GUIDED
        assert window.guided_mode_btn.isChecked()
        assert not window.lab_mode_btn.isChecked()
        assert window.mode_stack.currentIndex() == 0

        # Cambiar a ASTRA Laboratory
        window.set_mode(AstraMainWindow.MODE_LABORATORY)
        assert window.current_mode == AstraMainWindow.MODE_LABORATORY
        assert window.lab_mode_btn.isChecked()
        assert not window.guided_mode_btn.isChecked()
        assert window.mode_stack.currentIndex() == 1
        assert window.endian_combo.count() == 4
        assert window.endian_combo.currentData() == "auto"
        assert window.viewer.zoom_label.text() != window.viewer.fit_btn.text()
        assert window.left_scroll.widgetResizable() is True

        # Verificar nuevos controles de Multipunto y Balance de color en Laboratory
        assert window.align_mode_combo.currentData() == "global"
        assert not window.ap_size_spin.isEnabled()
        window.align_mode_combo.setCurrentIndex(1)
        assert window.align_mode_combo.currentData() == "multipoint"
        assert window.ap_size_spin.isEnabled()
        assert window.ap_overlap_spin.isEnabled()

        assert window.color_balance_combo.currentData() == "none"
        assert not window.gain_r_spin.isEnabled()
        window.color_balance_combo.setCurrentIndex(2)
        assert window.color_balance_combo.currentData() == "manual"
        assert window.gain_r_spin.isEnabled()

        # Regresar a ASTRA Guided y verificar casillas por defecto (no destructivas) y cambio de presets
        window.set_mode(AstraMainWindow.MODE_GUIDED)
        assert window.current_mode == AstraMainWindow.MODE_GUIDED
        assert window.mode_stack.currentIndex() == 0
        assert not window.guided_multipoint_cb.isChecked()
        assert not window.guided_color_balance_cb.isChecked()

        window._preset_radios["conservative"].setChecked(True)
        assert window.keep_spin.value() == pytest.approx(15.0)
        window._preset_radios["high_snr"].setChecked(True)
        assert window.keep_spin.value() == pytest.approx(40.0)
        window._preset_radios["balanced"].setChecked(True)
        assert window.keep_spin.value() == pytest.approx(25.0)
    finally:
        window.close()


def test_ui_worker_end_to_end_and_viewer_controls(qapp, tmp_path: Path) -> None:
    ser_path = tmp_path / "ui_planet.ser"
    generate_synthetic_ser_streaming(
        ser_path,
        num_frames=8,
        width=64,
        height=64,
        seed=321,
        noise_sigma=500.0,
    )
    original_sha256 = compute_sha256(ser_path)

    window = AstraMainWindow()
    try:
        assert window.load_ser_file(ser_path) is True
        assert window.header_table.rowCount() >= 10

        out_tiff = tmp_path / "ui_out.tiff"
        window.lab_output_edit.setText(str(out_tiff))
        config = window.build_current_job_config()
        assert config.ser_path == ser_path
        assert config.output_path == out_tiff

        # Ejecutar PipelineWorker en QThread y esperar resultado con QEventLoop
        outcomes: list[PipelineOutcome] = []
        errors: list[str] = []
        progress_events: list[tuple[str, int, int]] = []

        loop = QEventLoop()
        worker = PipelineWorker(config)
        worker.progress.connect(lambda st, cur, tot, _msg: progress_events.append((st, cur, tot)))
        worker.finished_ok.connect(lambda out: (outcomes.append(out), loop.quit()))
        worker.failed.connect(lambda err: (errors.append(err), loop.quit()))
        worker.cancelled.connect(lambda _msg: loop.quit())
        worker.start()
        loop.exec()
        worker.wait(5000)

        assert not errors
        assert len(outcomes) == 1
        assert progress_events

        # Conectar resultado al flujo de actualización de la ventana
        window._on_worker_finished(outcomes[0])
        assert out_tiff.exists()
        assert outcomes[0].result.provenance_path.exists()
        assert original_sha256 in window.viewer.sha256_value.text()
        assert window.provenance_tree.topLevelItemCount() > 0
        assert original_sha256 in window.provenance_raw_text.toPlainText()

        # Verificar controles del visor Antes/Después y presets de revelado + RGB Align
        window.viewer.set_view_mode(ComparisonViewer.VIEW_BEFORE)
        window.viewer.set_view_mode(ComparisonViewer.VIEW_AFTER)
        window.viewer.set_view_mode(ComparisonViewer.VIEW_SIDE_BY_SIDE)
        window.viewer.zoom_in()
        window.viewer.zoom_out()
        window.viewer.reset_zoom()
        window.viewer.fit_view()
        window.viewer.auto_stretch_checkbox.setChecked(False)
        window.viewer.auto_stretch_checkbox.setChecked(True)

        # Presets de revelado, caché RGB Align y espera del QThreadPool sin errores
        before_cache_ref = window.viewer._before_pixmap_cached
        for preset in ("balanced", "max_detail", "mineral_moon", "raw"):
            window.viewer.apply_develop_preset(preset)
            window.viewer._thread_pool.waitForDone(3000)
            qapp.processEvents()
        # El QPixmap de Antes permaneció cacheado durante los cambios de revelado de Después
        assert window.viewer._before_pixmap_cached is before_cache_ref

        window.viewer.rgb_align_cb.setChecked(True)
        window.viewer._run_preview_develop()
        window.viewer._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert window.viewer._after_preview_rgb_aligned is not None
        window.viewer.rgb_align_cb.setChecked(False)
        window.viewer._run_preview_develop()
        window.viewer._thread_pool.waitForDone(3000)
        qapp.processEvents()

        # Verificar layout responsivo con QSplitters, reescalado automático y cero recorte horizontal
        assert window.main_splitter.childrenCollapsible() is False
        assert window.viewer.vertical_splitter.childrenCollapsible() is False
        window.show()

        def _assert_buttons_inside_left_viewport(buttons) -> None:
            vp = window.left_scroll.viewport()
            vp_rect = vp.rect()
            inner = window.left_scroll.widget()
            assert inner is not None
            assert inner.width() <= vp_rect.width(), (
                f"Desborde horizontal en panel izquierdo: inner={inner.width()} > viewport={vp_rect.width()}"
            )
            for btn in buttons:
                tl = btn.mapTo(vp, btn.rect().topLeft())
                br = btn.mapTo(vp, btn.rect().bottomRight())
                assert tl.x() >= 0, f"Botón {btn.text()!r} recortado por la izquierda ({tl.x()})"
                assert br.x() <= vp_rect.right(), (
                    f"Botón {btn.text()!r} recortado por la derecha ({br.x()} > {vp_rect.right()})"
                )

        sizes_seen: list[tuple[int, int]] = []
        for w_px, h_px in ((960, 640), (1280, 800), (1920, 1080)):
            window.resize(w_px, h_px)
            # Verificar Guided sin recorte horizontal
            window.set_mode(AstraMainWindow.MODE_GUIDED)
            qapp.processEvents()
            _assert_buttons_inside_left_viewport(
                (window.guided_browse_btn, window.guided_out_btn, window.cancel_btn)
            )
            # Verificar Laboratory sin recorte horizontal
            window.set_mode(AstraMainWindow.MODE_LABORATORY)
            qapp.processEvents()
            _assert_buttons_inside_left_viewport(
                (window.lab_browse_btn, window.lab_out_btn, window.cancel_btn)
            )
            window.viewer._refresh_zoom()
            sizes_seen.append(window.viewer.after_pane.displayed_pixmap_size)
        # Al crecer de 960x640 a 1920x1080 en modo Auto, el pixmap mostrado debe adaptarse y crecer
        assert sizes_seen[0][0] > 0
        assert sizes_seen[2][0] >= sizes_seen[0][0]

        # Inmutabilidad del archivo original
        assert compute_sha256(ser_path) == original_sha256
    finally:
        window.close()


def test_ui_worker_clean_cancellation(qapp, tmp_path: Path) -> None:
    ser_path = tmp_path / "cancel_ui.ser"
    generate_synthetic_ser_streaming(
        ser_path,
        num_frames=12,
        width=64,
        height=64,
        seed=555,
    )
    out_tiff = tmp_path / "cancelled_out.tiff"
    config = PipelineJobConfig(
        ser_path=ser_path,
        output_path=out_tiff,
        keep_percent=50.0,
        output_format="tiff",
        quality_method="sobel_gradient_energy",
        bit_depth=16,
    )

    cancelled_msgs: list[str] = []
    loop = QEventLoop()
    worker = PipelineWorker(config)
    worker.request_cancel()  # Cancelación inmediata antes de iniciar etapas
    worker.cancelled.connect(lambda msg: (cancelled_msgs.append(msg), loop.quit()))
    worker.finished_ok.connect(lambda _out: loop.quit())
    worker.failed.connect(lambda _err: loop.quit())
    worker.start()
    loop.exec()
    worker.wait(5000)

    assert len(cancelled_msgs) == 1
    assert not out_tiff.exists()


def test_ui_app_version_and_self_check_flags(qapp, capsys: pytest.CaptureFixture[str]) -> None:
    from astra_core import __version__ as ASTRA_VERSION

    assert ui_main(["--version"]) == 0
    assert f"ASTRA {ASTRA_VERSION}" in capsys.readouterr().out

    assert ui_main(["--self-check"]) == 0
    assert "self-check OK" in capsys.readouterr().out


def test_ui_drizzle_controls_ram_warning_and_confidence_tab_responsive(
    qapp,
    tmp_path: Path,
) -> None:
    """Verifica controles Drizzle, estimador/aviso de RAM, pestaña Mapa de confianza y cero recorte."""
    ser_path = tmp_path / "ui_drizzle.ser"
    generate_synthetic_ser_streaming(
        ser_path,
        num_frames=8,
        width=64,
        height=64,
        seed=909,
        noise_sigma=400.0,
    )

    window = AstraMainWindow()
    try:
        # 1) Controles Drizzle por defecto en Guided y Laboratory
        assert window.guided_drizzle_combo.count() == 3
        assert window.guided_drizzle_combo.currentData() == pytest.approx(1.0)
        assert window.lab_drizzle_combo.count() == 3
        assert window.lab_drizzle_combo.currentData() == pytest.approx(1.0)
        assert not window.lab_pixfrac_spin.isEnabled()
        assert not window.lab_fill_holes_cb.isEnabled()
        assert not window.lab_fill_holes_cb.isChecked()
        assert window.lab_pixfrac_spin.value() == pytest.approx(0.75)

        # 2) Estimador y aviso de RAM en vivo para captura 6096x4051 RGB (1.5x y 2.0x)
        text_15, warn_15 = window._format_drizzle_ram_notice((4051, 6096, 3), 1.5)
        text_20, warn_20 = window._format_drizzle_ram_notice((4051, 6096, 3), 2.0)
        assert "9144×6076 px" in text_15 and "GiB RAM" in text_15 and warn_15 is True
        assert "12192×8102 px" in text_20 and "GiB RAM" in text_20 and warn_20 is True

        # Para captura pequeña 64x64 mono no debe activar aviso > 2 GiB
        assert window.load_ser_file(ser_path) is True
        window.guided_drizzle_combo.setCurrentIndex(2)  # 2.0x
        assert window.guided_drizzle_ram_label.isVisibleTo(window.left_panel)
        assert window.guided_drizzle_ram_label.objectName() == "mutedNotice"
        assert "128×128 px" in window.guided_drizzle_ram_label.text()

        # En Laboratory activar Drizzle habilita pixfrac y fill_holes
        window.set_mode(AstraMainWindow.MODE_LABORATORY)
        window.lab_drizzle_combo.setCurrentIndex(1)  # 1.5x
        assert window.lab_pixfrac_spin.isEnabled()
        assert window.lab_fill_holes_cb.isEnabled()
        assert window.lab_drizzle_ram_label.isVisibleTo(window.left_panel)
        assert "96×96 px" in window.lab_drizzle_ram_label.text()

        # 3) Ejecutar PipelineWorker con Drizzle 1.5x y validar flujo completo en UI
        out_tiff = tmp_path / "ui_drizzle_15x.tiff"
        window.lab_output_edit.setText(str(out_tiff))
        config = window.build_current_job_config()
        assert config.drizzle_scale == pytest.approx(1.5)
        assert config.drizzle_pixfrac == pytest.approx(0.75)
        assert config.drizzle_fill_holes is False

        outcomes: list[PipelineOutcome] = []
        errors: list[str] = []
        loop = QEventLoop()
        worker = PipelineWorker(config)
        worker.finished_ok.connect(lambda out: (outcomes.append(out), loop.quit()))
        worker.failed.connect(lambda err: (errors.append(err), loop.quit()))
        worker.cancelled.connect(lambda _msg: loop.quit())
        worker.start()
        loop.exec()
        worker.wait(5000)

        assert not errors
        assert len(outcomes) == 1
        window._on_worker_finished(outcomes[0])
        assert window._last_confidence_map is not None
        assert window._last_drizzle_metrics is not None
        assert window.confidence_viewer.export_confidence_btn.isEnabled()
        assert window.confidence_viewer.metric_scale_val.text() == "1.5×"

        # 4) Renderizado de confidence_map sintético en heatmap y grayscale + cero recorte en 3 resoluciones
        synth_conf = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape(128, 128)
        synth_metrics = DrizzleMetrics(
            drizzle_scale=2.0,
            drizzle_pixfrac=0.75,
            min_coverage=0.0,
            median_coverage=8.5,
            max_coverage=9.0,
            zero_weight_pixels=12,
            zero_weight_fraction=12 / (128 * 128),
            mean_confidence=float(np.mean(synth_conf)),
            holes_filled=False,
            holes_filled_count=0,
            frame_count=16,
            output_shape=(128, 128),
        )
        window.confidence_viewer.set_confidence_data(synth_conf, synth_metrics)
        assert window.confidence_viewer.colormap_combo.currentData() == ConfidenceMapViewer.COLORMAP_HEATMAP
        assert window.confidence_viewer.preview_pane.displayed_pixmap_size[0] > 0

        # Cambiar a escala de grises y de vuelta a mapa de calor
        window.confidence_viewer.colormap_combo.setCurrentIndex(1)
        assert window.confidence_viewer.colormap_combo.currentData() == ConfidenceMapViewer.COLORMAP_GRAYSCALE
        assert window.confidence_viewer.preview_pane.displayed_pixmap_size[0] > 0
        window.confidence_viewer.colormap_combo.setCurrentIndex(0)

        # Verificar pestaña "Mapa de confianza" sin recortes horizontales en 960x640, 1280x800, 1920x1080
        window.show()
        conf_tab_idx = window.workspace_tabs.indexOf(window.confidence_viewer)
        assert conf_tab_idx >= 0
        window.workspace_tabs.setCurrentIndex(conf_tab_idx)

        for w_px, h_px in ((960, 640), (1280, 800), (1920, 1080)):
            window.resize(w_px, h_px)
            qapp.processEvents()
            cv_rect = window.confidence_viewer.rect()
            btn = window.confidence_viewer.export_confidence_btn
            tl = btn.mapTo(window.confidence_viewer, btn.rect().topLeft())
            br = btn.mapTo(window.confidence_viewer, btn.rect().bottomRight())
            assert tl.x() >= 0, f"Botón exportar confianza recortado a la izquierda en {w_px}x{h_px}"
            assert br.x() <= cv_rect.right(), (
                f"Botón exportar confianza recortado a la derecha en {w_px}x{h_px}: {br.x()} > {cv_rect.right()}"
            )
            assert window.confidence_viewer.preview_pane.displayed_pixmap_size[0] > 0
    finally:
        window.close()


def test_ui_swipe_sync_pan_auto_develop_and_load_stacked_no_clipping(
    qapp,
    tmp_path: Path,
) -> None:
    """Verifica Cortina (Swipe), zoom/paneo sincronizado, Auto-revelado, Abrir apilado y cero recortes."""
    from astra_core.io.export import export_tiff

    # Crear un TIFF 16-bit sintético con textura lunar
    yy, xx = np.mgrid[0:128, 0:128]
    r = np.sqrt((yy - 64.0) ** 2 + (xx - 64.0) ** 2)
    disk = r <= 42.0
    img = np.full((128, 128, 3), 3800.0, dtype=np.float64)
    relief = 22000.0 + 9000.0 * np.cos(r * 0.4)
    img[disk, 0] = relief[disk] * 1.15
    img[disk, 1] = relief[disk] * 0.85
    img[disk, 2] = relief[disk] * 1.10
    tiff_path = export_tiff(img, tmp_path / "prestacked_moon.tiff", bit_depth=16, input_bit_depth=16)

    window = AstraMainWindow()
    try:
        # 1) Abrir apilado directamente desde TIFF
        assert window.load_stacked_image_file(tiff_path) is True
        assert window.viewer.export_btn.isEnabled()
        assert window.viewer.auto_develop_btn.isEnabled()

        # 2) Auto-revelado científico mueve sliders reales y muestra diagnóstico
        diag = window.viewer.apply_auto_develop()
        window.viewer._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert diag is not None
        assert "MAD=" in window.viewer.develop_status_label.text()
        assert window.viewer.detail_slider.value() > 0

        # 3) Modo Cortina (Swipe) interactivo
        window.viewer.set_view_mode(ComparisonViewer.VIEW_SWIPE)
        assert window.viewer.swipe_pane.isVisibleTo(window.viewer)
        assert not window.viewer.before_pane.isVisibleTo(window.viewer)
        window.viewer.swipe_pane.canvas.set_split_ratio(0.32)
        assert window.viewer.swipe_pane.canvas.split_ratio == pytest.approx(0.32)

        # 4) Zoom con rueda + paneo sincronizado en Lado a lado
        window.viewer.set_view_mode(ComparisonViewer.VIEW_SIDE_BY_SIDE)
        window.show()
        window.resize(1280, 800)
        qapp.processEvents()
        window.viewer._on_wheel_zoom(4.0)  # Acercar a 400% para habilitar scrollbars
        qapp.processEvents()
        window.viewer.before_pane.set_pan_fraction(0.75, 0.25)
        window.viewer.before_pane.pan_fraction_changed.emit(0.75, 0.25)
        qapp.processEvents()
        fx_after, fy_after = window.viewer.after_pane.get_pan_fraction()
        assert 0.0 <= fx_after <= 1.0 and 0.0 <= fy_after <= 1.0

        # Botón rápido Ajustar (alterna 100% / Encajar)
        window.viewer._toggle_fit_or_100()
        assert window.viewer._fit_to_view is True

        # 5) Cero recortes horizontales y verticales de la línea de estado en 960x640, 1280x800, 1920x1080
        for w_px, h_px in ((960, 640), (1280, 800), (1920, 1080)):
            window.resize(w_px, h_px)
            qapp.processEvents()
            # Scroll al fondo del panel de revelado y comprobar que develop_status_label tiene altura visible >= sizeHint
            vbar = window.viewer.bottom_scroll.verticalScrollBar()
            vbar.setValue(vbar.maximum())
            qapp.processEvents()
            lbl = window.viewer.develop_status_label
            assert lbl.height() >= lbl.minimumSizeHint().height()
            assert lbl.width() <= window.viewer.bottom_scroll.viewport().width()
    finally:
        window.close()


def test_ui_magenta_tiff_auto_neutralize_presets_ser_redirect_and_toolbar_bounds(
    qapp,
    tmp_path: Path,
) -> None:
    """Valida auto-neutralización en TIFF magenta, presets coherentes, redirección .SER y cero recorte en barras."""
    from astra_core.io.export import export_tiff

    # TIFF 16-bit con pedestal y disco fuertemente magenta (típico PIPP/RAW)
    yy, xx = np.mgrid[0:128, 0:128]
    r = np.sqrt((yy - 64.0) ** 2 + (xx - 64.0) ** 2)
    disk = r <= 42.0
    raw_magenta = np.zeros((128, 128, 3), dtype=np.float64)
    raw_magenta[:, :, 0] = 4800.0
    raw_magenta[:, :, 1] = 1800.0
    raw_magenta[:, :, 2] = 4400.0
    relief = 22000.0 + 8000.0 * np.cos(r * 0.4)
    raw_magenta[disk, 0] = relief[disk] * 1.35 + 3000.0
    raw_magenta[disk, 1] = relief[disk] * 0.70 + 1800.0
    raw_magenta[disk, 2] = relief[disk] * 1.25 + 2800.0
    tiff_path = export_tiff(
        np.clip(raw_magenta, 0.0, 65535.0),
        tmp_path / "magenta_pipp_stack.tiff",
        bit_depth=16,
        input_bit_depth=16,
    )

    ser_path = tmp_path / "redirect_test.ser"
    generate_synthetic_ser_streaming(ser_path, num_frames=4, width=32, height=32, seed=77)

    window = AstraMainWindow()
    try:
        # 1) Al abrir TIFF con dominante magenta fuerte: Antes queda crudo y Después activa auto_neutralize_cb
        assert window.load_stacked_image_file(tiff_path) is True
        window.viewer._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert window.viewer.auto_neutralize_cb.isChecked() is True
        assert window.viewer._before_preview is not None
        assert float(np.mean(window.viewer._before_preview[:10, :10, 0])) > 4000.0

        # 2) Presets coherentes: Crudo apaga balance neutro; Equilibrado/Máximo detalle/Luna Mineral lo activan
        #    y solo el botón de preset activo permanece marcado (isChecked() == True).
        all_preset_btns = (
            window.viewer.preset_raw_btn,
            window.viewer.preset_balanced_btn,
            window.viewer.preset_max_btn,
            window.viewer.preset_mineral_btn,
            window.viewer.auto_develop_btn,
        )
        assert not window.viewer.reset_develop_btn.isCheckable()
        assert not window.viewer.export_btn.isCheckable()
        assert not window.viewer.open_folder_btn.isCheckable()

        # Al cargar TIFF con auto-neutralización puntual, ningún preset queda marcado
        assert all(not b.isChecked() for b in all_preset_btns)

        window.viewer.apply_develop_preset("raw")
        assert window.viewer.auto_neutralize_cb.isChecked() is False
        assert window.viewer.preset_raw_btn.isChecked() is True
        assert sum(b.isChecked() for b in all_preset_btns) == 1

        window.viewer.apply_develop_preset("balanced")
        window.viewer._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert window.viewer.auto_neutralize_cb.isChecked() is True
        assert window.viewer.preset_balanced_btn.isChecked() is True
        assert not window.viewer.preset_raw_btn.isChecked()
        assert sum(b.isChecked() for b in all_preset_btns) == 1

        window.viewer.apply_develop_preset("mineral_moon")
        window.viewer._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert window.viewer.auto_neutralize_cb.isChecked() is True
        assert window.viewer.preset_mineral_btn.isChecked() is True
        assert not window.viewer.preset_balanced_btn.isChecked()
        assert sum(b.isChecked() for b in all_preset_btns) == 1

        # Edición manual (mover deslizador o cambiar casilla) desmarca el preset activo
        window.viewer.white_point_slider.setValue(45)
        assert window.viewer.white_point_val_label.text() == "0.45"
        assert all(not b.isChecked() for b in all_preset_btns)

        window.viewer.apply_develop_preset("raw")
        assert window.viewer.white_point_slider.value() == 100
        assert window.viewer.preset_raw_btn.isChecked() is True

        window.viewer.detail_slider.setValue(110)
        assert all(not b.isChecked() for b in all_preset_btns)

        window.viewer.apply_auto_develop()
        window.viewer._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert window.viewer.auto_neutralize_cb.isChecked() is True
        assert window.viewer.auto_develop_btn.isChecked() is True
        assert sum(b.isChecked() for b in all_preset_btns) == 1

        window.viewer.rgb_align_cb.setChecked(not window.viewer.rgb_align_cb.isChecked())
        assert all(not b.isChecked() for b in all_preset_btns)

        # 3) Si el usuario elige un .SER desde Abrir apilado, redirige al cargador .SER sin error
        assert window.load_stacked_image_file(ser_path) is True
        assert window._ser_path == ser_path
        assert window.header_table.rowCount() >= 10

        # 4) Cero recortes en barra superior (ASTRA Laboratory) y barra del visor (Auto-stretch) en 1280x800 y 1366x768
        window.show()
        for w_px, h_px in ((1280, 800), (1366, 768), (1920, 1080)):
            window.resize(w_px, h_px)
            qapp.processEvents()

            top_rect = window.top_bar.rect()
            lab_br = window.lab_mode_btn.mapTo(window.top_bar, window.lab_mode_btn.rect().bottomRight())
            assert lab_br.x() <= top_rect.right(), (
                f"Botón ASTRA Laboratory recortado en {w_px}x{h_px}: {lab_br.x()} > {top_rect.right()}"
            )

            viewer_rect = window.viewer.rect()
            as_br = window.viewer.auto_stretch_checkbox.mapTo(
                window.viewer,
                window.viewer.auto_stretch_checkbox.rect().bottomRight(),
            )
            assert as_br.x() <= viewer_rect.right(), (
                f"Auto-stretch recortado en {w_px}x{h_px}: {as_br.x()} > {viewer_rect.right()}"
            )

        # 5) Verificar que Auto-stretch en array_to_display_qimage es estrictamente escalar global (no tiñe grises neutros)
        from astra_ui.viewer import array_to_display_qimage

        neutral_grad = np.zeros((32, 32, 3), dtype=np.float32)
        neutral_grad[:, :, 0] = np.linspace(100.0, 40000.0, 32 * 32, dtype=np.float32).reshape(32, 32)
        neutral_grad[:, :, 1] = neutral_grad[:, :, 0]
        neutral_grad[:, :, 2] = neutral_grad[:, :, 0]
        qimg = array_to_display_qimage(neutral_grad, auto_stretch=True)
        px_mid = qimg.pixelColor(16, 16)
        assert px_mid.red() == px_mid.green() == px_mid.blue()
    finally:
        window.close()


def test_ui_advanced_color_section_collapse_reset_and_no_clipping(qapp, tmp_path: Path) -> None:
    """Verifica sección desplegable Color avanzado: colapsada al inicio, desmarca preset, reset parcial y cero recortes."""
    from astra_core.io.export import export_tiff
    from astra_ui.main_window import AstraMainWindow

    img = np.zeros((64, 64, 3), dtype=np.uint16)
    img[16:48, 16:48] = [30000, 31000, 33000]
    tiff_path = export_tiff(img, tmp_path / "color_adv_ui.tiff", bit_depth=16, input_bit_depth=16)

    window = AstraMainWindow()
    try:
        window.show()
        qapp.processEvents()
        assert window.load_stacked_image_file(tiff_path) is True
        v = window.viewer

        # 1) Arranca colapsada por defecto
        assert v.advanced_color_toggle_btn.isChecked() is False
        assert v.advanced_color_panel.isVisible() is False

        # 2) Despliegue correcto
        v.advanced_color_toggle_btn.setChecked(True)
        qapp.processEvents()
        assert v.advanced_color_panel.isVisible() is True
        assert v.advanced_color_toggle_btn.text().startswith("▾")

        # 3) Activar preset Equilibrado y mover Temperatura desmarca el preset activo
        v.apply_develop_preset("balanced")
        v._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert v.preset_balanced_btn.isChecked() is True
        saved_detail = v.detail_slider.value()
        assert saved_detail > 0

        v.temperature_slider.setValue(25)
        v.vibrance_slider.setValue(30)
        v.sat_blue_cyan_slider.setValue(40)
        v._dispatch_preview_develop()
        v._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert all(not b.isChecked() for b in v._preset_buttons.values())
        assert v.temperature_val_label.text() == "+25"
        assert "Temp=+25" in v.develop_status_label.text()
        assert "Vib=+30" in v.develop_status_label.text()
        assert "Azul=+40" in v.develop_status_label.text()

        # 4) Restablecer color devuelve solo los 6 deslizadores a 0 sin tocar Wavelets
        v.reset_advanced_color()
        v._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert v.temperature_slider.value() == 0
        assert v.tint_slider.value() == 0
        assert v.vibrance_slider.value() == 0
        assert v.sat_red_ochre_slider.value() == 0
        assert v.sat_yellow_slider.value() == 0
        assert v.sat_blue_cyan_slider.value() == 0
        assert v.detail_slider.value() == saved_detail

        # 5) Cero recortes horizontales en 960x640, 1280x800 y 1920x1080 (colapsada y desplegada)
        window.show()
        for expanded in (False, True):
            v.advanced_color_toggle_btn.setChecked(expanded)
            for w_px, h_px in ((960, 640), (1280, 800), (1920, 1080)):
                window.resize(w_px, h_px)
                qapp.processEvents()
                vp = v.bottom_scroll.viewport().rect()
                toggle_br = v.advanced_color_toggle_btn.mapTo(
                    v.bottom_scroll.viewport(),
                    v.advanced_color_toggle_btn.rect().bottomRight(),
                )
                assert toggle_br.x() <= vp.right() + 2, (
                    f"Toggle Color avanzado recortado en {w_px}x{h_px} (expanded={expanded})"
                )
                if expanded:
                    reset_br = v.reset_color_btn.mapTo(
                        v.bottom_scroll.viewport(),
                        v.reset_color_btn.rect().bottomRight(),
                    )
                    assert reset_br.x() <= vp.right() + 2, (
                        f"Restablecer color recortado en {w_px}x{h_px}"
                    )
    finally:
        window.close()


def test_ui_histogram_undo_redo_and_user_presets_no_clipping(qapp, tmp_path: Path) -> None:
    """Verifica histograma RGB en vivo, Undo/Redo, guardar/cargar presets .json y cero recortes UI."""
    from astra_core.io.export import export_tiff
    from astra_ui.main_window import AstraMainWindow

    img = np.zeros((64, 64, 3), dtype=np.uint16)
    img[12:52, 12:52] = [28000, 30000, 33000]
    img[24:32, 24:32] = [65535, 65535, 65535]
    tiff_path = export_tiff(img, tmp_path / "hist_undo_preset.tiff", bit_depth=16, input_bit_depth=16)

    window = AstraMainWindow()
    try:
        window.show()
        qapp.processEvents()
        assert window.load_stacked_image_file(tiff_path) is True
        v = window.viewer

        # 1) Histograma cargado y actualizado al revelar
        assert v.histogram_widget.histogram_data is not None
        assert v.histogram_widget.histogram_data["total_pixels"] == 64 * 64
        assert v.histogram_widget.histogram_data["clipped_high_pct"] > 0.1

        # 2) Historial Undo / Redo: Equilibrado -> Luna Mineral -> Undo -> Redo
        assert v.can_undo() is False
        assert v.can_redo() is False

        v.apply_develop_preset("balanced")
        v._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert v.can_undo() is True
        assert v.preset_balanced_btn.isChecked() is True
        balanced_detail = v.detail_slider.value()
        balanced_mineral = v.mineral_slider.value()

        v.apply_develop_preset("mineral_moon")
        v._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert v.preset_mineral_btn.isChecked() is True
        assert v.mineral_slider.value() == 350

        assert v.undo_develop() is True
        v._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert v.preset_balanced_btn.isChecked() is True
        assert v.detail_slider.value() == balanced_detail
        assert v.mineral_slider.value() == balanced_mineral
        assert v.can_redo() is True

        assert v.redo_develop() is True
        v._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert v.preset_mineral_btn.isChecked() is True
        assert v.mineral_slider.value() == 350

        # Coalescencia de slider: registrar solo al soltar (sliderReleased)
        v.temperature_slider.setValue(10)
        v.temperature_slider.setValue(22)
        v.temperature_slider.sliderReleased.emit()
        assert v.undo_develop() is True
        assert v.temperature_slider.value() == 0
        assert v.redo_develop() is True
        assert v.temperature_slider.value() == 22

        # 3) Guardar y cargar preset .json sin diálogo bloqueante
        v.sat_blue_cyan_slider.setValue(35)
        v.white_point_slider.setValue(80)
        preset_file = v.save_develop_preset_to_path(tmp_path / "lunar_custom.json", name="Lunar Custom")
        assert preset_file.exists()

        v.apply_develop_preset("raw")
        assert v.temperature_slider.value() == 0
        assert v.sat_blue_cyan_slider.value() == 0
        assert v.white_point_slider.value() == 100

        loaded = v.load_develop_preset_from_path(preset_file)
        v._thread_pool.waitForDone(3000)
        qapp.processEvents()
        assert loaded.temperature == pytest.approx(22.0)
        assert loaded.sat_blue_cyan == pytest.approx(35.0)
        assert v.temperature_slider.value() == 22
        assert v.sat_blue_cyan_slider.value() == 35
        assert v.white_point_slider.value() == 80

        bad_file = tmp_path / "bad_preset.json"
        bad_file.write_text('{"schema": "invalid"}', encoding="utf-8")
        with pytest.raises(ValueError, match="Esquema"):
            v.load_develop_preset_from_path(bad_file)

        # 4) Cero recortes horizontales en 960x640, 1280x800 y 1920x1080
        for w_px, h_px in ((960, 640), (1280, 800), (1920, 1080)):
            window.resize(w_px, h_px)
            qapp.processEvents()
            vp = v.bottom_scroll.viewport().rect()
            for widget in (v.undo_btn, v.redo_btn, v.save_preset_btn, v.load_preset_btn, v.histogram_widget):
                br = widget.mapTo(v.bottom_scroll.viewport(), widget.rect().bottomRight())
                assert br.x() <= vp.right() + 2, f"{widget} recortado en {w_px}x{h_px}"
    finally:
        window.close()
