"""Pruebas smoke headless (offscreen) para la interfaz PySide6 ``astra_ui``."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEventLoop

from astra_core.provenance.record import compute_sha256
from astra_ui.app import create_application, main as ui_main
from astra_ui.main_window import AstraMainWindow
from astra_ui.viewer import ComparisonViewer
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
    assert ui_main(["--version"]) == 0
    assert "ASTRA 0.1.0" in capsys.readouterr().out

    assert ui_main(["--self-check"]) == 0
    assert "self-check OK" in capsys.readouterr().out
