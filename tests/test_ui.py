import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
from facerun.ui.main_window import MainWindow


def test_main_window_initializes():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.windowTitle().startswith("FaceRun")
    assert window.view is not None
    assert window.filmstrip is not None
    window.close()
    app.processEvents()


def test_reads_image_from_unicode_path(tmp_path):
    import cv2
    import numpy as np
    from facerun.core.image_io import read_color_image

    image = np.zeros((12, 16, 3), dtype=np.uint8)
    image[:, :, 1] = 180
    encoded_ok, encoded = cv2.imencode(".png", image)
    assert encoded_ok
    image_path = tmp_path / "фото_测试.png"
    encoded.tofile(str(image_path))

    loaded = read_color_image(image_path)
    assert loaded is not None
    assert loaded.shape == image.shape
    assert np.array_equal(loaded, image)


def test_thumbnail_and_spot_healing_are_connected_to_ui():
    import numpy as np

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    image = np.full((96, 96, 3), 120, dtype=np.uint8)
    window.original = image.copy()
    window.result = image.copy()
    window._add_thumbnail("portrait-test.png", image)
    assert window.filmstrip.count() == 1
    assert not window.filmstrip.item(0).icon().isNull()

    window._set_spot_mode(True)
    assert window.view.spot_mode
    before = window.result.copy()
    window._heal_at(48, 48)
    assert len(window._history) == 1
    assert window.result.shape == before.shape
    window.undo()
    assert np.array_equal(window.result, before)
    window.close()
    app.processEvents()


def test_editor_tools_are_wired_for_auto_retouch_mask_and_brush():
    import numpy as np
    from PySide6.QtCore import Qt

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    image = np.full((80, 100, 3), 140, dtype=np.uint8)
    window.original = image.copy()
    window.result = image.copy()
    window._retouch_base = image.copy()

    assert not any(
        isinstance(child, __import__("PySide6.QtWidgets", fromlist=["QPushButton"]).QPushButton)
        and child.text() == "Применить ретушь"
        for child in window.findChildren(__import__("PySide6.QtWidgets", fromlist=["QPushButton"]).QPushButton)
    )
    window._schedule_retouch()
    assert window._retouch_timer.isActive()
    window._toggle_mask(True)
    assert window._mask_enabled
    assert window.view._mask_item.isVisible()
    window.view.set_brush_radius(24)
    assert window.view.brush_radius == 24
    window._set_spot_mode(True)
    assert window.view.spot_mode
    window.view.set_pan_mode(True)
    assert window.view.pan_mode
    window.view.set_pan_mode(False)
    window._retouch_timer.stop()
    window.close()
    app.processEvents()


def test_dock_panels_are_fixed_and_brush_controls_removed():
    from PySide6.QtWidgets import QDockWidget, QSlider, QLabel

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    docks = window.findChildren(QDockWidget)
    assert len(docks) == 2
    for dock in docks:
        assert dock.features() == QDockWidget.DockWidgetFeature.NoDockWidgetFeatures
    assert window.brush_size if hasattr(window, "brush_size") else True
    assert not any(
        isinstance(child, QLabel) and "Размер кисти" in child.text()
        for child in window.findChildren(QLabel)
    )
    window.close()
    app.processEvents()
