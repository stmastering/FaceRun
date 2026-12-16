import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDockWidget, QPushButton
from facerun.ui.main_window import MainWindow


def test_main_window_initializes_with_single_ai_action():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert window.windowTitle().startswith("FaceRun")
    assert window.view is not None
    assert window.filmstrip is not None
    ai_buttons = [
        button for button in window.findChildren(QPushButton)
        if "AI" in button.text()
    ]
    assert len(ai_buttons) == 1
    assert ai_buttons[0].text() == "AI-ретушь"
    assert window.ai_strength.value() == 70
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


def test_dock_panels_are_fixed():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    docks = window.findChildren(QDockWidget)
    assert len(docks) == 2
    for dock in docks:
        assert dock.features() == QDockWidget.DockWidgetFeature.NoDockWidgetFeatures
    window.close()
    app.processEvents()
