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
