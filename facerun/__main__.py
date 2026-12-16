from __future__ import annotations

import sys

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from facerun.core.retouchformer import RetouchFormerEngine, bundled_model_paths
from facerun.ui.main_window import MainWindow


def _smoke_test_ai() -> int:
    import torch

    torch.set_num_threads(2)
    source, checkpoint = bundled_model_paths()
    engine = RetouchFormerEngine(source, checkpoint)
    sample = np.full((512, 512, 3), (110, 145, 180), dtype=np.uint8)
    result = engine.retouch(sample)
    if result.shape != sample.shape or result.dtype != np.uint8:
        raise RuntimeError("RetouchFormer packaged inference returned an invalid image.")
    return 0


def main() -> int:
    if "--smoke-ai" in sys.argv:
        return _smoke_test_ai()

    app = QApplication(sys.argv)
    app.setApplicationName("FaceRun")
    app.setOrganizationName("FaceRun")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
