from __future__ import annotations

from pathlib import Path
import cv2
from PySide6.QtCore import QObject, QRunnable, Signal, Slot
import numpy as np
from facerun.core.retouch import RetouchSettings, retouch_image
from facerun.core.image_io import read_color_image


class WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)


class RetouchWorker(QRunnable):
    def __init__(
        self, image: np.ndarray, settings: RetouchSettings,
        feature_protection: np.ndarray | None = None
    ):
        super().__init__()
        self.image = image.copy()
        self.settings = settings
        self.feature_protection = (
            feature_protection.copy() if feature_protection is not None else None
        )
        self.signals = WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            self.signals.finished.emit(retouch_image(self.image, self.settings, self.feature_protection))
        except Exception as exc:
            self.signals.error.emit(str(exc))


class BatchWorker(QRunnable):
    """Retouch a list of files without blocking the GUI thread."""
    def __init__(self, paths: list[str], output_dir: str, settings: RetouchSettings):
        super().__init__()
        self.paths = list(paths)
        self.output_dir = Path(output_dir)
        self.settings = settings
        self.signals = WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            written = []
            for source in self.paths:
                image = read_color_image(source)
                if image is None:
                    continue
                result = retouch_image(image, self.settings)
                target = self.output_dir / f"{Path(source).stem}_facerun.png"
                if cv2.imwrite(str(target), result):
                    written.append(str(target))
            self.signals.finished.emit(written)
        except Exception as exc:
            self.signals.error.emit(str(exc))
