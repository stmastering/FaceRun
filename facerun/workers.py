from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, Signal, Slot
import numpy as np
from facerun.core.retouch import RetouchSettings, retouch_image


class WorkerSignals(QObject):
    finished = Signal(object)
    error = Signal(str)


class RetouchWorker(QRunnable):
    def __init__(self, image: np.ndarray, settings: RetouchSettings):
        super().__init__()
        self.image = image.copy()
        self.settings = settings
        self.signals = WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            self.signals.finished.emit(retouch_image(self.image, self.settings))
        except Exception as exc:
            self.signals.error.emit(str(exc))
