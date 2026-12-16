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


class RetouchFormerWorker(QRunnable):
    """Load optional RetouchFormer and run inference without blocking the UI."""

    def __init__(
        self, image: np.ndarray, source_root: str, checkpoint: str,
        strength: float = 1.0, engine=None
    ):
        super().__init__()
        self.image = image.copy()
        self.source_root = source_root
        self.checkpoint = checkpoint
        self.strength = float(np.clip(strength, 0.0, 1.0))
        self.engine = engine
        self.signals = WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            if self.engine is None:
                from facerun.core.retouchformer import RetouchFormerEngine
                self.engine = RetouchFormerEngine(self.source_root, self.checkpoint)
            generated = self.engine.retouch(self.image)
            result = cv2.addWeighted(
                self.image, 1.0 - self.strength, generated, self.strength, 0.0
            )
            self.signals.finished.emit((result, self.engine))
        except Exception as exc:
            self.signals.error.emit(str(exc))
