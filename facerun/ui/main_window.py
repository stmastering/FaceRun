from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QLabel, QFileDialog, QVBoxLayout, QHBoxLayout,
    QSlider, QPushButton, QDockWidget, QListWidget, QMessageBox, QToolBar,
    QStatusBar
)
from facerun.core.retouch import RetouchSettings
from facerun.workers import RetouchWorker


class ImageView(QLabel):
    def __init__(self):
        super().__init__("Откройте портрет для начала работы")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(500, 400)
        self.setStyleSheet("background:#17191d;color:#aab0bb;border:0")
        self._pixmap = None

    def set_image(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3*w, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FaceRun — Portrait Studio")
        self.resize(1440, 900)
        self.pool = QThreadPool.globalInstance()
        self.original = None
        self.result = None
        self.current_path = None
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet("""
            QMainWindow,QWidget { background:#202329;color:#e8eaf0;font-size:13px; }
            QDockWidget::title { background:#292e36;padding:8px; }
            QPushButton { background:#343b47;border:1px solid #485160;border-radius:6px;padding:8px; }
            QPushButton:hover { background:#414b5a; }
            QSlider::groove:horizontal { height:5px;background:#454c57; }
            QSlider::handle:horizontal { background:#9daec8;width:14px;margin:-5px 0;border-radius:7px; }
        """)
        self.view = ImageView()
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self.view, 1)
        self.setCentralWidget(central)

        toolbar = QToolBar("Основные действия")
        self.addToolBar(toolbar)
        for label, callback in (("Открыть", self.open_image), ("Экспорт", self.export_image),
                                ("До / После", self.toggle_compare)):
            action = QAction(label, self)
            action.triggered.connect(callback)
            toolbar.addAction(action)

        dock = QDockWidget("Ретушь", self)
        panel = QWidget()
        controls = QVBoxLayout(panel)
        controls.addWidget(QLabel("Естественное сглаживание"))
        self.smooth = self._slider(controls, 28)
        controls.addWidget(QLabel("Выравнивание тона"))
        self.tone = self._slider(controls, 12)
        controls.addWidget(QLabel("Сохранение текстуры"))
        self.texture = self._slider(controls, 82)
        apply_btn = QPushButton("Применить")
        apply_btn.clicked.connect(self.apply_retouch)
        controls.addWidget(apply_btn)
        undo_btn = QPushButton("Сбросить")
        undo_btn.clicked.connect(self.reset)
        controls.addWidget(undo_btn)
        controls.addStretch(1)
        dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        film = QDockWidget("Фотолента", self)
        self.filmstrip = QListWidget()
        self.filmstrip.itemDoubleClicked.connect(lambda item: self.load_path(item.data(Qt.ItemDataRole.UserRole)))
        film.setWidget(self.filmstrip)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, film)
        self.setStatusBar(QStatusBar())

    def _slider(self, layout, value):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(value)
        layout.addWidget(slider)
        return slider

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть фотографию", "",
            "Изображения (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)")
        if path:
            self.load_path(path)

    def load_path(self, path):
        if not path:
            return
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            QMessageBox.warning(self, "FaceRun", "Не удалось открыть изображение.")
            return
        self.current_path = Path(path)
        self.original = image
        self.result = image.copy()
        self.view.set_image(image)
        self.filmstrip.addItem(str(path))
        item = self.filmstrip.item(self.filmstrip.count()-1)
        item.setData(Qt.ItemDataRole.UserRole, str(path))
        self.statusBar().showMessage(f"{image.shape[1]} × {image.shape[0]} px")

    def apply_retouch(self):
        if self.original is None:
            return
        settings = RetouchSettings(self.smooth.value()/100, self.tone.value()/100,
                                   self.texture.value()/100)
        self.statusBar().showMessage("Обработка…")
        worker = RetouchWorker(self.original, settings)
        worker.signals.finished.connect(self._on_result)
        worker.signals.error.connect(lambda msg: QMessageBox.critical(self, "Ошибка обработки", msg))
        self.pool.start(worker)

    def _on_result(self, image):
        self.result = image
        self.view.set_image(image)
        self.statusBar().showMessage("Готово — оригинал не изменён")

    def toggle_compare(self):
        if self.original is not None:
            self.view.set_image(self.original if self.result is not None and
                                self.view._pixmap is not None and
                                getattr(self, "_showing_original", False) is False else self.result)
            self._showing_original = not getattr(self, "_showing_original", False)

    def reset(self):
        if self.original is not None:
            self.result = self.original.copy()
            self.view.set_image(self.original)
            self._showing_original = False

    def export_image(self):
        if self.result is None:
            return
        path, selected = QFileDialog.getSaveFileName(self, "Экспорт результата", "retouched.png",
            "JPEG (*.jpg *.jpeg);;PNG (*.png);;TIFF (*.tif *.tiff)")
        if not path:
            return
        suffix = Path(path).suffix.lower()
        if not suffix:
            path += ".png"
            suffix = ".png"
        params = [cv2.IMWRITE_JPEG_QUALITY, 96] if suffix in (".jpg", ".jpeg") else []
        if not cv2.imwrite(path, self.result, params):
            QMessageBox.warning(self, "FaceRun", "Не удалось сохранить файл.")
        else:
            self.statusBar().showMessage(f"Экспортировано: {path}")
