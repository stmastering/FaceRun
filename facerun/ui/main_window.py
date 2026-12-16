from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QAction, QImage, QPixmap
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QLabel, QFileDialog, QVBoxLayout, QSlider,
    QPushButton, QDockWidget, QListWidget, QMessageBox, QToolBar, QStatusBar
)
from facerun.core.retouch import RetouchSettings
from facerun.core.image_io import read_color_image
from facerun.workers import RetouchWorker, BatchWorker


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
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._pixmap = QPixmap.fromImage(qimg)
        self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            ))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FaceRun — Portrait Studio")
        self.resize(1440, 900)
        self.pool = QThreadPool.globalInstance()
        self.original = None
        self.result = None
        self.current_path = None
        self._history: list[np.ndarray] = []
        self._redo_history: list[np.ndarray] = []
        self._showing_original = False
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
        for label, callback in (
            ("Открыть", self.open_image), ("Пакетная обработка", self.batch_export),
            ("Экспорт", self.export_image), ("До / После", self.toggle_compare),
            ("Отменить", self.undo), ("Повторить", self.redo)
        ):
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
        reset_btn = QPushButton("Сбросить")
        reset_btn.clicked.connect(self.reset)
        controls.addWidget(reset_btn)
        controls.addStretch(1)
        dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        film = QDockWidget("Фотолента", self)
        self.filmstrip = QListWidget()
        self.filmstrip.itemDoubleClicked.connect(
            lambda item: self.load_path(item.data(Qt.ItemDataRole.UserRole))
        )
        film.setWidget(self.filmstrip)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, film)
        self.setStatusBar(QStatusBar())

    def _slider(self, layout, value):
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(value)
        layout.addWidget(slider)
        return slider

    def _settings(self):
        return RetouchSettings(
            self.smooth.value() / 100, self.tone.value() / 100,
            self.texture.value() / 100
        )

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть фотографию", "",
            "Изображения (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)"
        )
        if path:
            self.load_path(path)

    def load_path(self, path):
        if not path:
            return
        try:
            image = read_color_image(path)
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(
                self, "FaceRun",
                f"Не удалось прочитать файл:\\n{path}\\n\\nПричина: {exc}"
            )
            return
        if image is None:
            QMessageBox.warning(
                self, "FaceRun",
                f"Не удалось декодировать изображение. Проверьте формат и целостность файла:\\n{path}"
            )
            return
        self.current_path = Path(path)
        self.original = image
        self.result = image.copy()
        self._history.clear()
        self._redo_history.clear()
        self._showing_original = False
        self.view.set_image(image)
        self.filmstrip.addItem(str(path))
        item = self.filmstrip.item(self.filmstrip.count() - 1)
        item.setData(Qt.ItemDataRole.UserRole, str(path))
        self.statusBar().showMessage(f"{image.shape[1]} × {image.shape[0]} px")

    def apply_retouch(self):
        if self.original is None:
            return
        self.statusBar().showMessage("Обработка…")
        worker = RetouchWorker(self.original, self._settings())
        worker.signals.finished.connect(self._on_result)
        worker.signals.error.connect(
            lambda msg: QMessageBox.critical(self, "Ошибка обработки", msg)
        )
        self.pool.start(worker)

    def _on_result(self, image):
        if self.result is not None:
            self._history.append(self.result.copy())
        self._redo_history.clear()
        self.result = image
        self._showing_original = False
        self.view.set_image(image)
        self.statusBar().showMessage("Готово — оригинал не изменён")

    def toggle_compare(self):
        if self.original is None or self.result is None:
            return
        self._showing_original = not self._showing_original
        self.view.set_image(self.original if self._showing_original else self.result)

    def undo(self):
        if self._history and self.result is not None:
            self._redo_history.append(self.result.copy())
            self.result = self._history.pop()
            self._showing_original = False
            self.view.set_image(self.result)
            self.statusBar().showMessage("Последнее изменение отменено")

    def redo(self):
        if self._redo_history and self.result is not None:
            self._history.append(self.result.copy())
            self.result = self._redo_history.pop()
            self._showing_original = False
            self.view.set_image(self.result)
            self.statusBar().showMessage("Изменение восстановлено")

    def reset(self):
        if self.original is not None:
            if self.result is not None:
                self._history.append(self.result.copy())
                self._redo_history.clear()
            self.result = self.original.copy()
            self._showing_original = False
            self.view.set_image(self.original)

    def batch_export(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Выберите фотографии для пакетной обработки", "",
            "Изображения (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)"
        )
        if not paths:
            return
        output_dir = QFileDialog.getExistingDirectory(self, "Папка экспорта")
        if not output_dir:
            return
        self.statusBar().showMessage(f"Пакетная обработка: {len(paths)} файлов…")
        worker = BatchWorker(paths, output_dir, self._settings())
        worker.signals.finished.connect(self._on_batch_done)
        worker.signals.error.connect(
            lambda msg: QMessageBox.critical(self, "Ошибка пакетной обработки", msg)
        )
        self.pool.start(worker)

    def _on_batch_done(self, written):
        QMessageBox.information(
            self, "FaceRun",
            f"Пакетная обработка завершена. Сохранено файлов: {len(written)}."
        )
        self.statusBar().showMessage(f"Пакетный экспорт завершён: {len(written)} файлов")

    def export_image(self):
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт результата", "retouched.png",
            "JPEG (*.jpg *.jpeg);;PNG (*.png);;TIFF (*.tif *.tiff)"
        )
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
