from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThreadPool, QSize
from PySide6.QtGui import QAction, QImage, QPixmap, QIcon
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QLabel, QFileDialog, QVBoxLayout, QHBoxLayout,
    QSlider, QPushButton, QDockWidget, QListWidget, QListWidgetItem,
    QMessageBox, QToolBar, QStatusBar, QGraphicsView, QGraphicsScene,
    QGraphicsPixmapItem, QAbstractItemView
)

from facerun.core.retouch import RetouchSettings, remove_spot
from facerun.core.image_io import read_color_image
from facerun.workers import RetouchWorker, BatchWorker


class ImageView(QGraphicsView):
    """Pixel-accurate image canvas with cursor-anchored wheel zoom and spot clicks."""

    def __init__(self):
        super().__init__()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self._fit_mode = True
        self._has_image = False
        self.spot_mode = False
        self.spot_callback = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(500, 400)
        self.setBackgroundBrush(Qt.GlobalColor.darkGray)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setRenderHints(self.renderHints())

    def set_image(self, bgr: np.ndarray, fit: bool = False):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._item.setPixmap(QPixmap.fromImage(qimg))
        self._scene.setSceneRect(0, 0, w, h)
        self._has_image = True
        if fit:
            self.fit_to_window()

    def fit_to_window(self):
        if not self._has_image:
            return
        self._fit_mode = True
        self.resetTransform()
        self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event):
        if not self._has_image:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        factor = 1.20 if delta > 0 else 1.0 / 1.20
        current = self.transform().m11()
        target = current * factor
        if 0.05 <= target <= 12.0:
            self._fit_mode = False
            self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event):
        if self.spot_mode and event.button() == Qt.MouseButton.LeftButton and self._has_image:
            point = self.mapToScene(event.position().toPoint())
            x, y = int(point.x()), int(point.y())
            pixmap = self._item.pixmap()
            if 0 <= x < pixmap.width() and 0 <= y < pixmap.height():
                if self.spot_callback:
                    self.spot_callback(x, y)
                event.accept()
                return
        super().mousePressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_mode:
            self.fit_to_window()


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
        self._workers = []
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet("""
            QMainWindow,QWidget { background:#202329;color:#e8eaf0;font-size:13px; }
            QDockWidget::title { background:#292e36;padding:8px; }
            QPushButton { background:#343b47;border:1px solid #485160;border-radius:6px;padding:8px; }
            QPushButton:hover { background:#414b5a; }
            QSlider::groove:horizontal { height:5px;background:#454c57; }
            QSlider::handle:horizontal { background:#9daec8;width:14px;margin:-5px 0;border-radius:7px; }
            QListWidget { background:#17191d; }
        """)
        self.view = ImageView()
        self.view.spot_callback = self._heal_at
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self.view, 1)
        self.setCentralWidget(central)

        toolbar = QToolBar("Основные действия")
        self.addToolBar(toolbar)
        for label, callback in (
            ("Открыть", self.open_image), ("Пакетная обработка", self.batch_export),
            ("Экспорт", self.export_image), ("Вписать", self.view.fit_to_window),
            ("До / После", self.toggle_compare), ("Отменить", self.undo),
            ("Повторить", self.redo)
        ):
            action = QAction(label, self)
            action.triggered.connect(callback)
            toolbar.addAction(action)

        self.spot_action = QAction("Удаление прыщей", self)
        self.spot_action.setCheckable(True)
        self.spot_action.toggled.connect(self._set_spot_mode)
        toolbar.addAction(self.spot_action)

        dock = QDockWidget("Ретушь", self)
        panel = QWidget()
        controls = QVBoxLayout(panel)
        controls.addWidget(QLabel("Естественное сглаживание"))
        self.smooth = self._slider(controls, 28)
        controls.addWidget(QLabel("Выравнивание тона"))
        self.tone = self._slider(controls, 12)
        controls.addWidget(QLabel("Сохранение текстуры"))
        self.texture = self._slider(controls, 82)
        controls.addWidget(QLabel("Размер кисти удаления дефектов"))
        self.brush_size = self._slider(controls, 12)
        self.brush_size.setRange(2, 80)
        self.brush_label = QLabel("Радиус: 12 px")
        controls.addWidget(self.brush_label)
        self.brush_size.valueChanged.connect(
            lambda value: self.brush_label.setText(f"Радиус: {value} px")
        )
        apply_btn = QPushButton("Применить ретушь")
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
        self.filmstrip.setViewMode(QListWidget.ViewMode.IconMode)
        self.filmstrip.setWrapping(False)
        self.filmstrip.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.filmstrip.setMovement(QListWidget.Movement.Static)
        self.filmstrip.setIconSize(QSize(104, 76))
        self.filmstrip.setGridSize(QSize(128, 112))
        self.filmstrip.setSpacing(6)
        self.filmstrip.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.filmstrip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.filmstrip.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.filmstrip.itemClicked.connect(self._select_film_item)
        self.filmstrip.itemDoubleClicked.connect(
            lambda item: self.load_path(item.data(Qt.ItemDataRole.UserRole))
        )
        film.setWidget(self.filmstrip)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, film)
        film.setMinimumHeight(145)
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

    def _add_thumbnail(self, path: str, image: np.ndarray):
        for index in range(self.filmstrip.count()):
            existing = self.filmstrip.item(index)
            if existing.data(Qt.ItemDataRole.UserRole) == path:
                self.filmstrip.setCurrentItem(existing)
                return
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        thumb = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(thumb).scaled(
            104, 76, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        item = QListWidgetItem(QIcon(pixmap), Path(path).name)
        item.setToolTip(path)
        item.setData(Qt.ItemDataRole.UserRole, path)
        self.filmstrip.addItem(item)
        self.filmstrip.setCurrentItem(item)

    def load_path(self, path):
        if not path:
            return
        try:
            image = read_color_image(path)
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(self, "FaceRun", f"Не удалось прочитать файл:\\n{path}\\n\\nПричина: {exc}")
            return
        if image is None:
            QMessageBox.warning(self, "FaceRun", f"Не удалось декодировать изображение:\\n{path}")
            return
        self.current_path = Path(path)
        self.original = image
        self.result = image.copy()
        self._history.clear()
        self._redo_history.clear()
        self._showing_original = False
        self.view.set_image(image, fit=True)
        self._add_thumbnail(str(path), image)
        self.statusBar().showMessage(f"{image.shape[1]} × {image.shape[0]} px — колесо мыши: масштаб")

    def _select_film_item(self, item):
        path = item.data(Qt.ItemDataRole.UserRole)
        if path and (self.current_path is None or str(self.current_path) != path):
            self.load_path(path)

    def _set_spot_mode(self, enabled: bool):
        self.view.spot_mode = enabled
        self.view.setDragMode(
            QGraphicsView.DragMode.NoDrag if enabled
            else QGraphicsView.DragMode.ScrollHandDrag
        )
        if enabled:
            self.statusBar().showMessage("Кисть активна: щёлкните по прыщу или небольшому дефекту. Повторный щелчок — следующий дефект.")
        else:
            self.statusBar().showMessage("Режим удаления дефектов выключен")

    def _heal_at(self, x: int, y: int):
        if self.result is None:
            return
        try:
            self._history.append(self.result.copy())
            self._redo_history.clear()
            self.result = remove_spot(self.result, x, y, self.brush_size.value())
            self._showing_original = False
            self.view.set_image(self.result, fit=False)
            self.statusBar().showMessage(f"Дефект обработан в точке ({x}, {y}). Ctrl+Z — отменить.")
        except Exception as exc:
            if self._history:
                self._history.pop()
            QMessageBox.critical(self, "Удаление дефекта", str(exc))

    def apply_retouch(self):
        if self.original is None:
            self.statusBar().showMessage("Сначала откройте фотографию")
            return
        self.statusBar().showMessage("Обработка…")
        worker = RetouchWorker(self.result.copy(), self._settings())
        worker.signals.finished.connect(self._on_result)
        worker.signals.error.connect(lambda msg: QMessageBox.critical(self, "Ошибка обработки", msg))
        self._workers.append(worker)
        worker.signals.finished.connect(lambda _image, w=worker: self._discard_worker(w))
        worker.signals.error.connect(lambda _msg, w=worker: self._discard_worker(w))
        self.pool.start(worker)

    def _discard_worker(self, worker):
        if worker in self._workers:
            self._workers.remove(worker)

    def _on_result(self, image):
        if self.result is not None:
            self._history.append(self.result.copy())
        self._redo_history.clear()
        self.result = image
        self._showing_original = False
        self.view.set_image(image, fit=False)
        self.statusBar().showMessage("Готово — оригинал не изменён")

    def toggle_compare(self):
        if self.original is None or self.result is None:
            return
        self._showing_original = not self._showing_original
        self.view.set_image(self.original if self._showing_original else self.result, fit=False)

    def undo(self):
        if self._history and self.result is not None:
            self._redo_history.append(self.result.copy())
            self.result = self._history.pop()
            self._showing_original = False
            self.view.set_image(self.result, fit=False)
            self.statusBar().showMessage("Последнее изменение отменено")

    def redo(self):
        if self._redo_history and self.result is not None:
            self._history.append(self.result.copy())
            self.result = self._redo_history.pop()
            self._showing_original = False
            self.view.set_image(self.result, fit=False)
            self.statusBar().showMessage("Изменение восстановлено")

    def reset(self):
        if self.original is not None:
            if self.result is not None:
                self._history.append(self.result.copy())
                self._redo_history.clear()
            self.result = self.original.copy()
            self._showing_original = False
            self.view.set_image(self.original, fit=False)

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
        worker.signals.error.connect(lambda msg: QMessageBox.critical(self, "Ошибка пакетной обработки", msg))
        self._workers.append(worker)
        worker.signals.finished.connect(lambda _value, w=worker: self._discard_worker(w))
        worker.signals.error.connect(lambda _value, w=worker: self._discard_worker(w))
        self.pool.start(worker)

    def _on_batch_done(self, written):
        QMessageBox.information(self, "FaceRun", f"Пакетная обработка завершена. Сохранено файлов: {len(written)}.")
        self.statusBar().showMessage(f"Пакетный экспорт завершён: {len(written)} файлов")

    def export_image(self):
        if self.result is None:
            self.statusBar().showMessage("Сначала откройте фотографию")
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
        try:
            ok, encoded = cv2.imencode(suffix if suffix in (".jpg", ".jpeg", ".png", ".tif", ".tiff") else ".png", self.result, params)
            if not ok:
                raise OSError("OpenCV не смог закодировать изображение")
            encoded.tofile(path)
            self.statusBar().showMessage(f"Экспортировано: {path}")
        except (OSError, cv2.error) as exc:
            QMessageBox.warning(self, "FaceRun", f"Не удалось сохранить файл: {exc}")
