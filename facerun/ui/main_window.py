from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThreadPool, QSize, QTimer, QPoint
from PySide6.QtGui import (
    QAction, QImage, QPixmap, QIcon, QCursor, QPainter, QPen, QColor,
    QKeySequence
)
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QLabel, QFileDialog, QVBoxLayout, QSlider,
    QPushButton, QDockWidget, QListWidget, QListWidgetItem, QMessageBox,
    QToolBar, QStatusBar, QGraphicsView, QGraphicsScene,
    QGraphicsPixmapItem, QAbstractItemView
)

from facerun.core.retouch import RetouchSettings, remove_spot, build_skin_mask, build_feature_protection_mask
from facerun.core.image_io import read_color_image
from facerun.core.landmarks import MediaPipeLandmarks
from facerun.workers import RetouchWorker, BatchWorker, RetouchFormerWorker


class ImageView(QGraphicsView):
    """Image canvas with zoom, spot cursor and spacebar panning."""

    def __init__(self):
        super().__init__()
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self._mask_item = QGraphicsPixmapItem()
        self._mask_item.setZValue(2)
        self._mask_item.setOpacity(0.42)
        self._scene.addItem(self._mask_item)
        self._has_image = False
        self._fit_mode = True
        self.spot_mode = False
        self.pan_mode = False
        self.brush_radius = 12
        self.spot_callback = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(500, 400)
        self.setBackgroundBrush(QColor("#17191d"))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._mask_item.hide()

    def set_image(self, bgr: np.ndarray, fit: bool = False):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._item.setPixmap(QPixmap.fromImage(qimg))
        self._scene.setSceneRect(0, 0, w, h)
        self._has_image = True
        if fit:
            self.fit_to_window()

    def set_mask(self, mask: np.ndarray | None):
        if mask is None:
            self._mask_item.hide()
            return
        h, w = mask.shape[:2]
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 0] = 255
        rgba[:, :, 1] = 65
        rgba[:, :, 3] = (mask.astype(np.float32) * 0.62).astype(np.uint8)
        qimg = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        self._mask_item.setPixmap(QPixmap.fromImage(qimg))
        self._mask_item.setPos(self._item.pos())
        self._mask_item.show()

    def fit_to_window(self):
        if self._has_image:
            self._fit_mode = True
            self.resetTransform()
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def set_spot_mode(self, enabled: bool):
        self.spot_mode = enabled
        self._update_cursor()

    def set_pan_mode(self, enabled: bool):
        self.pan_mode = enabled
        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag if enabled or not self.spot_mode
            else QGraphicsView.DragMode.NoDrag
        )
        self._update_cursor()

    def set_brush_radius(self, radius: int):
        self.brush_radius = int(radius)
        self._update_cursor()

    def _update_cursor(self):
        if not self.spot_mode or self.pan_mode:
            self.viewport().unsetCursor()
            return
        scale = max(0.25, self.transform().m11())
        radius = max(3, min(90, int(self.brush_radius * scale)))
        size = radius * 2 + 10
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#ffcf40"), 2))
        center = QPoint(radius + 5, radius + 5)
        painter.drawEllipse(center, radius, radius)
        painter.end()
        self.viewport().setCursor(QCursor(pix, center.x(), center.y()))

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if self.spot_mode and not self.pan_mode:
            if delta:
                step = 2 if delta > 0 else -2
                self.set_brush_radius(max(2, min(100, self.brush_radius + step)))
                event.accept()
                return
        if not self._has_image or not delta:
            event.ignore()
            return
        factor = 1.20 if delta > 0 else 1.0 / 1.20
        target = self.transform().m11() * factor
        if 0.05 <= target <= 12.0:
            self._fit_mode = False
            self.scale(factor, factor)
            self._update_cursor()
        event.accept()

    def mousePressEvent(self, event):
        self.setFocus()
        if self.spot_mode and not self.pan_mode and event.button() == Qt.MouseButton.LeftButton and self._has_image:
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

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.set_pan_mode(True)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.set_pan_mode(False)
            event.accept()
            return
        super().keyReleaseEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FaceRun — Portrait Studio")
        self.resize(1440, 900)
        self.pool = QThreadPool.globalInstance()
        self.original = None
        self.result = None
        self._retouch_base = None
        self.current_path = None
        self._history: list[np.ndarray] = []
        self._redo_history: list[np.ndarray] = []
        self._showing_original = False
        self._workers = []
        self._request_id = 0
        self._pending_before = None
        self._mask_enabled = False
        self._landmarker = None
        self._feature_protection = None
        self._protect_features_enabled = False
        self._retouchformer_engine = None
        self._retouchformer_source = None
        self._retouchformer_checkpoint = None
        self._retouch_timer = QTimer(self)
        self._retouch_timer.setSingleShot(True)
        self._retouch_timer.setInterval(220)
        self._retouch_timer.timeout.connect(self._start_auto_retouch)
        self._build_ui()

    def _build_ui(self):
        self.setStyleSheet("""
            QMainWindow,QWidget { background:#202329;color:#e8eaf0;font-size:13px; }
            QDockWidget::title { background:#292e36;padding:6px; }
            QPushButton { background:#343b47;border:1px solid #485160;border-radius:6px;padding:7px; }
            QPushButton:hover { background:#414b5a; }
            QPushButton:checked, QToolButton:checked { background:#526b91;border:1px solid #a9c7f5;color:#ffffff; }
            QToolButton { background:#303640;border:1px solid transparent;border-radius:4px;padding:5px 7px; }
            QToolButton:hover { background:#414b5a; }
            QSlider::groove:horizontal { height:5px;background:#454c57; }
            QSlider::handle:horizontal { background:#9daec8;width:14px;margin:-5px 0;border-radius:7px; }
            QListWidget { background:#17191d;border:0;padding:2px; }
            QListWidget::item { padding:1px; margin:0px; }
            QListWidget::item:selected { background:#3d506c;border:1px solid #8eafd9; }
        """)
        self.view = ImageView()
        self.view.spot_callback = self._heal_at
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.view, 1)
        self.setCentralWidget(central)

        toolbar = QToolBar("Основные действия")
        self.addToolBar(toolbar)
        for label, callback, shortcut in (
            ("Открыть", self.open_image, QKeySequence.StandardKey.Open),
            ("Пакетная обработка", self.batch_export, None),
            ("Экспорт", self.export_image, QKeySequence.StandardKey.Save),
            ("Вписать", self.view.fit_to_window, None),
            ("До / После", self.toggle_compare, None),
            ("Отменить", self.undo, QKeySequence.StandardKey.Undo),
            ("Повторить", self.redo, QKeySequence.StandardKey.Redo),
        ):
            action = QAction(label, self)
            action.triggered.connect(callback)
            if shortcut is not None:
                action.setShortcut(QKeySequence(shortcut))
                action.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
            toolbar.addAction(action)

        self.spot_action = QAction("Удаление прыщей", self)
        self.spot_action.setCheckable(True)
        self.spot_action.toggled.connect(self._set_spot_mode)
        toolbar.addAction(self.spot_action)
        self.mask_action = QAction("Маска", self)
        self.mask_action.setCheckable(True)
        self.mask_action.toggled.connect(self._toggle_mask)
        toolbar.addAction(self.mask_action)
        model_action = QAction("Загрузить модель лица", self)
        model_action.triggered.connect(self._load_landmark_model)
        toolbar.addAction(model_action)
        self.protect_action = QAction("Защита глаз/губ", self)
        self.protect_action.setCheckable(True)
        self.protect_action.toggled.connect(self._toggle_feature_protection)
        toolbar.addAction(self.protect_action)

        dock = QDockWidget("Ретушь", self)
        dock.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea)
        panel = QWidget()
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(10, 8, 10, 8)
        controls.setSpacing(6)
        controls.addWidget(QLabel("Естественное сглаживание"))
        self.smooth = self._slider(controls, 28)
        controls.addWidget(QLabel("Выравнивание тона"))
        self.tone = self._slider(controls, 12)
        controls.addWidget(QLabel("Сохранение текстуры"))
        self.texture = self._slider(controls, 82)
        for slider in (self.smooth, self.tone, self.texture):
            slider.valueChanged.connect(self._schedule_retouch)
        controls.addWidget(QLabel("Интенсивность AI-ретуши"))
        self.ai_strength = self._slider(controls, 70)
        ai_button = QPushButton("AI-ретушь RetouchFormer")
        ai_button.clicked.connect(self._run_retouchformer)
        controls.addWidget(ai_button)
        reset_btn = QPushButton("Сбросить")
        reset_btn.clicked.connect(self.reset)
        controls.addWidget(reset_btn)
        controls.addStretch(1)
        dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

        film = QDockWidget("Фотолента", self)
        film.setFeatures(QDockWidget.DockWidgetFeature.NoDockWidgetFeatures)
        film.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self.filmstrip = QListWidget()
        self.filmstrip.setViewMode(QListWidget.ViewMode.IconMode)
        self.filmstrip.setFlow(QListWidget.Flow.LeftToRight)
        self.filmstrip.setWrapping(False)
        self.filmstrip.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.filmstrip.setMovement(QListWidget.Movement.Static)
        self.filmstrip.setIconSize(QSize(116, 82))
        self.filmstrip.setGridSize(QSize(122, 102))
        self.filmstrip.setSpacing(1)
        self.filmstrip.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.filmstrip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.filmstrip.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.filmstrip.itemClicked.connect(self._select_film_item)
        film.setWidget(self.filmstrip)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, film)
        film.setMinimumHeight(112)
        film.setMaximumHeight(132)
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
            116, 82, Qt.AspectRatioMode.KeepAspectRatio,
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
        self._retouch_timer.stop()
        self.current_path = Path(path)
        self.original = image
        self.result = image.copy()
        self._retouch_base = image.copy()
        self._feature_protection = None
        if self._landmarker is not None:
            try:
                faces = self._landmarker.detect(image)
                if faces:
                    self._feature_protection = build_feature_protection_mask(image.shape, faces[0])
                self.statusBar().showMessage(
                    "Модель лица: черты найдены" if faces else "Модель лица: лицо не найдено"
                )
            except Exception as exc:
                QMessageBox.warning(self, "Модель лица", f"Не удалось определить черты лица: {exc}")
        self._history.clear()
        self._redo_history.clear()
        self._pending_before = None
        self._request_id += 1
        self._showing_original = False
        self.view.set_image(image, fit=True)
        self._add_thumbnail(str(path), image)
        if self._mask_enabled:
            self._refresh_mask()
        self.statusBar().showMessage(f"{image.shape[1]} × {image.shape[0]} px — колесо: масштаб")
        if self._protect_features_enabled:
            self._schedule_retouch()

    def _select_film_item(self, item):
        path = item.data(Qt.ItemDataRole.UserRole)
        if path and (self.current_path is None or str(self.current_path) != path):
            self.load_path(path)

    def _set_spot_mode(self, enabled: bool):
        self.view.set_spot_mode(enabled)
        self.view.set_pan_mode(False)
        if enabled:
            self.statusBar().showMessage("Кисть удаления активна: щелчок по дефекту; колесо — размер; пробел + мышь — перемещение")
        else:
            self.statusBar().showMessage("Режим удаления дефектов выключен")

    def _heal_at(self, x: int, y: int):
        if self.result is None:
            return
        try:
            self._retouch_timer.stop()
            self._request_id += 1
            self._history.append(self.result.copy())
            self._redo_history.clear()
            self.result = remove_spot(self.result, x, y, self.view.brush_radius)
            self._retouch_base = self.result.copy()
            self._pending_before = None
            self._showing_original = False
            self.view.set_image(self.result, fit=False)
            if self._mask_enabled:
                self._refresh_mask()
            self.statusBar().showMessage(f"Дефект обработан ({x}, {y}). Ctrl+Z — отменить.")
        except Exception as exc:
            QMessageBox.critical(self, "Удаление дефекта", str(exc))

    def _schedule_retouch(self, *_):
        if self.result is None:
            return
        if self._pending_before is None:
            self._pending_before = self.result.copy()
        self._retouch_timer.start()

    def _start_auto_retouch(self):
        if self._retouch_base is None:
            return
        self._request_id += 1
        request_id = self._request_id
        worker = RetouchWorker(
            self._retouch_base.copy(), self._settings(),
            self._feature_protection if self._protect_features_enabled else None
        )
        worker.signals.finished.connect(
            lambda image, rid=request_id: self._on_auto_result(image, rid)
        )
        worker.signals.error.connect(
            lambda message, rid=request_id: self._on_auto_error(message, rid)
        )
        self._workers.append(worker)
        worker.signals.finished.connect(lambda _image, w=worker: self._discard_worker(w))
        worker.signals.error.connect(lambda _message, w=worker: self._discard_worker(w))
        self.pool.start(worker)
        self.statusBar().showMessage("Автоматическая ретушь…")

    def _on_auto_result(self, image, request_id):
        if request_id != self._request_id:
            return
        if self._pending_before is not None:
            self._history.append(self._pending_before)
            self._pending_before = None
            self._redo_history.clear()
        self.result = image
        self._showing_original = False
        self.view.set_image(image, fit=False)
        if self._mask_enabled:
            self._refresh_mask()
        self.statusBar().showMessage("Ретушь обновлена автоматически")

    def _on_auto_error(self, message, request_id):
        if request_id == self._request_id:
            self._pending_before = None
            QMessageBox.critical(self, "Ошибка обработки", message)

    def _discard_worker(self, worker):
        if worker in self._workers:
            self._workers.remove(worker)

    def _run_retouchformer(self):
        if self.result is None:
            self.statusBar().showMessage("Сначала откройте фотографию")
            return
        if self._retouchformer_source is None:
            source = QFileDialog.getExistingDirectory(
                self, "Выберите папку исходников RetouchFormer_AAAI_24"
            )
            if not source:
                return
            checkpoint, _ = QFileDialog.getOpenFileName(
                self, "Выберите веса RetouchFormer (gen_best.pth)", "",
                "PyTorch checkpoint (*.pth *.pt)"
            )
            if not checkpoint:
                return
            self._retouchformer_source = source
            self._retouchformer_checkpoint = checkpoint
        self._retouch_timer.stop()
        self._request_id += 1
        request_id = self._request_id
        worker = RetouchFormerWorker(
            self.result.copy(), self._retouchformer_source,
            self._retouchformer_checkpoint, self.ai_strength.value() / 100,
            engine=self._retouchformer_engine
        )
        worker.signals.finished.connect(
            lambda payload, rid=request_id: self._on_retouchformer_result(payload, rid)
        )
        worker.signals.error.connect(
            lambda message, rid=request_id: self._on_retouchformer_error(message, rid)
        )
        self._workers.append(worker)
        worker.signals.finished.connect(lambda _payload, w=worker: self._discard_worker(w))
        worker.signals.error.connect(lambda _message, w=worker: self._discard_worker(w))
        self.pool.start(worker)
        self.statusBar().showMessage(
            "Загрузка RetouchFormer и обработка… Первый запуск может занять несколько минут."
        )

    def _on_retouchformer_result(self, payload, request_id):
        image, engine = payload
        self._retouchformer_engine = engine
        if request_id != self._request_id:
            return
        if self.result is not None:
            self._history.append(self.result.copy())
        self._redo_history.clear()
        self.result = image
        self._retouch_base = image.copy()
        self._pending_before = None
        self._showing_original = False
        self.view.set_image(image, fit=False)
        if self._mask_enabled:
            self._refresh_mask()
        self.statusBar().showMessage(
            "RetouchFormer завершил обработку. Ctrl+Z — отменить."
        )

    def _on_retouchformer_error(self, message, request_id):
        if request_id == self._request_id:
            QMessageBox.critical(
                self, "Ошибка RetouchFormer",
                f"Не удалось выполнить AI-ретушь. Проверьте PyTorch, исходники модели и файл весов.\\n\\n{message}"
            )

    def _load_landmark_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выберите модель MediaPipe Face Landmarker", "",
            "MediaPipe task model (*.task)"
        )
        if not path:
            return
        try:
            new_landmarker = MediaPipeLandmarks(path)
            old_landmarker = self._landmarker
            self._landmarker = new_landmarker
            if old_landmarker is not None:
                old_landmarker.close()
            self._feature_protection = None
            if self.original is not None:
                faces = self._landmarker.detect(self.original)
                if faces:
                    self._feature_protection = build_feature_protection_mask(
                        self.original.shape, faces[0]
                    )
            self.statusBar().showMessage(
                "Модель лица загружена" if self._feature_protection is not None
                else "Модель загружена; лицо на текущем фото не найдено"
            )
        except Exception as exc:
            QMessageBox.warning(self, "Модель лица", str(exc))

    def _toggle_feature_protection(self, enabled):
        self._protect_features_enabled = enabled
        if enabled and self._landmarker is None:
            self.protect_action.blockSignals(True)
            self.protect_action.setChecked(False)
            self.protect_action.blockSignals(False)
            self._protect_features_enabled = False
            QMessageBox.information(
                self, "Защита черт лица",
                "Сначала загрузите файл модели MediaPipe Face Landmarker (.task)."
            )
            return
        if enabled and self.original is not None and self._feature_protection is None:
            try:
                faces = self._landmarker.detect(self.original)
                if faces:
                    self._feature_protection = build_feature_protection_mask(
                        self.original.shape, faces[0]
                    )
            except Exception as exc:
                QMessageBox.warning(self, "Защита черт лица", str(exc))
                self.protect_action.setChecked(False)
                self._protect_features_enabled = False
                return
        if enabled and self._feature_protection is None:
            self.statusBar().showMessage("Лицо не найдено: защита черт лица не активирована")
            self.protect_action.setChecked(False)
            self._protect_features_enabled = False
            return
        self._schedule_retouch()
        self.statusBar().showMessage(
            "Защита глаз, бровей и губ включена" if enabled
            else "Защита черт лица выключена"
        )

    def _toggle_mask(self, enabled):
        self._mask_enabled = enabled
        if enabled and self.result is not None:
            self._refresh_mask()
            self.statusBar().showMessage("Маска кожи: красным показана область воздействия ретуши")
        else:
            self.view.set_mask(None)
            self.statusBar().showMessage("Отображение маски выключено")

    def _refresh_mask(self):
        if self.result is not None:
            self.view.set_mask(build_skin_mask(self.result))

    def toggle_compare(self):
        if self.original is None or self.result is None:
            return
        self._showing_original = not self._showing_original
        self.view.set_image(self.original if self._showing_original else self.result, fit=False)
        if self._mask_enabled and not self._showing_original:
            self._refresh_mask()
        else:
            self.view.set_mask(None)

    def undo(self):
        self._retouch_timer.stop()
        self._request_id += 1
        if self._pending_before is not None:
            self.result = self._pending_before
            self._pending_before = None
        elif self._history and self.result is not None:
            self._redo_history.append(self.result.copy())
            self.result = self._history.pop()
        else:
            return
        self._retouch_base = self.result.copy()
        self._showing_original = False
        self.view.set_image(self.result, fit=False)
        if self._mask_enabled:
            self._refresh_mask()
        self.statusBar().showMessage("Последнее изменение отменено")

    def redo(self):
        self._retouch_timer.stop()
        self._request_id += 1
        if self._redo_history and self.result is not None:
            self._history.append(self.result.copy())
            self.result = self._redo_history.pop()
            self._retouch_base = self.result.copy()
            self._showing_original = False
            self.view.set_image(self.result, fit=False)
            if self._mask_enabled:
                self._refresh_mask()
            self.statusBar().showMessage("Изменение восстановлено")

    def reset(self):
        if self.original is not None:
            self._retouch_timer.stop()
            self._request_id += 1
            if self.result is not None:
                self._history.append(self.result.copy())
                self._redo_history.clear()
            self.result = self.original.copy()
            self._retouch_base = self.original.copy()
            self._pending_before = None
            self._showing_original = False
            self.view.set_image(self.original, fit=False)
            if self._mask_enabled:
                self._refresh_mask()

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
        worker = BatchWorker(paths, output_dir, self._settings())
        worker.signals.finished.connect(self._on_batch_done)
        worker.signals.error.connect(lambda msg: QMessageBox.critical(self, "Ошибка пакетной обработки", msg))
        self._workers.append(worker)
        worker.signals.finished.connect(lambda _value, w=worker: self._discard_worker(w))
        worker.signals.error.connect(lambda _value, w=worker: self._discard_worker(w))
        self.pool.start(worker)
        self.statusBar().showMessage(f"Пакетная обработка: {len(paths)} файлов…")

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

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.view.set_pan_mode(True)
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Undo):
            self.undo()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Redo):
            self.redo()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.view.set_pan_mode(False)
            event.accept()
            return
        super().keyReleaseEvent(event)
