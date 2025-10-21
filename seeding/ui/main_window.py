"""Основное окно приложения."""

import logging
import os
from pathlib import Path

import cv2
import numpy as np
from PyQt5.QtCore import QPoint, Qt, QThread, pyqtSignal, QRectF
from PyQt5.QtGui import QIcon, QImage, QPixmap, QTransform

from PyQt5.QtWidgets import (
    QAction,
    QFileDialog,
    QGroupBox,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QMainWindow,
    QScrollArea,
    QSplitter,
    QStyle,
    QToolBar,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)
from seeding.application.services.pipeline import SeedlingPipeline
from seeding.config import ROTATE_K
from seeding.domain import ObjectImage, OriginalImage
from .tree_widget import LayerTreeWidget
from .bbox_item import BBoxItem

logger = logging.getLogger(__name__)

class DraggableScrollArea(QScrollArea):
    """
    ScrollArea c возможностью перетаскивания средней кнопкой мыши.
    """

    def __init__(self, parent=None):
        """Конструктор виджета с поддержкой перетаскивания."""
        super().__init__(parent)
        self._drag_active = False
        self._drag_start_pos = QPoint()
        self._scroll_start_pos = QPoint()

    def mousePressEvent(self, event):
        """Начинает перетаскивание при нажатии средней кнопкой мыши."""
        if event.button() == Qt.MiddleButton:
            self._drag_active = True
            self.setCursor(Qt.ClosedHandCursor)
            self._drag_start_pos = event.pos()
            self._scroll_start_pos = QPoint(
                self.horizontalScrollBar().value(), self.verticalScrollBar().value()
            )
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """Перемещает содержимое при активном перетаскивании."""
        if self._drag_active:
            delta = event.pos() - self._drag_start_pos
            self.horizontalScrollBar().setValue(self._scroll_start_pos.x() - delta.x())
            self.verticalScrollBar().setValue(self._scroll_start_pos.y() - delta.y())
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """Завершает перетаскивание."""
        if event.button() == Qt.MiddleButton:
            self._drag_active = False
            self.setCursor(Qt.ArrowCursor)
        else:
            super().mouseReleaseEvent(event)


class DetectionWorker(QThread):
    """Фоновый поток для выполнения детекции."""

    result_ready = pyqtSignal(int, object)

    def __init__(self, index: int, pipeline: SeedlingPipeline, storage: OriginalImage):
        super().__init__()
        self.index = index
        self.pipeline = pipeline
        self.storage = storage

    def run(self) -> None:  # pragma: no cover - поток
        self.pipeline.detect_seedlings(self.storage, index=self.index)
        objects: list[ObjectImage] = []
        if (
            self.storage.class_object_image
            and len(self.storage.class_object_image) > self.index
        ):
            objects = self.storage.class_object_image[self.index]
        self.result_ready.emit(self.index, objects)


class ImageEditor(QMainWindow):
    """
    Главное окно приложения для работы с изображениями и PDF.

    Позволяет загружать файлы, управлять слоями и искать сеянцы при помощи YOLOv8.
    """

    def __init__(self, weights_path: str):
        """Инициализирует окно и загружает модель.

        Args:
            weights_path: Путь к файлу весов YOLOv8.
        """
        super().__init__()
        self.setWindowTitle("Современный UI для работы с изображениями")
        self.setGeometry(100, 100, 1200, 800)
        self.zoom_factor = 1.0
        self.image_storage = OriginalImage()
        self.weights_path = weights_path
        self.pipeline = SeedlingPipeline(detector_weights=Path(weights_path))
        try:
            self.pipeline.ensure_detector_ready()
        except Exception as exc:  # pragma: no cover - инициализация модели
            logger.error("Не удалось загрузить модель детекции: %s", exc)

        self.init_ui()

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress_bar)

    def init_ui(self):
        """Создаёт все основные виджеты интерфейса."""
        self.create_menu()
        self.create_toolbars()
        self.create_central_widget()
        self.create_right_panel()

    def create_menu(self):
        """Создаёт меню приложения с пунктом открытия файла."""
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("Файл")
        open_action = QAction("Открыть файл", self)
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

    def _update_action_states(self) -> None:
        """Включает или отключает действия, зависящие от наличия изображения."""
        has_image = bool(self.image_storage.images)
        for action in (
            self.rotate_action,
            self.seedlings_action,
            self.find_all_seedlings_action,
            self.classify_action,
            self.report_action,
            self.save_action,
        ):
            action.setEnabled(has_image)

    def create_toolbars(self):
        """Создаёт боковую панель инструментов."""
        toolbar = QToolBar("Toolbar", self)
        toolbar.setOrientation(Qt.Vertical)
        toolbar.setMovable(False)
        toolbar.setFixedWidth(150)

        toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.addToolBar(Qt.LeftToolBarArea, toolbar)

        style = self.style()

        self.mask_action = QAction(
            style.standardIcon(QStyle.SP_FileDialogNewFolder), "Создать маску", self
        )
        self.mask_action.triggered.connect(self.create_mask)
        toolbar.addAction(self.mask_action)

        self.seedlings_action = QAction(
            style.standardIcon(QStyle.SP_MediaPlay), "Найти сеянцы", self
        )
        self.seedlings_action.triggered.connect(self.find_seedlings)
        toolbar.addAction(self.seedlings_action)

        self.find_all_seedlings_action = QAction(
            style.standardIcon(QStyle.SP_DialogYesButton), "Найти все сеянцы", self
        )
        self.find_all_seedlings_action.triggered.connect(self.find_all_seedlings)
        toolbar.addAction(self.find_all_seedlings_action)

        self.classify_action = QAction(
            style.standardIcon(QStyle.SP_FileDialogDetailedView), "Классификация", self
        )
        self.classify_action.triggered.connect(self.classify)
        toolbar.addAction(self.classify_action)

        self.rotate_action = QAction(
            style.standardIcon(QStyle.SP_BrowserReload), "Повернуть на 90°", self
        )
        self.rotate_action.triggered.connect(self.rotate_image)
        toolbar.addAction(self.rotate_action)

        toolbar.addSeparator()

        self.report_action = QAction(
            style.standardIcon(QStyle.SP_FileDialogContentsView), "Создать отчет", self
        )
        self.report_action.triggered.connect(self.create_report)
        toolbar.addAction(self.report_action)

        toolbar.addSeparator()

        self.zoom_in_action = QAction(
            style.standardIcon(QStyle.SP_ArrowUp), "Приблизить", self
        )
        self.zoom_in_action.triggered.connect(self.zoom_in)
        toolbar.addAction(self.zoom_in_action)

        self.zoom_out_action = QAction(
            style.standardIcon(QStyle.SP_ArrowDown), "Отдалить", self
        )
        self.zoom_out_action.triggered.connect(self.zoom_out)
        toolbar.addAction(self.zoom_out_action)

        self.fit_action = QAction(
            style.standardIcon(QStyle.SP_DesktopIcon), "Вписать", self
        )
        self.fit_action.triggered.connect(self.fit_to_window)
        toolbar.addAction(self.fit_action)

        toolbar.addSeparator()

        self.save_action = QAction(
            style.standardIcon(QStyle.SP_DialogSaveButton),
            "Сохранить изменения",
            self,
        )
        self.save_action.triggered.connect(self.save_changes)
        toolbar.addAction(self.save_action)

        self._update_action_states()

    def create_central_widget(self):
        """Создаёт центральную область отображения изображений."""
        self.scroll_area = DraggableScrollArea()
        self.scroll_area.setWidgetResizable(True)

        self.graphics_view = QGraphicsView()
        self.graphics_scene = QGraphicsScene(self)
        self.graphics_view.setScene(self.graphics_scene)
        self.image_item = QGraphicsPixmapItem()
        self.graphics_scene.addItem(self.image_item)
        self.rect_items = {}

        self.scroll_area.setWidget(self.graphics_view)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(self.scroll_area)
        self.setCentralWidget(self.splitter)

    def create_right_panel(self):
        """Создаёт правую панель с деревом слоёв."""
        self.right_panel = QGroupBox("Слои")
        self.right_panel.setMinimumWidth(200)
        layout = QVBoxLayout()
        self.tree_widget = LayerTreeWidget()

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(self.tree_widget)
        layout.addWidget(scroll_area)

        self.tree_widget.itemClicked.connect(self.on_tree_item_clicked)

        self.right_panel.setLayout(layout)
        self.splitter.addWidget(self.right_panel)
        self.splitter.setCollapsible(1, False)

    def on_tree_item_clicked(self, item, column):
        """Обрабатывает выбор элемента в дереве слоёв."""
        item_data = item.data(0, Qt.UserRole)
        if item_data:
            if item_data["type"] in ("original", "pdf"):
                idx = item_data["index"]
                self._active_image_index = idx
                self.display_image_with_boxes(idx)
            elif item_data["type"] == "seeding":
                parent_idx = item_data["parent_index"]
                seed_idx = item_data["index"]
                self._active_image_index = parent_idx
                self.display_seeding_with_boxes(parent_idx, seed_idx)
            elif item_data["type"] == "class":
                parent_idx = item_data["parent_index"]
                seed_idx = item_data["seeding_index"]
                class_idx = item_data["class_index"]
                self._active_image_index = parent_idx
                self.display_class_image(parent_idx, seed_idx, class_idx)
            else:
                return

    def open_image(self) -> None:
        """Открывает диалог выбора файла и загружает изображение или PDF."""
        self.image_storage = OriginalImage()
        self._update_action_states()
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Открыть изображение или PDF",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp);;PDF Files (*.pdf);;All Files (*)",
        )
        if file_name:
            try:
                self.image_storage = self.pipeline.load_source(file_name)
            except FileNotFoundError:
                logger.error("Ошибка при загрузке изображения: %s", file_name)
                return
            except Exception as exc:  # pragma: no cover - логирование
                logger.error("Не удалось открыть источник %s: %s", file_name, exc)
                return

            self.tree_widget.clear()
            if not self.image_storage.images:
                return

            first_image = self.image_storage.images[0]
            if isinstance(first_image, np.ndarray):
                self.display_image(first_image)
            self._active_image_index = 0

            is_pdf = file_name.lower().endswith(".pdf")
            for idx, image in enumerate(self.image_storage.images):
                if is_pdf:
                    name = f"Стр. {idx + 1}"
                    description = "Страница PDF"
                    image_type = "pdf"
                else:
                    name = "Оригинал" if idx == 0 else f"Изображение {idx + 1}"
                    description = "Исходное изображение"
                    image_type = "original"
                self.tree_widget.add_root_item(name, description, idx, image_type, image)

        self._update_action_states()

    def display_image(self, image: np.ndarray) -> None:
        """Отображает переданное изображение в центральной области."""
        if image is None or not isinstance(image, np.ndarray):
            return
        height, width = image.shape[:2]
        if height == 0 or width == 0:
            return

        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            bytes_per_line = 3 * width
            qformat = QImage.Format_RGB888
        elif len(image.shape) == 2:
            image_rgb = image
            bytes_per_line = width
            qformat = QImage.Format_Grayscale8
        else:
            return

        image_rgb = np.ascontiguousarray(image_rgb)
        q_image = QImage(image_rgb.data, width, height, bytes_per_line, qformat)
        self._original_image = image
        self._original_pixmap = QPixmap.fromImage(q_image)

        self.graphics_scene.clear()
        self.image_item = self.graphics_scene.addPixmap(self._original_pixmap)
        self.rect_items = {}

        scroll_size = self.scroll_area.viewport().size()
        ratio_w = scroll_size.width() / self._original_pixmap.width()
        ratio_h = scroll_size.height() / self._original_pixmap.height()
        self.min_fit_zoom = min(ratio_w, ratio_h, 1.0)
        self.zoom_factor = self.min_fit_zoom
        self.update_image_zoom()

    def zoom_in(self) -> None:
        """Увеличивает изображение."""
        self.zoom_factor *= 1.25
        self.update_image_zoom()

    def zoom_out(self) -> None:
        """Уменьшает изображение."""
        self.zoom_factor /= 1.25
        if self.zoom_factor < self.min_fit_zoom:
            self.zoom_factor = self.min_fit_zoom
        self.update_image_zoom()

    def fit_to_window(self) -> None:
        """Масштабирует изображение так, чтобы оно поместилось в окно."""
        self.zoom_factor = self.min_fit_zoom
        self.update_image_zoom()

    def update_image_zoom(self) -> None:
        """Применяет текущий масштаб к изображению."""
        if hasattr(self, "_original_pixmap"):
            transform = QTransform()
            transform.scale(self.zoom_factor, self.zoom_factor)
            self.graphics_view.setTransform(transform)
            self.graphics_scene.setSceneRect(
                0,
                0,
                self._original_pixmap.width(),
                self._original_pixmap.height(),
            )

    def rotate_image(self) -> None:
        """Поворачивает выбранное изображение или фрагмент на 90 градусов."""
        self._update_action_states()
        selected_item = self.tree_widget.currentItem()
        if selected_item is None:
            logger.warning("rotate_image: Нет выбранного элемента в дереве")
            return

        item_data = selected_item.data(0, Qt.UserRole)
        if not item_data:
            logger.warning("rotate_image: Нет данных для выбранного элемента")
            return

        if item_data["type"] in ("original", "pdf"):
            idx = item_data["index"]
            image = self.image_storage.images[idx]
            if image is None:
                logger.warning("rotate_image: Оригинал отсутствует")
                return
            rotated = np.rot90(image, k=ROTATE_K)
            self.image_storage.images[idx] = rotated
            logger.info("rotate_image: Изображение %s повернуто", idx)
            self.display_image(rotated)

        elif item_data["type"] == "seeding":
            parent_idx = item_data["parent_index"]
            seed_idx = item_data["index"]
            obj = self.image_storage.class_object_image[parent_idx][seed_idx]
            if not obj.image or obj.image[0] is None:
                logger.warning("rotate_image: Crop пустой")
                return
            crop = obj.image[0]
            rotated = np.rot90(crop, k=ROTATE_K)
            self.image_storage.class_object_image[parent_idx][seed_idx].image[
                0
            ] = rotated
            obj.rotation_k = (obj.rotation_k + ROTATE_K) % 4
            logger.info(
                "rotate_image: Crop %s (от оригинала %s) повернут",
                seed_idx,
                parent_idx,
            )
            self.display_image(rotated)
        else:
            logger.warning("rotate_image: Неизвестный тип данных")
            return

    def create_mask(self) -> None:
        """Создание маски (функциональность пока не реализована)."""
        logger.info("Создание маски — пока не реализовано")

    def _on_detection_start(self) -> None:
        """Показывает прогресс-бар при запуске фонового потока."""
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)

    def _on_detection_finished(self) -> None:
        """Скрывает прогресс-бар после завершения фонового потока."""
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)

    def _on_detection_result(self, index: int, objects) -> None:
        """Обрабатывает результаты детекции и обновляет дерево."""
        try:
            if (
                not self.image_storage.class_object_image
                or index >= len(self.image_storage.class_object_image)
            ):
                return
            self._populate_tree_for_index(index)
            self.display_image_with_boxes(index)
            logger.info("find_seedlings: завершено")
        except Exception as e:  # pragma: no cover - логирование
            logger.error("Ошибка во время обработки результатов: %s", e)

    def find_seedlings(self) -> None:
        """Запускает модель YOLOv8 для поиска сеянцев на текущем изображении.

        Результаты проходят через простую процедуру NMS. Каждая найденная
        область добавляется в хранилище `image_storage` и отображается в дереве
        слоёв. Если ширина вырезанного участка больше его высоты, изображение
        поворачивается на 90 градусов для вертикальной ориентации.
        """
        self._update_action_states()
        if self.image_storage.class_object_image is None:
            self.image_storage.class_object_image = [
                [] for _ in range(len(self.image_storage.images))
            ]

        logger.info("find_seedlings: start")
        current_index = getattr(self, "_active_image_index", 0)
        logger.debug("find_seedlings: current_index = %s", current_index)

        if not self.image_storage.images:
            logger.warning("find_seedlings: Нет изображений для обработки")
            return

        image = self.image_storage.images[current_index]
        if image is None:
            logger.warning("find_seedlings: Текущее изображение пустое")
            return

        self.worker = DetectionWorker(
            index=current_index,
            pipeline=self.pipeline,
            storage=self.image_storage,
        )
        self.worker.started.connect(self._on_detection_start)
        self.worker.result_ready.connect(self._on_detection_result)
        self.worker.finished.connect(self._on_detection_finished)
        self.worker.start()

    def find_all_seedlings(self) -> None:
        """Запускает поиск сеянцев на всех изображениях без падений.

        Ранее метод вызывал :meth:`find_seedlings`, который стартовал
        асинхронный `QThread` для каждой страницы. При последовательном
        обходе изображений это приводило к одновременному запуску множества
        потоков и приложению было сложно корректно обновлять прогресс‑бар,
        что могло завершаться крашем. Теперь детекция выполняется
        синхронно в основном потоке: результаты каждой страницы
        обрабатываются сразу после получения, а индикатор прогресса
        обновляется последовательно.
        """

        self._update_action_states()
        if not self.image_storage.images:
            logger.warning("find_all_seedlings: Нет изображений")
            return

        total = len(self.image_storage.images)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(0)

        for idx, _image in enumerate(self.image_storage.images):
            self._active_image_index = idx
            self.progress_bar.setValue(idx)

            self.pipeline.detect_seedlings(self.image_storage, index=idx)
            self._populate_tree_for_index(idx)
            self.display_image_with_boxes(idx)

            self.progress_bar.setValue(idx + 1)

        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        logger.info("find_all_seedlings: завершено")

    def _populate_tree_for_index(self, idx: int) -> None:
        parent_item = self.tree_widget.topLevelItem(idx)
        if parent_item is None:
            return
        for i in reversed(range(parent_item.childCount())):
            parent_item.takeChild(i)

        if (
            not self.image_storage.class_object_image
            or idx >= len(self.image_storage.class_object_image)
        ):
            return

        for obj_idx, obj in enumerate(self.image_storage.class_object_image[idx]):
            crop = obj.image[0] if obj.image else None
            seeding_item = self.tree_widget.add_child_item(
                parent_item,
                f"Seeding{obj_idx + 1}",
                f"Уверенность: {obj.confidence:.2f}",
                idx,
                obj_idx,
                "seeding",
                crop,
            )
            if obj.image_all_class:
                for cls_idx, cls_obj in enumerate(obj.image_all_class):
                    self.tree_widget.add_class_item(
                        seeding_item,
                        cls_obj.class_name,
                        f"Уверенность: {cls_obj.confidence:.2f}",
                        idx,
                        obj_idx,
                        cls_idx,
                    )

    def display_image_with_boxes(self, idx: int) -> None:
        """Отображает изображение с нанесёнными рамками объектов."""
        image = self.image_storage.images[idx].copy()
        self.display_image(image)
        if (
            self.image_storage.class_object_image
            and len(self.image_storage.class_object_image) > idx
        ):
            for obj_idx, obj in enumerate(self.image_storage.class_object_image[idx]):
                if obj.bbox:
                    x1, y1, x2, y2 = obj.bbox
                    rect = QRectF(x1, y1, x2 - x1, y2 - y1)
                    rect_item = BBoxItem(rect, obj)
                    rect_item.setEditable(True)
                    self.graphics_scene.addItem(rect_item)
                    self.rect_items[(idx, obj_idx)] = rect_item



    def display_seeding_with_boxes(self, parent_idx: int, seed_idx: int) -> None:
        """Отображает фрагмент сеянца с его классификационными рамками."""
        if (
            not self.image_storage.class_object_image
            or parent_idx >= len(self.image_storage.class_object_image)
            or seed_idx >= len(self.image_storage.class_object_image[parent_idx])
        ):
            return

        obj = self.image_storage.class_object_image[parent_idx][seed_idx]
        if not obj.image:
            return

        crop_img = obj.image[0].copy()
        self.display_image(crop_img)

        if obj.image_all_class:
            for cls_idx, cls_obj in enumerate(obj.image_all_class):
                if cls_obj.bbox:
                    lx1, ly1, lx2, ly2 = cls_obj.bbox
                    rect = QRectF(lx1, ly1, lx2 - lx1, ly2 - ly1)
                    rect_item = BBoxItem(rect, cls_obj, color=Qt.red)
                    rect_item.setEditable(True)
                    self.graphics_scene.addItem(rect_item)
                    self.rect_items[(parent_idx, seed_idx, cls_idx)] = rect_item

    def display_class_image(
        self, parent_idx: int, seed_idx: int, class_idx: int
    ) -> None:
        """Отображает вырез конкретного класса внутри сеянца."""
        if (
            not self.image_storage.class_object_image
            or parent_idx >= len(self.image_storage.class_object_image)
            or seed_idx >= len(self.image_storage.class_object_image[parent_idx])
        ):
            return

        obj = self.image_storage.class_object_image[parent_idx][seed_idx]
        if not obj.image_all_class or class_idx >= len(obj.image_all_class):
            return

        cls_obj = obj.image_all_class[class_idx]
        if cls_obj.image is None:
            return

        self.display_image(cls_obj.image)

    def save_changes(self) -> None:
        """Пересохраняет фрагменты после изменения рамок."""
        if not self.image_storage.images or not self.image_storage.class_object_image:
            return
        self.pipeline.refresh_crops(self.image_storage)
        for idx in range(len(self.image_storage.class_object_image)):
            self._populate_tree_for_index(idx)
        logger.info("save_changes: обновлённые координаты сохранены")

    def classify(self) -> None:
        """Определяет для каждого сеянца классы flower (цветок), root (корень) и stem (стебель)."""
        self._update_action_states()

        if not self.image_storage.class_object_image:
            logger.warning("classify: Нет объектов для классификации")
            return

        try:
            self.pipeline.classify_seedlings(self.image_storage)
        except ValueError as exc:  # pragma: no cover - логирование
            logger.error("classify: %s", exc)
            return
        for idx in range(len(self.image_storage.class_object_image)):
            self._populate_tree_for_index(idx)

        active_idx = getattr(self, "_active_image_index", 0)
        self.display_image_with_boxes(active_idx)
        logger.info("classify: завершено")

    def create_report(self) -> None:
        """Создаёт PDF-отчёт по текущим результатам детекции."""
        self._update_action_states()
        if not self.image_storage.images:
            logger.warning("create_report: Нет данных для отчёта")
            return

        base_path, _ = os.path.splitext(self.image_storage.file_path)
        output_path = base_path + "_report.pdf"
        try:
            self.pipeline.export_report(self.image_storage, output_path)
            logger.info("Отчёт сохранён: %s", output_path)
        except Exception as e:
            logger.error("Ошибка при создании отчёта: %s", e)
