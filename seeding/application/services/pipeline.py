"""Высокоуровневый конвейер обработки сеянцев."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Sequence

import numpy as np

from seeding.application.vision import clamp_box, rotate_bbox, simple_nms
from seeding.domain import AllClassImage, ObjectImage, OriginalImage
from seeding.infrastructure import (
    DEFAULT_CLASSIFY_WEIGHTS_PATH,
    DEFAULT_WEIGHTS_PATH,
    ROTATE_K,
    create_pdf_report,
    load_pdf_pages,
    read_image,
)

DetectorFactory = Callable[[Path], object]
ClassifierFactory = Callable[[Path], object]


@dataclass
class SeedlingPipeline:
    """Координирует детекцию, классификацию и генерацию отчётов по сеянцам."""

    detector_weights: Path = DEFAULT_WEIGHTS_PATH
    classifier_weights: Path = DEFAULT_CLASSIFY_WEIGHTS_PATH
    rotate_k: int = ROTATE_K
    nms_iou_threshold: float = 0.4
    detector_target_class: str | None = "Seeding"
    detector_factory: DetectorFactory | None = None
    classifier_factory: ClassifierFactory | None = None
    expected_classifier_classes: Iterable[str] | None = ("inflorescence", "root", "stem","objects")

    _detector: object | None = field(default=None, init=False, repr=False)
    _classifier: object | None = field(default=None, init=False, repr=False)

    def load_source(self, path: str) -> OriginalImage:
        """Загружает изображение или PDF в объект :class:`OriginalImage`."""

        original = OriginalImage(file_path=path)
        if path.lower().endswith(".pdf"):
            original.images = load_pdf_pages(path)
        else:
            img = read_image(path)
            if img is None:
                raise FileNotFoundError(path)
            original.images = [img]
        original.class_object_image = [[] for _ in original.images]
        return original

    # Lazy initialisation helpers -------------------------------------------------
    def _ensure_detector(self) -> object:
        if self._detector is None:
            factory = self.detector_factory or _default_detector_factory
            self._detector = factory(Path(self.detector_weights))
        return self._detector

    def _ensure_classifier(self) -> object:
        if self._classifier is None:
            factory = self.classifier_factory or _default_classifier_factory
            self._classifier = factory(Path(self.classifier_weights))
            if self.expected_classifier_classes is not None:
                loaded_names = _extract_model_names(self._classifier)
                if set(loaded_names) != set(self.expected_classifier_classes):
                    raise ValueError(
                        "Unexpected classifier classes: "
                        f"{loaded_names} != {set(self.expected_classifier_classes)}"
                    )
        return self._classifier

    def ensure_detector_ready(self) -> object:
        """Принудительно загружает модель детекции и возвращает её экземпляр."""

        return self._ensure_detector()

    def ensure_classifier_ready(self) -> object:
        """Принудительно загружает модель классификации и возвращает её экземпляр."""

        return self._ensure_classifier()

    # Detection -------------------------------------------------------------------
    def detect_seedlings(self, original: OriginalImage, index: int | None = None) -> None:
        """Запускает детекцию для одной страницы или всех изображений."""

        if not original.images:
            return
        if original.class_object_image is None:
            original.class_object_image = [[] for _ in original.images]

        indices = range(len(original.images)) if index is None else [index]
        model = self._ensure_detector()

        for idx in indices:
            image = original.images[idx]
            if image is None:
                original.class_object_image[idx] = []
                continue
            result = model(image)
            if not result:
                original.class_object_image[idx] = []
                continue
            detections = _parse_detection_results(
                result[0],
                image.shape[1],
                image.shape[0],
                target_class=self.detector_target_class,
            )
            kept = simple_nms(
                [det.coords for det in detections],
                [det.score for det in detections],
                iou_threshold=self.nms_iou_threshold,
            )
            objects: list[ObjectImage] = []
            for det_idx in kept:
                det = detections[det_idx]
                x1, y1, x2, y2 = det.coords
                crop = image[y1:y2, x1:x2].copy()
                rotation_k = 0
                if crop.shape[1] > crop.shape[0] and self.rotate_k:
                    crop = np.rot90(crop, k=self.rotate_k)
                    rotation_k = self.rotate_k
                objects.append(
                    ObjectImage(
                        class_name=det.class_name,
                        confidence=det.score,
                        image=[crop],
                        bbox=(x1, y1, x2, y2),
                        rotation_k=rotation_k,
                    )
                )
            original.class_object_image[idx] = objects

    # Classification --------------------------------------------------------------
    def classify_seedlings(self, original: OriginalImage) -> None:
        if not original.class_object_image:
            return
        model = self._ensure_classifier()
        names = _extract_model_names(model)

        for objects in original.class_object_image:
            for obj in objects:
                if not obj.image:
                    continue
                result = model(obj.image[0])[0]
                boxes = getattr(result, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    obj.image_all_class = []
                    continue
                detections = list(
                    zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
                )
                detections.sort(key=lambda item: item[1], reverse=True)

                obj.image_all_class = []
                for cls_id, conf, coords in detections:
                    cls_id = int(cls_id)
                    conf = float(conf)
                    x1, y1, x2, y2 = map(int, coords)
                    crop = obj.image[0][y1:y2, x1:x2].copy()
                    class_name = _class_name_by_index(names, cls_id)
                    obj.image_all_class.append(
                        AllClassImage(
                            class_name=class_name,
                            confidence=conf,
                            image=crop,
                            bbox=(x1, y1, x2, y2),
                        )
                    )

    # Post-processing -------------------------------------------------------------
    def refresh_crops(self, original: OriginalImage) -> None:
        if not original.images or not original.class_object_image:
            return
        for img_idx, objects in enumerate(original.class_object_image):
            if img_idx >= len(original.images):
                continue
            base_img = original.images[img_idx]
            for obj in objects:
                if obj.bbox:
                    x1, y1, x2, y2 = obj.bbox
                    crop = base_img[y1:y2, x1:x2].copy()
                    if getattr(obj, "rotation_k", 0):
                        crop = np.rot90(crop, k=obj.rotation_k)
                    obj.image = [crop]
                if obj.image_all_class:
                    k = getattr(obj, "rotation_k", 0) % 4
                    h_rot, w_rot = obj.image[0].shape[:2] if obj.image else (0, 0)
                    for cls in obj.image_all_class:
                        if cls.bbox:
                            lx1, ly1, lx2, ly2 = cls.bbox
                            if k and h_rot and w_rot:
                                ux1, uy1, ux2, uy2 = rotate_bbox(
                                    lx1, ly1, lx2, ly2, w_rot, h_rot, (-k) % 4
                                )
                            else:
                                ux1, uy1, ux2, uy2 = lx1, ly1, lx2, ly2
                            if obj.bbox:
                                gx1 = obj.bbox[0] + ux1
                                gy1 = obj.bbox[1] + uy1
                                gx2 = obj.bbox[0] + ux2
                                gy2 = obj.bbox[1] + uy2
                            else:
                                gx1, gy1, gx2, gy2 = ux1, uy1, ux2, uy2
                            part = base_img[gy1:gy2, gx1:gx2].copy()
                            if k:
                                part = np.rot90(part, k=k)
                            cls.image = part

    # Reporting -------------------------------------------------------------------
    def export_report(self, original: OriginalImage, output_path: str) -> None:
        create_pdf_report(original, output_path)


@dataclass
class _DetectionCandidate:
    class_name: str
    score: float
    coords: tuple[int, int, int, int]


def _parse_detection_results(result, width: int, height: int, *, target_class: str | None) -> List[_DetectionCandidate]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    names = _extract_model_names(result)
    candidates: list[_DetectionCandidate] = []
    for box in boxes:
        cls_id = int(box.cls)
        class_name = _class_name_by_index(names, cls_id)
        if target_class and class_name != target_class:
            continue
        x1, y1, x2, y2 = map(float, box.xyxy[0].cpu().numpy())
        clamped = clamp_box(x1, y1, x2, y2, width, height)
        if clamped is None:
            continue
        candidates.append(
            _DetectionCandidate(
                class_name=class_name,
                score=float(box.conf),
                coords=clamped,
            )
        )
    return candidates


def _extract_model_names(model) -> Sequence[str]:
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        return list(names.values())
    if isinstance(names, (list, tuple)):
        return list(names)
    return []


def _class_name_by_index(names: Sequence[str], index: int) -> str:
    if 0 <= index < len(names):
        return names[index]
    if isinstance(names, dict):  # pragma: no cover - defensive
        return str(names.get(index, index))
    return str(index)


def _default_detector_factory(weights: Path):
    from ultralytics import YOLO

    return YOLO(str(weights))


def _default_classifier_factory(weights: Path):
    from ultralytics import YOLO

    return YOLO(str(weights))
