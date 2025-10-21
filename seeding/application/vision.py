"""Общие функции компьютерного зрения, используемые в проекте."""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - optional dependency guard
    import cv2
except ImportError:  # pragma: no cover - executed only when OpenCV is missing
    cv2 = None


def iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Вычисляет IoU для боксов в формате ``[x1, y1, x2, y2]``."""

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return float(inter / union) if union else 0.0


def simple_nms(boxes, scores, iou_threshold: float = 0.4) -> list[int]:
    """Простая реализация подавления немаксимумов (NMS)."""

    if not boxes:
        return []

    boxes_arr = np.asarray(boxes, dtype=np.float32)
    scores_arr = np.asarray(scores, dtype=np.float32)
    order = scores_arr.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        overlaps = np.array([iou_xyxy(boxes_arr[i], boxes_arr[j]) for j in rest])
        rest = rest[overlaps <= iou_threshold]
        order = rest

    return keep


def rotate_bbox(x1: int, y1: int, x2: int, y2: int, w: int, h: int, k: int) -> tuple[int, int, int, int]:
    """Поворачивает прямоугольник ``k`` раз на 90° против часовой стрелки."""

    k = k % 4
    coords = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    if k == 1:
        pts = [(y, w - 1 - x) for x, y in coords]
    elif k == 2:
        pts = [(w - 1 - x, h - 1 - y) for x, y in coords]
    elif k == 3:
        pts = [(h - 1 - y, x) for x, y in coords]
    else:
        pts = coords

    xs = [int(p[0]) for p in pts]
    ys = [int(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def clamp_box(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Ограничивает прямоугольник границами изображения."""

    x1_i = max(0, min(int(round(x1)), width - 1))
    y1_i = max(0, min(int(round(y1)), height - 1))
    x2_i = max(0, min(int(round(x2)), width))
    y2_i = max(0, min(int(round(y2)), height))
    if x2_i <= x1_i or y2_i <= y1_i:
        return None
    return x1_i, y1_i, x2_i, y2_i


def kmeans_segmentation(image_bgr: np.ndarray, k: int = 3) -> np.ndarray:
    """Выполняет цветовую сегментацию растения методом k-means."""

    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("image_bgr must be a non-empty array")
    if cv2 is None:
        raise RuntimeError("OpenCV is required for k-means segmentation")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    samples = image_rgb.reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(
        samples,
        k,
        None,
        criteria,
        10,
        cv2.KMEANS_RANDOM_CENTERS,
    )
    labels = labels.flatten()
    centers = centers.astype(np.uint8)

    segmented = centers[labels].reshape(h, w, 3)
    cluster_idx = int(np.argmin(centers.mean(axis=1)))
    plant_color = centers[cluster_idx]
    lower = np.clip(plant_color - 30, 0, 255)
    upper = np.clip(plant_color + 30, 0, 255)

    mask = cv2.inRange(segmented, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask
