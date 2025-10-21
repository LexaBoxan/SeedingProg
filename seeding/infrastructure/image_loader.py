"""Функции для загрузки изображений."""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - optional dependency
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def read_image(path: str) -> np.ndarray | None:
    """Считывает изображение с диска при помощи OpenCV."""

    if cv2 is None:
        raise RuntimeError("Для чтения изображений требуется OpenCV")
    return cv2.imread(path)
