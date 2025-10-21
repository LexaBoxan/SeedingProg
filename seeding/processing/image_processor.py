"""Высокоуровневые вспомогательные функции обработки изображений."""

from __future__ import annotations

import numpy as np

from seeding.application.vision import kmeans_segmentation


class ImageProcessor:
    """Утилитарный класс с часто используемыми процедурами обработки."""

    @staticmethod
    def kmeans_segmentation(image: np.ndarray, k: int = 3) -> np.ndarray:
        """Выполняет цветовую сегментацию фрагмента методом k-means."""

        return kmeans_segmentation(image, k=k)
