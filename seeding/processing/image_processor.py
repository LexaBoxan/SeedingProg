"""High level image processing helpers."""

from __future__ import annotations

import numpy as np

from seeding.application.vision import kmeans_segmentation


class ImageProcessor:
    """Utility class that groups frequently used image-processing routines."""

    @staticmethod
    def kmeans_segmentation(image: np.ndarray, k: int = 3) -> np.ndarray:
        """Run colour-based k-means segmentation for a crop."""

        return kmeans_segmentation(image, k=k)
