"""Image loading utilities."""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - optional dependency
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def read_image(path: str) -> np.ndarray | None:
    """Read an image from disk using OpenCV."""

    if cv2 is None:
        raise RuntimeError("OpenCV is required to read images")
    return cv2.imread(path)
