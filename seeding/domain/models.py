"""Domain models describing seedling detection outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

import numpy as np
from PIL import Image

ImageLike = Union[np.ndarray, Image.Image]


@dataclass
class AllClassImage:
    """Represents a classified sub-part inside a detected seedling."""

    class_name: str
    confidence: float
    image: ImageLike
    bbox: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2) relative to crop


@dataclass
class ObjectImage:
    """Represents a detected seedling instance."""

    class_name: str
    confidence: float
    image: List[ImageLike] = field(default_factory=list)
    image_all_class: Optional[List[AllClassImage]] = None
    bbox: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2) on original page
    rotation_k: int = 0  # rotation applied to crop (k for np.rot90)


@dataclass
class OriginalImage:
    """Container for the original document and associated detections."""

    file_path: str = ""
    images: List[ImageLike] = field(default_factory=list)
    masks: List[ImageLike] = field(default_factory=list)
    final_images: List[ImageLike] = field(default_factory=list)
    class_object_image: Optional[List[List[ObjectImage]]] = None
