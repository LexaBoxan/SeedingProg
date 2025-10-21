"""Функции для загрузки страниц PDF в массивы NumPy."""

from __future__ import annotations

from typing import List

import fitz
import numpy as np


def load_pdf_pages(path: str, *, scale: float = 4.0) -> List[np.ndarray]:
    """Загружает каждую страницу PDF как BGR-массив NumPy."""

    doc = fitz.open(path)
    images: List[np.ndarray] = []
    try:
        for page in doc:
            mat = fitz.Matrix(scale / 2, scale / 2)
            pix = page.get_pixmap(matrix=mat)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            if pix.n == 4:
                img = img[:, :, :3].copy()
            images.append(img[:, :, ::-1].copy())  # convert RGB to BGR
    finally:
        doc.close()
    return images
