"""Вспомогательные функции инфраструктурной конфигурации."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_WEIGHTS_PATH = Path(
    os.getenv("YOLO_WEIGHTS_PATH", str(PROJECT_ROOT / "models" / "bestCrop.pt"))
)

DEFAULT_CLASSIFY_WEIGHTS_PATH = Path(
    os.getenv(
        "YOLO_CLASSIFY_WEIGHTS_PATH",
        str(PROJECT_ROOT / "models" / "bestKlass.pt"),
    )
)

ROTATE_K = 1
