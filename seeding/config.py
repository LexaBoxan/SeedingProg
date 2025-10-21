"""Legacy configuration shim importing from the infrastructure layer."""

from __future__ import annotations

from .infrastructure.config import (
    DEFAULT_CLASSIFY_WEIGHTS_PATH,
    DEFAULT_WEIGHTS_PATH,
    PROJECT_ROOT,
    ROTATE_K,
)

__all__ = [
    "DEFAULT_CLASSIFY_WEIGHTS_PATH",
    "DEFAULT_WEIGHTS_PATH",
    "PROJECT_ROOT",
    "ROTATE_K",
]
