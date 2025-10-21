"""Placeholder for training CLI."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def run(*, config: str | None = None) -> int:
    """Notify about the missing training command implementation."""

    logger.warning(
        "Model training CLI is not yet integrated. Use the existing experimental scripts in TestProg."
    )
    return 1
