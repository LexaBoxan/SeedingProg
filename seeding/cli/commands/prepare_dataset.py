"""Placeholder for dataset preparation CLI."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def run(*, config: str | None = None) -> int:
    """Notify the user that the command is not implemented yet."""

    logger.warning(
        "Dataset preparation CLI is not yet integrated. Use legacy scripts from the TestProg directory."
    )
    return 1
