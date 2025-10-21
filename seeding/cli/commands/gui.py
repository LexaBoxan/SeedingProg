"""Command for launching the Qt GUI."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication
import qt_material

from seeding.infrastructure import DEFAULT_WEIGHTS_PATH
from seeding.ui.main_window import ImageEditor

logger = logging.getLogger(__name__)


def run(*, weights_path: str | Path | None = None) -> int:
    """Run the graphical application."""

    weights = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
    logger.info("Launching GUI with weights %s", weights)

    app = QApplication(sys.argv)
    qt_material.apply_stylesheet(app, theme="dark_blue.xml")
    window = ImageEditor(weights_path=str(weights))
    window.show()
    return app.exec_()
