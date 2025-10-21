"""Заглушка для команды обучения."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def run(*, config: str | None = None) -> int:
    """Сообщает об отсутствии реализации команды обучения."""

    logger.warning(
        "Команда обучения моделей пока не интегрирована. Используйте существующие экспериментальные скрипты в каталоге TestProg."
    )
    return 1
