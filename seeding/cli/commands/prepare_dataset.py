"""Заглушка для команды подготовки датасета."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def run(*, config: str | None = None) -> int:
    """Сообщает пользователю, что команда пока не реализована."""

    logger.warning(
        "Команда подготовки датасета пока не интегрирована. Используйте старые скрипты из каталога TestProg."
    )
    return 1
