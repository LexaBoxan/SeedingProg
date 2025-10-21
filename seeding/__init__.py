"""Пакет `seeding` с графическим приложением для работы с изображениями."""

__all__ = ["main"]


def main() -> int:
    """Точка входа для запуска из командной строки."""

    from .main import main as _main

    return _main()
