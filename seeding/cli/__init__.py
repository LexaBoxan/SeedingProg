"""Интерфейс командной строки проекта Seeding."""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

from seeding.infrastructure import DEFAULT_WEIGHTS_PATH

from .commands import gui, prepare_dataset, report, train

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="seeding", description="Интерфейс командной строки для Seeding"
    )
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_WEIGHTS_PATH),
        help="Путь к весам YOLO для детекции",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Уровень логирования (DEBUG, INFO, WARNING, ERROR)",
    )
    subparsers = parser.add_subparsers(dest="command")

    gui_parser = subparsers.add_parser("gui", help="Запустить графический редактор")
    gui_parser.set_defaults(func=_run_gui)

    report_parser = subparsers.add_parser("report", help="Сформировать PDF-отчёт")
    report_parser.add_argument("input_path", help="Изображение или PDF для анализа")
    report_parser.add_argument(
        "--output",
        dest="output_path",
        help="Необязательный путь для сохранения отчёта",
    )
    report_parser.add_argument(
        "--skip-classify",
        action="store_true",
        help="Не запускать классификацию перед экспортом",
    )
    report_parser.set_defaults(func=_run_report)

    prepare_parser = subparsers.add_parser(
        "prepare-dataset", help="Подготовка датасета (заглушка)"
    )
    prepare_parser.add_argument("--config", help="Необязательный конфигурационный файл")
    prepare_parser.set_defaults(func=_run_prepare_dataset)

    train_parser = subparsers.add_parser(
        "train", help="Обучение моделей (заглушка)"
    )
    train_parser.add_argument("--config", help="Необязательный конфигурационный файл")
    train_parser.set_defaults(func=_run_train)

    return parser


def _run_gui(args: argparse.Namespace) -> int:
    return gui.run(weights_path=args.weights)


def _run_report(args: argparse.Namespace) -> int:
    classify = not getattr(args, "skip_classify", False)
    return report.run(
        input_path=args.input_path,
        output_path=args.output_path,
        weights_path=args.weights,
        classify=classify,
    )


def _run_prepare_dataset(args: argparse.Namespace) -> int:
    return prepare_dataset.run(config=getattr(args, "config", None))


def _run_train(args: argparse.Namespace) -> int:
    return train.run(config=getattr(args, "config", None))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(levelname)s - %(name)s - %(message)s",
    )
    if not hasattr(args, "func"):
        return gui.run(weights_path=args.weights)
    return args.func(args)
