"""Command line interface for the seeding project."""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

from seeding.infrastructure import DEFAULT_WEIGHTS_PATH

from .commands import gui, prepare_dataset, report, train

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="seeding", description="Seeding toolkit CLI")
    parser.add_argument(
        "--weights",
        default=str(DEFAULT_WEIGHTS_PATH),
        help="Path to YOLO weights used for detection",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR)",
    )
    subparsers = parser.add_subparsers(dest="command")

    gui_parser = subparsers.add_parser("gui", help="Launch the graphical editor")
    gui_parser.set_defaults(func=_run_gui)

    report_parser = subparsers.add_parser("report", help="Generate a PDF report")
    report_parser.add_argument("input_path", help="Image or PDF to analyse")
    report_parser.add_argument(
        "--output",
        dest="output_path",
        help="Optional output path for the generated report",
    )
    report_parser.add_argument(
        "--skip-classify",
        action="store_true",
        help="Do not run the classification model before exporting",
    )
    report_parser.set_defaults(func=_run_report)

    prepare_parser = subparsers.add_parser(
        "prepare-dataset", help="Prepare datasets (placeholder command)"
    )
    prepare_parser.add_argument("--config", help="Optional configuration file")
    prepare_parser.set_defaults(func=_run_prepare_dataset)

    train_parser = subparsers.add_parser("train", help="Train models (placeholder command)")
    train_parser.add_argument("--config", help="Optional configuration file")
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
