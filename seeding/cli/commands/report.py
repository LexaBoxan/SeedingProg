"""Command for generating PDF reports via the pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

from seeding.application.services.pipeline import SeedlingPipeline
from seeding.infrastructure import DEFAULT_WEIGHTS_PATH

logger = logging.getLogger(__name__)


def run(
    *,
    input_path: str,
    output_path: str | None,
    weights_path: str | None,
    classify: bool,
) -> int:
    """Run detection (and optionally classification) and export a PDF report."""

    weights = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
    pipeline = SeedlingPipeline(detector_weights=weights)
    original = pipeline.load_source(input_path)
    pipeline.detect_seedlings(original)
    if classify:
        try:
            pipeline.classify_seedlings(original)
        except ValueError as exc:  # pragma: no cover - configuration errors
            logger.warning("Classification skipped: %s", exc)
    if output_path:
        out_path = Path(output_path)
    else:
        source = Path(input_path)
        out_path = source.with_name(f"{source.stem}_report.pdf")
    pipeline.export_report(original, str(out_path))
    logger.info("Report saved to %s", out_path)
    return 0
