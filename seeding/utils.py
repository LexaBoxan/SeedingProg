"""Compatibility wrapper around :mod:`seeding.application.vision`."""

from __future__ import annotations

from .application.vision import clamp_box, kmeans_segmentation, rotate_bbox, simple_nms

__all__ = ["simple_nms", "rotate_bbox", "clamp_box", "kmeans_segmentation"]
