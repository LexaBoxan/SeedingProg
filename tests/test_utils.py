import numpy as np
import pytest

from seeding.application.vision import clamp_box, kmeans_segmentation, rotate_bbox, simple_nms


def test_simple_nms_basic():
    boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]]
    scores = [0.9, 0.8, 0.7]
    keep = simple_nms(boxes, scores, iou_threshold=0.5)
    assert keep == [0, 2]


def test_rotate_bbox_roundtrip():
    w, h = 10, 6
    box = (1, 2, 7, 5)
    for k in range(4):
        rx1, ry1, rx2, ry2 = rotate_bbox(*box, w, h, k)
        w_rot, h_rot = (h, w) if k % 2 else (w, h)
        bx1, by1, bx2, by2 = rotate_bbox(rx1, ry1, rx2, ry2, w_rot, h_rot, (-k) % 4)
        assert (bx1, by1, bx2, by2) == box


def test_clamp_box_limits_coordinates():
    clamped = clamp_box(-5, -5, 15, 12, width=10, height=8)
    assert clamped == (0, 0, 10, 8)


def test_kmeans_segmentation_mask_shape():
    pytest.importorskip("cv2", reason="OpenCV required", exc_type=ImportError)
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:, :5] = (0, 255, 0)
    image[:, 5:] = (255, 0, 0)
    mask = kmeans_segmentation(image, k=2)
    assert mask.shape == image.shape[:2]
    assert set(np.unique(mask)).issubset({0, 255})
