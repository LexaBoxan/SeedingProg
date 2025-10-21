import numpy as np
import pytest

from seeding.application.services.pipeline import SeedlingPipeline
from seeding.domain import ObjectImage, OriginalImage


class _StubTensor:
    def __init__(self, array):
        self._array = np.asarray(array, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self._array

    def __getitem__(self, idx):
        return _StubTensor(self._array[idx])


class _StubDetectionBox:
    def __init__(self, cls_id, conf, coords):
        self.cls = cls_id
        self.conf = conf
        self.xyxy = _StubTensor([coords])


class _StubDetectionBoxes:
    def __init__(self, boxes):
        self._boxes = boxes

    def __iter__(self):
        return iter(self._boxes)


class _StubDetectionResult:
    def __init__(self, boxes, names):
        self.boxes = _StubDetectionBoxes(boxes)
        self.names = names

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError(idx)
        return self


class _StubDetector:
    def __init__(self, boxes, names):
        self._result = _StubDetectionResult(boxes, names)

    def __call__(self, image):
        return [self._result]


class _StubClassifierBoxes:
    def __init__(self, cls_ids, confidences, boxes):
        self.cls = np.asarray(cls_ids, dtype=float)
        self.conf = np.asarray(confidences, dtype=float)
        self.xyxy = np.asarray(boxes, dtype=float)

    def __len__(self):
        return len(self.cls)


class _StubClassifierResult:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError(idx)
        return self


class _StubClassifier:
    def __init__(self, boxes, names):
        self._result = _StubClassifierResult(boxes, names)
        self.names = names

    def __call__(self, image):
        return [self._result]


@pytest.fixture
def blank_original(tmp_path):
    img = np.zeros((20, 30, 3), dtype=np.uint8)
    original = OriginalImage(file_path=str(tmp_path / "image.png"), images=[img], class_object_image=[[]])
    return original


def test_pipeline_detects_seedlings(blank_original):
    boxes = [
        _StubDetectionBox(0, 0.9, (2, 2, 10, 12)),
        _StubDetectionBox(0, 0.5, (2, 2, 10, 12)),  # suppressed by NMS
        _StubDetectionBox(0, 0.8, (12, 2, 18, 6)),
    ]
    detector = _StubDetector(boxes, {0: "Seeding"})
    pipeline = SeedlingPipeline(detector_factory=lambda _path: detector)

    pipeline.detect_seedlings(blank_original)

    assert blank_original.class_object_image is not None
    objects = blank_original.class_object_image[0]
    assert len(objects) == 2
    assert objects[0].bbox == (2, 2, 10, 12)
    # width > height for second box -> rotation applied
    assert objects[1].rotation_k == pipeline.rotate_k


def test_pipeline_classifies_seedlings(blank_original):
    crop = blank_original.images[0][2:10, 2:12]
    blank_original.class_object_image = [
        [ObjectImage(class_name="Seeding", confidence=0.9, image=[crop], bbox=(2, 2, 10, 12))]
    ]

    boxes = _StubClassifierBoxes([0, 1], [0.9, 0.5], [(0, 0, 4, 4), (4, 0, 8, 4)])
    classifier = _StubClassifier(boxes, ["flower", "root"])
    pipeline = SeedlingPipeline(
        classifier_factory=lambda _path: classifier,
        expected_classifier_classes=None,
    )

    pipeline.classify_seedlings(blank_original)

    obj = blank_original.class_object_image[0][0]
    assert obj.image_all_class is not None
    assert [cls.class_name for cls in obj.image_all_class] == ["flower", "root"]
