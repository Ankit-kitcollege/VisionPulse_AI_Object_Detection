"""Unit tests for model detectors and detector factory."""

import pytest
import numpy as np
import cv2
from src.models.detector_factory import create_detector
from src.models.opencv_backend import OpenCVFallbackDetector


def test_opencv_fallback_detector():
    detector = OpenCVFallbackDetector(confidence_threshold=0.1)

    # Create dummy image with a drawn rectangle
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (200, 200), (0, 0, 0), -1)

    detections = detector.predict(img)
    assert len(detections) > 0
    assert detections[0].label in ["rectangle", "square"] or detections[0].confidence > 0.1


def test_detector_factory_opencv():
    detector = create_detector(backend="opencv", confidence_threshold=0.3)
    classes = detector.get_supported_classes()
    assert isinstance(classes, dict)
    assert len(classes) > 0
