"""Unit tests for bounding box math: IoU, NMS, format conversions, and box normalization."""

import pytest
import numpy as np
from src.utils.bounding_box import (
    calculate_iou,
    calculate_iou_matrix,
    non_max_suppression,
    xyxy_to_xywh,
    xywh_to_xyxy,
    normalize_boxes,
    denormalize_boxes
)


def test_calculate_iou_identical_boxes():
    box = [10.0, 10.0, 50.0, 50.0]
    iou = calculate_iou(box, box)
    assert abs(iou - 1.0) < 1e-5


def test_calculate_iou_disjoint_boxes():
    box1 = [0.0, 0.0, 10.0, 10.0]
    box2 = [20.0, 20.0, 30.0, 30.0]
    iou = calculate_iou(box1, box2)
    assert iou == 0.0


def test_calculate_iou_half_overlap():
    box1 = [0.0, 0.0, 10.0, 10.0]  # area = 100
    box2 = [5.0, 0.0, 15.0, 10.0]  # area = 100, inter = 5*10 = 50, union = 150
    iou = calculate_iou(box1, box2)
    assert abs(iou - (50.0 / 150.0)) < 1e-5


def test_non_max_suppression():
    boxes = [
        [10, 10, 50, 50],
        [12, 12, 52, 52],  # High overlap with box 0
        [100, 100, 150, 150]  # Distinct box
    ]
    scores = [0.9, 0.85, 0.95]
    keep = non_max_suppression(boxes, scores, iou_threshold=0.5)

    # Box 2 (highest score 0.95) and Box 0 (score 0.9) kept, Box 1 suppressed
    assert set(keep) == {0, 2}


def test_format_conversion_roundtrip():
    box_xyxy = [10.0, 20.0, 50.0, 80.0]
    box_xywh = xyxy_to_xywh(box_xyxy)
    restored = xywh_to_xyxy(box_xywh)
    assert np.allclose(box_xyxy, restored)


def test_normalize_denormalize_roundtrip():
    boxes = [[10.0, 20.0, 50.0, 80.0], [100.0, 150.0, 200.0, 300.0]]
    img_w, img_h = 640, 480
    norm = normalize_boxes(boxes, img_w, img_h)
    denorm = denormalize_boxes(norm, img_w, img_h)
    assert np.allclose(boxes, denorm)
