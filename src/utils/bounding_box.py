"""Bounding box utilities: Coordinate conversions, IoU math, and NMS implementation."""

from typing import List, Tuple, Union
import numpy as np


def calculate_iou(
    box1: Union[List[float], np.ndarray],
    box2: Union[List[float], np.ndarray]
) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes.

    Args:
        box1: [x1, y1, x2, y2] format
        box2: [x1, y1, x2, y2] format

    Returns:
        float: IoU value between 0.0 and 1.0
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    # Calculate intersection area
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)

    inter_width = max(0.0, inter_x2 - inter_x1)
    inter_height = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height

    # Calculate union area
    box1_area = max(0.0, x2_1 - x1_1) * max(0.0, y2_1 - y1_1)
    box2_area = max(0.0, x2_2 - x1_2) * max(0.0, y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area

    if union_area <= 0:
        return 0.0

    return float(inter_area / union_area)


def calculate_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Calculate IoU matrix between two sets of bounding boxes.

    Args:
        boxes1: Shape (N, 4) in [x1, y1, x2, y2]
        boxes2: Shape (M, 4) in [x1, y1, x2, y2]

    Returns:
        np.ndarray: IoU matrix of shape (N, M)
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))

    b1_x1, b1_y1, b1_x2, b1_y2 = boxes1[:, 0], boxes1[:, 1], boxes1[:, 2], boxes1[:, 3]
    b2_x1, b2_y1, b2_x2, b2_y2 = boxes2[:, 0], boxes2[:, 1], boxes2[:, 2], boxes2[:, 3]

    inter_x1 = np.maximum(b1_x1[:, None], b2_x1[None, :])
    inter_y1 = np.maximum(b1_y1[:, None], b2_y1[None, :])
    inter_x2 = np.minimum(b1_x2[:, None], b2_x2[None, :])
    inter_y2 = np.minimum(b1_y2[:, None], b2_y2[None, :])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

    union_area = area1[:, None] + area2[None, :] - inter_area
    union_area = np.maximum(union_area, 1e-6)

    return inter_area / union_area


def non_max_suppression(
    boxes: Union[List[List[float]], np.ndarray],
    scores: Union[List[float], np.ndarray],
    iou_threshold: float = 0.5
) -> List[int]:
    """Perform Non-Maximum Suppression (NMS) to eliminate redundant overlapping bounding boxes.

    Args:
        boxes: List/array of bounding boxes [x1, y1, x2, y2]
        scores: List/array of confidence scores for each box
        iou_threshold: IoU threshold above which overlapping boxes are suppressed

    Returns:
        List[int]: Indices of retained bounding boxes sorted by score descending
    """
    if len(boxes) == 0:
        return []

    boxes_arr = np.array(boxes, dtype=np.float32)
    scores_arr = np.array(scores, dtype=np.float32)

    # Sort indices by score descending
    order = np.argsort(scores_arr)[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))

        if order.size == 1:
            break

        # Compute IoU of the picked box with the rest
        current_box = boxes_arr[i]
        other_boxes = boxes_arr[order[1:]]

        ious = np.array([calculate_iou(current_box, other) for other in other_boxes])

        # Keep boxes where IoU is less than threshold
        inds = np.where(ious <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def xyxy_to_xywh(box: List[float]) -> List[float]:
    """Convert box from [x1, y1, x2, y2] to [x_center, y_center, width, height]."""
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    xc = x1 + w / 2.0
    yc = y1 + h / 2.0
    return [xc, yc, w, h]


def xywh_to_xyxy(box: List[float]) -> List[float]:
    """Convert box from [x_center, y_center, width, height] to [x1, y1, x2, y2]."""
    xc, yc, w, h = box
    x1 = xc - w / 2.0
    y1 = yc - h / 2.0
    x2 = xc + w / 2.0
    y2 = yc + h / 2.0
    return [x1, y1, x2, y2]


def normalize_boxes(
    boxes: Union[List[List[float]], np.ndarray],
    img_width: int,
    img_height: int
) -> np.ndarray:
    """Normalize bounding box coordinates to [0.0, 1.0] range."""
    boxes_arr = np.array(boxes, dtype=np.float32)
    if len(boxes_arr) == 0:
        return boxes_arr
    scale = np.array([img_width, img_height, img_width, img_height], dtype=np.float32)
    return boxes_arr / scale


def denormalize_boxes(
    boxes: Union[List[List[float]], np.ndarray],
    img_width: int,
    img_height: int
) -> np.ndarray:
    """Denormalize bounding box coordinates from [0.0, 1.0] range to pixel coordinates."""
    boxes_arr = np.array(boxes, dtype=np.float32)
    if len(boxes_arr) == 0:
        return boxes_arr
    scale = np.array([img_width, img_height, img_width, img_height], dtype=np.float32)
    return boxes_arr * scale
