"""Evaluation metrics for object detection: Precision, Recall, Average Precision (AP), and mAP."""

from typing import List, Dict, Any
import numpy as np
from .bounding_box import calculate_iou


def calculate_precision_recall(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    iou_threshold: float = 0.5
) -> Dict[str, float]:
    """Calculate Precision, Recall, and F1 Score at a given IoU threshold.

    Args:
        predictions: List of dicts with 'bbox', 'class_id', 'confidence'
        ground_truths: List of dicts with 'bbox', 'class_id'
        iou_threshold: Minimum IoU required to count as True Positive

    Returns:
        Dict[str, float]: {'precision': float, 'recall': float, 'f1': float}
    """
    if len(ground_truths) == 0:
        return {"precision": 1.0 if len(predictions) == 0 else 0.0, "recall": 1.0, "f1": 1.0 if len(predictions) == 0 else 0.0}

    if len(predictions) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Sort predictions by confidence descending
    sorted_preds = sorted(predictions, key=lambda x: x.get("confidence", 0.0), reverse=True)

    matched_gt = set()
    true_positives = 0
    false_positives = 0

    for pred in sorted_preds:
        p_box = pred["bbox"]
        p_cls = pred.get("class_id", 0)

        best_iou = 0.0
        best_gt_idx = -1

        for idx, gt in enumerate(ground_truths):
            if idx in matched_gt or gt.get("class_id", 0) != p_cls:
                continue

            iou = calculate_iou(p_box, gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_iou >= iou_threshold and best_gt_idx != -1:
            true_positives += 1
            matched_gt.add(best_gt_idx)
        else:
            false_positives += 1

    precision = true_positives / float(len(predictions))
    recall = true_positives / float(len(ground_truths))
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }


def calculate_map(
    all_predictions: List[List[Dict[str, Any]]],
    all_ground_truths: List[List[Dict[str, Any]]],
    num_classes: int = 80,
    iou_threshold: float = 0.5
) -> float:
    """Calculate mean Average Precision (mAP@iou_threshold) across dataset.

    Args:
        all_predictions: List of predictions per image
        all_ground_truths: List of ground truths per image
        num_classes: Total number of target classes
        iou_threshold: IoU threshold for matching

    Returns:
        float: mAP score between 0.0 and 1.0
    """
    average_precisions = []

    for cls_id in range(num_classes):
        # Extract class-specific predictions and ground truths
        cls_preds = []
        cls_gts = []

        for img_idx, (preds, gts) in enumerate(zip(all_predictions, all_ground_truths)):
            for p in preds:
                if p.get("class_id", 0) == cls_id:
                    cls_preds.append({**p, "img_idx": img_idx})
            for g in gts:
                if g.get("class_id", 0) == cls_id:
                    cls_gts.append({**g, "img_idx": img_idx})

        if len(cls_gts) == 0:
            continue

        if len(cls_preds) == 0:
            average_precisions.append(0.0)
            continue

        # Sort predictions by confidence score
        cls_preds.sort(key=lambda x: x.get("confidence", 0.0), reverse=True)

        tp = np.zeros(len(cls_preds))
        fp = np.zeros(len(cls_preds))
        matched_gt_per_img: Dict[int, set] = {}

        for p_idx, p in enumerate(cls_preds):
            img_i = p["img_idx"]
            if img_i not in matched_gt_per_img:
                matched_gt_per_img[img_i] = set()

            img_gts = [g for g in cls_gts if g["img_idx"] == img_i]

            best_iou = 0.0
            best_gt_local_idx = -1

            for local_idx, g in enumerate(img_gts):
                if local_idx in matched_gt_per_img[img_i]:
                    continue
                iou = calculate_iou(p["bbox"], g["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_local_idx = local_idx

            if best_iou >= iou_threshold and best_gt_local_idx != -1:
                tp[p_idx] = 1
                matched_gt_per_img[img_i].add(best_gt_local_idx)
            else:
                fp[p_idx] = 1

        # Compute cumulative precision and recall
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        recalls = cum_tp / float(len(cls_gts))
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)

        # 11-point interpolation for Average Precision (AP)
        ap = 0.0
        for r_thresh in np.arange(0.0, 1.1, 0.1):
            p_max = np.max(precisions[recalls >= r_thresh]) if np.sum(recalls >= r_thresh) > 0 else 0.0
            ap += p_max / 11.0

        average_precisions.append(ap)

    return float(np.mean(average_precisions)) if len(average_precisions) > 0 else 0.0
