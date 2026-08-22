"""Visualization utilities for rendering bounding boxes, labels, and detection overlays."""

from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np


def generate_class_colors(num_classes: int = 80) -> List[Tuple[int, int, int]]:
    """Generate distinct vibrant BGR color palette for object classes."""
    colors = []
    for i in range(num_classes):
        # Generate distinct hues in HSV color space
        hue = int(180 * i / max(1, num_classes))
        hsv_color = np.uint8([[[hue, 220, 240]]])
        bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
        colors.append((int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2])))
    return colors


# Pre-generated color palette
CLASS_COLORS = generate_class_colors(100)


def draw_detections(
    image: np.ndarray,
    detections: List[Dict[str, Any]],
    line_thickness: int = 2,
    font_scale: float = 0.6,
    show_confidence: bool = True,
    show_labels: bool = True,
    alpha_overlay: float = 0.2
) -> np.ndarray:
    """Draw bounding boxes, confidence badges, and labels on an image.

    Args:
        image: BGR numpy image array
        detections: List of detection dicts with keys:
                    'bbox': [x1, y1, x2, y2], 'class_id': int, 'label': str, 'confidence': float
        line_thickness: Bounding box line thickness in pixels
        font_scale: Font scale for label text
        show_confidence: Whether to append confidence score to label text
        show_labels: Whether to show class label text badge
        alpha_overlay: Semi-transparent fill alpha for bounding box background

    Returns:
        np.ndarray: Annotated BGR image array
    """
    annotated = image.copy()
    overlay = image.copy()
    img_h, img_w = image.shape[:2]

    # Count object frequencies for summary banner
    class_counts: Dict[str, int] = {}

    for det in detections:
        bbox = det["bbox"]
        class_id = det.get("class_id", 0)
        label = det.get("label", f"class_{class_id}")
        conf = det.get("confidence", 1.0)

        class_counts[label] = class_counts.get(label, 0) + 1

        # Pick color for class
        color = CLASS_COLORS[class_id % len(CLASS_COLORS)]

        # Extract box coordinates & clamp to image dimensions
        x1 = max(0, int(bbox[0]))
        y1 = max(0, int(bbox[1]))
        x2 = min(img_w - 1, int(bbox[2]))
        y2 = min(img_h - 1, int(bbox[3]))

        # Semi-transparent box fill
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        # Bounding box outline
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)

        if show_labels:
            display_text = label
            if show_confidence:
                display_text += f": {conf:.2f}"

            # Calculate text size for badge background
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_w, text_h), baseline = cv2.getTextSize(display_text, font, font_scale, 1)

            # Badge position above bounding box (or inside if near top edge)
            badge_y1 = max(0, y1 - text_h - 6)
            badge_y2 = max(text_h + 6, y1)
            badge_x2 = min(img_w, x1 + text_w + 8)

            # Text background badge
            cv2.rectangle(annotated, (x1, badge_y1), (badge_x2, badge_y2), color, -1)

            # Contrast text color (white for dark backgrounds)
            text_color = (255, 255, 255)
            cv2.putText(
                annotated,
                display_text,
                (x1 + 4, badge_y2 - 4),
                font,
                font_scale,
                text_color,
                1,
                cv2.LINE_AA
            )

    # Apply semi-transparent overlay blend
    if alpha_overlay > 0:
        cv2.addWeighted(overlay, alpha_overlay, annotated, 1 - alpha_overlay, 0, annotated)

    return annotated
