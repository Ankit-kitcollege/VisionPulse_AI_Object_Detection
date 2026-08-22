"""OpenCV Lightweight / Fallback object detector module."""

from typing import List, Dict, Any, Union
import cv2
import numpy as np
from .base import BaseObjectDetector, Detection

OPENCV_CLASSES = {
    0: "background", 1: "aeroplane", 2: "bicycle", 3: "bird", 4: "boat",
    5: "bottle", 6: "bus", 7: "car", 8: "cat", 9: "chair",
    10: "cow", 11: "diningtable", 12: "dog", 13: "horse", 14: "motorbike",
    15: "person", 16: "pottedplant", 17: "sheep", 18: "sofa", 19: "train",
    20: "tvmonitor", 21: "rectangle", 22: "circle", 23: "triangle"
}


class OpenCVFallbackDetector(BaseObjectDetector):
    """Lightweight CPU object detector using OpenCV contour/heuristic feature detector."""

    def __init__(self, confidence_threshold: float = 0.45, iou_threshold: float = 0.45):
        super().__init__(confidence_threshold, iou_threshold)

    def predict(self, image: Union[np.ndarray, str]) -> List[Detection]:
        """Detect objects using shape and contour detection heuristics."""
        if isinstance(image, str):
            img_bgr = cv2.imread(image)
        else:
            img_bgr = image.copy()

        if img_bgr is None:
            return []

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 150)

        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        img_h, img_w = img_bgr.shape[:2]

        detections = []
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            # Filter tiny noise
            if area < (img_h * img_w * 0.005):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            x1, y1, x2, y2 = float(x), float(y), float(x + w), float(y + h)

            # Determine shape label
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

            if len(approx) == 3:
                label = "triangle"
                cls_id = 23
            elif len(approx) == 4:
                label = "rectangle"
                cls_id = 21
            else:
                label = "circle"
                cls_id = 22

            # Calculate pseudo confidence based on contour area
            conf = min(0.95, float(0.5 + (area / (img_h * img_w))))

            if conf >= self.confidence_threshold:
                detections.append(
                    Detection(
                        bbox=[x1, y1, x2, y2],
                        class_id=cls_id,
                        label=label,
                        confidence=conf
                    )
                )

        return detections

    def get_supported_classes(self) -> Dict[int, str]:
        return OPENCV_CLASSES
