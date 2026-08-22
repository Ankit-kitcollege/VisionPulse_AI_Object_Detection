"""Ultralytics YOLOv8 backend implementation."""

from typing import List, Dict, Any, Union
import cv2
import numpy as np
from .base import BaseObjectDetector, Detection

# Default COCO 80 class labels
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
    6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
    11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
    16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
    22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
    27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
    32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
    36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl',
    46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli',
    51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair',
    57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet',
    62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard',
    67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink',
    72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors',
    77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}


class YOLOObjectDetector(BaseObjectDetector):
    """YOLOv8 detector backend utilizing Ultralytics framework."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45
    ):
        super().__init__(confidence_threshold, iou_threshold)
        self.model_name = model_name
        self.model = None
        self._load_model()

    def _load_model(self):
        """Lazy load Ultralytics YOLO model."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(self.model_name)
        except ImportError:
            raise ImportError("Ultralytics is required for YOLO backend. Install with `pip install ultralytics`.")
        except Exception as e:
            # Fallback to downloading or initializing
            from ultralytics import YOLO
            self.model = YOLO(self.model_name)

    def predict(self, image: Union[np.ndarray, str]) -> List[Detection]:
        """Perform object detection using YOLOv8 model."""
        if isinstance(image, str):
            img_input = cv2.imread(image)
            if img_input is None:
                raise ValueError(f"Could not load image from path: {image}")
        else:
            img_input = image

        # Run inference
        results = self.model.predict(
            source=img_input,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False
        )

        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                label = self.model.names.get(cls_id, f"class_{cls_id}")

                detections.append(
                    Detection(
                        bbox=[float(x) for x in xyxy],
                        class_id=cls_id,
                        label=label,
                        confidence=conf
                    )
                )

        return detections

    def get_supported_classes(self) -> Dict[int, str]:
        """Get mapping of class IDs to class names."""
        if self.model and hasattr(self.model, "names"):
            return {int(k): str(v) for k, v in self.model.names.items()}
        return COCO_CLASSES
