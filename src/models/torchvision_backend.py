"""Torchvision object detection backend (Faster R-CNN / MobileNetV3 SSD)."""

from typing import List, Dict, Any, Union
import cv2
import numpy as np
import torch
from .base import BaseObjectDetector, Detection
from .yolo_backend import COCO_CLASSES


class TorchvisionObjectDetector(BaseObjectDetector):
    """PyTorch Torchvision object detector backend (Faster R-CNN / SSD)."""

    def __init__(
        self,
        architecture: str = "fasterrcnn_resnet50_fpn",
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45
    ):
        super().__init__(confidence_threshold, iou_threshold)
        self.architecture = architecture
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load pretrained Torchvision model."""
        import torchvision
        from torchvision.models.detection import (
            fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights,
            ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
        )

        if self.architecture == "ssdlite320_mobilenet_v3_large":
            weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            self.model = ssdlite320_mobilenet_v3_large(weights=weights)
        else:
            weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            self.model = fasterrcnn_resnet50_fpn(weights=weights)

        self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Union[np.ndarray, str]) -> List[Detection]:
        """Perform detection using PyTorch Torchvision model."""
        if isinstance(image, str):
            img_bgr = cv2.imread(image)
            if img_bgr is None:
                raise ValueError(f"Could not load image: {image}")
        else:
            img_bgr = image

        # Convert BGR OpenCV image to RGB PyTorch float tensor
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor_img = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        tensor_img = tensor_img.unsqueeze(0).to(self.device)

        with torch.no_grad():
            predictions = self.model(tensor_img)[0]

        boxes = predictions["boxes"].cpu().numpy()
        scores = predictions["scores"].cpu().numpy()
        labels = predictions["labels"].cpu().numpy()

        detections = []
        for box, score, label_id in zip(boxes, scores, labels):
            if score < self.confidence_threshold:
                continue

            label_name = COCO_CLASSES.get(int(label_id), f"class_{label_id}")

            detections.append(
                Detection(
                    bbox=[float(x) for x in box],
                    class_id=int(label_id),
                    label=label_name,
                    confidence=float(score)
                )
            )

        return detections

    def get_supported_classes(self) -> Dict[int, str]:
        """Get supported class mapping."""
        return COCO_CLASSES
