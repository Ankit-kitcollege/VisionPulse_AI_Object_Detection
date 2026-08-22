"""Factory pattern for instantiating Object Detection model backends."""

from typing import Optional
from .base import BaseObjectDetector


def create_detector(
    backend: str = "yolo",
    model_name: str = "yolov8n.pt",
    confidence_threshold: float = 0.45,
    iou_threshold: float = 0.45
) -> BaseObjectDetector:
    """Factory function to create detector instance based on backend type.

    Args:
        backend: Backend name ("yolo", "torchvision", "opencv")
        model_name: Model architecture or weights file name
        confidence_threshold: Confidence threshold for detection filtering
        iou_threshold: IoU threshold for NMS filtering

    Returns:
        BaseObjectDetector: Object detector instance
    """
    backend_type = backend.lower().strip()

    if backend_type == "yolo":
        try:
            from .yolo_backend import YOLOObjectDetector
            return YOLOObjectDetector(
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold
            )
        except Exception as e:
            print(f"[Warning] Failed to load YOLO backend ({e}). Falling back to Torchvision...")
            backend_type = "torchvision"

    if backend_type == "torchvision":
        try:
            from .torchvision_backend import TorchvisionObjectDetector
            return TorchvisionObjectDetector(
                architecture=model_name if "resnet" in model_name or "ssd" in model_name else "fasterrcnn_resnet50_fpn",
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold
            )
        except Exception as e:
            print(f"[Warning] Failed to load Torchvision backend ({e}). Falling back to OpenCV...")
            backend_type = "opencv"

    if backend_type == "opencv":
        from .opencv_backend import OpenCVFallbackDetector
        return OpenCVFallbackDetector(
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold
        )

    raise ValueError(f"Unsupported detector backend: {backend}. Choose from 'yolo', 'torchvision', 'opencv'.")
