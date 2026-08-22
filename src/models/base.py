"""Abstract base class and data structures for Object Detection backends."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Union
import numpy as np


@dataclass
class Detection:
    """Dataclass representing a single detected object."""
    bbox: List[float]  # [x1, y1, x2, y2]
    class_id: int
    label: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert detection instance to dictionary."""
        return asdict(self)


class BaseObjectDetector(ABC):
    """Abstract Base Class interface for all object detection backends."""

    def __init__(self, confidence_threshold: float = 0.45, iou_threshold: float = 0.45):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

    @abstractmethod
    def predict(self, image: Union[np.ndarray, str]) -> List[Detection]:
        """Run object detection on an image input (numpy BGR array or file path).

        Args:
            image: OpenCV BGR image array or path to image file

        Returns:
            List[Detection]: List of detected objects
        """
        pass

    @abstractmethod
    def get_supported_classes(self) -> Dict[int, str]:
        """Return class ID to class name mapping."""
        pass
