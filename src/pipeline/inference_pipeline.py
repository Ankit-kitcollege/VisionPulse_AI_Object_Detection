"""End-to-End Object Detection Inference Pipeline."""

import os
import json
from typing import List, Dict, Any, Union, Optional
import cv2
import numpy as np
import pandas as pd
from ..models.detector_factory import create_detector
from ..models.base import BaseObjectDetector, Detection
from ..utils.visualization import draw_detections


class ObjectDetectionPipeline:
    """High-level Pipeline orchestrating object detection on images and video streams."""

    def __init__(
        self,
        backend: str = "yolo",
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        detector: Optional[BaseObjectDetector] = None
    ):
        if detector is not None:
            self.detector = detector
        else:
            self.detector = create_detector(
                backend=backend,
                model_name=model_name,
                confidence_threshold=confidence_threshold,
                iou_threshold=iou_threshold
            )

    def process_image(
        self,
        image_input: Union[str, np.ndarray],
        output_path: Optional[str] = None,
        save_json: bool = False
    ) -> Dict[str, Any]:
        """Process a single image through detection and rendering pipeline.

        Args:
            image_input: File path to image or OpenCV BGR numpy array
            output_path: Path to save output annotated image
            save_json: Whether to save detection metadata to JSON file

        Returns:
            Dict[str, Any]: {
                'annotated_image': np.ndarray,
                'detections': List[Dict],
                'summary': Dict[str, int]
            }
        """
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            img_bgr = cv2.imread(image_input)
            if img_bgr is None:
                raise ValueError(f"Failed to read image: {image_input}")
        else:
            img_bgr = image_input.copy()

        # Run model inference
        raw_detections: List[Detection] = self.detector.predict(img_bgr)
        detection_dicts = [d.to_dict() for d in raw_detections]

        # Draw bounding boxes and annotations
        annotated_img = draw_detections(
            image=img_bgr,
            detections=detection_dicts,
            line_thickness=2,
            font_scale=0.6,
            show_confidence=True,
            show_labels=True
        )

        # Count object statistics
        summary = {}
        for d in detection_dicts:
            label = d["label"]
            summary[label] = summary.get(label, 0) + 1

        # Save annotated output if path provided
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            cv2.imwrite(output_path, annotated_img)

            if save_json:
                json_path = os.path.splitext(output_path)[0] + "_detections.json"
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump({"detections": detection_dicts, "summary": summary}, f, indent=2)

        return {
            "annotated_image": annotated_img,
            "detections": detection_dicts,
            "summary": summary
        }

    def process_video(
        self,
        video_path: str,
        output_path: str,
        display_progress: bool = True
    ) -> Dict[str, Any]:
        """Process video file frame-by-frame and save output video."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        total_detections_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            result = self.process_image(frame)
            out.write(result["annotated_image"])
            total_detections_count += len(result["detections"])
            frame_count += 1

            if display_progress and total_frames > 0 and frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames ({frame_count/total_frames*100:.1f}%)")

        cap.release()
        out.release()

        return {
            "output_video": output_path,
            "processed_frames": frame_count,
            "total_detections": total_detections_count
        }

    def detections_to_dataframe(self, detections: List[Dict[str, Any]]) -> pd.DataFrame:
        """Convert list of detection dictionaries to Pandas DataFrame."""
        if not detections:
            return pd.DataFrame(columns=["label", "confidence", "x1", "y1", "x2", "y2"])

        records = []
        for d in detections:
            bbox = d["bbox"]
            records.append({
                "label": d["label"],
                "confidence": round(d["confidence"], 4),
                "x1": round(bbox[0], 2),
                "y1": round(bbox[1], 2),
                "x2": round(bbox[2], 2),
                "y2": round(bbox[3], 2),
            })
        return pd.DataFrame(records)
