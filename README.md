# ⚡ VisionPulse AI Studio: Next-Gen Object Detection System

A production-grade, state-of-the-art **Computer Vision & Deep Learning Object Detection Studio** built with Python, YOLOv8, PyTorch, OpenCV, and Streamlit.

---

## 🌟 Key Features

1. **Unique Branding**: **VisionPulse AI Studio** with custom dark theme, gradient cards, and clean UI styling.
2. **Better Dashboard**: Tabbed interface featuring *Detection Workbench*, *Analytics & Charts*, and *Detection History*.
3. **Multi-Source Inputs**: 📁 Image Upload, 📷 Live Camera Input, and 🧪 Built-in Test Sample testing.
4. **Session Detection History**: Tracks all detections in current session with timestamp, source, latency, and breakdown.
5. **Detected-Object Count**: Real-time object count metrics, class breakdown badges, and latency tracking.
6. **Visual Confidence Charts**: Interactive Bar Charts for Confidence Score distributions and Class Count distributions.
7. **Multi-Format Downloads**: Download **Annotated Images (JPG)**, **Detection Data (CSV)**, and **Metadata (JSON)**.
8. **Clean UI & CSS**: Dark glassmorphism cards, responsive column grid, and high contrast status badges.
9. **Comprehensive Documentation**: Complete math formulas (IoU, NMS, mAP), directory architecture, and execution guide.

---

## 📁 Directory Structure

```
object_detection_project/
├── app/
│   └── app.py                     # VisionPulse AI Studio Web Dashboard
├── config/
│   └── config.yaml                # Model parameters, thresholds & display settings
├── samples/
│   ├── generate_samples.py        # Synthetic test image generator
│   └── sample_shapes.jpg          # Generated test sample image
├── src/
│   ├── models/
│   │   ├── base.py                # Abstract Base Detector & Detection dataclass
│   │   ├── detector_factory.py    # Backend Factory selector
│   │   ├── yolo_backend.py        # Ultralytics YOLOv8 backend
│   │   ├── torchvision_backend.py # PyTorch Faster R-CNN / SSD backend
│   │   ├── opencv_backend.py    # OpenCV fallback detector
│   │   └── train_lion_detector.py # Custom Lion / Wildlife training script
│   ├── pipeline/
│   │   └── inference_pipeline.py  # End-to-end detection pipeline
│   └── utils/
│       ├── bounding_box.py        # IoU, NMS, xyxy <-> xywh converters
│       ├── visualization.py       # Bounding box rendering & text badges
│       └── metrics.py             # Precision, Recall & mAP calculations
├── tests/
│   ├── test_bounding_box.py       # Unit tests for IoU and NMS math
│   └── test_models.py             # Unit tests for model backends
├── cli.py                         # Command-Line Interface (CLI) script
├── run_project.bat                # 1-Click Windows Launcher Batch Script
├── requirements.txt               # Dependencies listing
└── README.md                      # Project documentation
```

---

## 📐 Machine Learning Algorithms

### 1. Intersection over Union (IoU)
$$\text{IoU} = \frac{\text{Area}(B_p \cap B_{gt})}{\text{Area}(B_p \cup B_{gt})}$$

### 2. Non-Maximum Suppression (NMS)
Filters out redundant duplicate bounding boxes on the same object using score sorting and IoU thresholding.

---

## 🚀 Quickstart

```cmd
# 1. Navigate to project folder
cd "C:\Users\Ankit Yadav\.gemini\antigravity\scratch\object_detection_project"

# 2. Run VisionPulse AI Web Dashboard
venv\Scripts\python.exe -m streamlit run app/app.py
```
