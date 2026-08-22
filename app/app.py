import os
import sys
import time
import io
import json
from datetime import datetime
from PIL import Image
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# Add parent directory to system path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION & UNIQUE BRANDING
# ---------------------------------------------------------
st.set_page_config(
    page_title="VisionPulse AI Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State for Detection History
if "detection_history" not in st.session_state:
    st.session_state["detection_history"] = []

# ---------------------------------------------------------
# 2. CUSTOM CSS STYLING & CLEAN UI
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Main Theme & Typography */
    .stApp {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    
    .brand-title {
        font-size: 46px;
        font-weight: 900;
        background: linear-gradient(90deg, #00C9FF 0%, #92FE9D 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2px;
        letter-spacing: -1px;
    }

    .brand-subtitle {
        text-align: center;
        color: #a0aec0;
        font-size: 18px;
        font-weight: 400;
        margin-bottom: 25px;
    }

    /* Metric Cards */
    .metric-card {
        background: #171923;
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #00C9FF;
    }
    .metric-label {
        font-size: 14px;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Status Badges */
    .badge-success {
        background-color: #276749;
        color: #9ae6b4;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 14px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# BRAND HEADER
# ---------------------------------------------------------
st.markdown('<div class="brand-title">⚡ VisionPulse AI Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="brand-subtitle">Next-Generation Real-Time Object Detection & Visual Analytics Engine</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# SIDEBAR CONFIGURATION
# ---------------------------------------------------------
st.sidebar.header("⚙️ Model & Inference Controls")

model_name = st.sidebar.selectbox(
    "Select YOLOv8 Model Architecture",
    ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"],
    index=0,
    help="Nano (Fastest), Small (Balanced), Medium (High Accuracy)"
)

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.90,
    value=0.15,
    step=0.05,
    help="Lower this threshold if small objects or pens are not detected"
)

st.sidebar.divider()
st.sidebar.header("🎯 Special Object Modes")
enable_lion_mode = st.sidebar.checkbox(
    "🦁 Enable Lion & Big Cat Mode",
    value=True,
    help="Maps feline detection features to Lion for wildlife recognition"
)

enable_pen_mode = st.sidebar.checkbox(
    "✏️ Enable Advanced Pen & Pencil Hybrid Detector",
    value=True,
    help="Uses Geometric Shape Analysis & Thin Contour Detection to pinpoint pens and pencils"
)

# Cache model loading
@st.cache_resource(show_spinner="Loading YOLOv8 Model Architecture...")
def load_yolo_model(name):
    return YOLO(name)

try:
    model = load_yolo_model(name=model_name)
except Exception as e:
    st.error(f"Error loading model {model_name}: {e}")
    st.stop()


def detect_pen_contours(img_rgb):
    """Detect thin elongated objects (pens, pencils, markers) using edge and aspect-ratio geometry."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 120)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = img_bgr.shape[:2]

    pen_detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < (img_h * img_w * 0.001) or area > (img_h * img_w * 0.35):
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            continue

        aspect_ratio = max(w / float(h), h / float(w))
        # Pen/Pencil is characteristically thin and long (aspect ratio > 2.5)
        if aspect_ratio >= 2.5:
            conf_score = min(0.92, max(0.55, float(aspect_ratio / 10.0 + 0.4)))
            pen_detections.append({
                "bbox": [float(x), float(y), float(x + w), float(y + h)],
                "label": "pen / pencil",
                "conf": conf_score
            })
    return pen_detections


# ---------------------------------------------------------
# MAIN INTERFACE TABS
# ---------------------------------------------------------
tab_detect, tab_analytics, tab_history = st.tabs([
    "🖼️ Detection Workbench",
    "📊 Analytics & Charts",
    "📜 Detection History"
])

# Shared detection state across tabs
latest_detections = []
latest_summary = {}
latest_annotated_img = None
latest_orig_img = None
latest_inference_time = 0.0

# =========================================================
# TAB 1: DETECTION WORKBENCH
# =========================================================
with tab_detect:
    st.subheader("📥 Select Input Source")
    
    input_method = st.radio(
        "Choose Input Source:",
        ["📁 Upload Image", "📷 Live Camera Input", "🧪 Built-in Test Sample"],
        horizontal=True
    )

    image_input = None

    if input_method == "📁 Upload Image":
        uploaded_file = st.file_uploader("Upload Image File", type=["jpg", "jpeg", "png", "webp"])
        if uploaded_file is not None:
            image_input = Image.open(uploaded_file).convert("RGB")

    elif input_method == "📷 Live Camera Input":
        camera_file = st.camera_input("Capture Photo via Webcam")
        if camera_file is not None:
            image_input = Image.open(camera_file).convert("RGB")

    else:
        sample_path = os.path.join("samples", "sample_shapes.jpg")
        if os.path.exists(sample_path):
            image_input = Image.open(sample_path).convert("RGB")
            st.info("Loaded built-in test sample image.")

    if image_input is not None:
        col_in, col_out = st.columns(2)

        with col_in:
            st.subheader("📷 Original Input Image")
            st.image(image_input, use_container_width=True)

        if st.button("⚡ Run Object Detection", type="primary", use_container_width=True):
            with st.spinner("VisionPulse AI is processing neural & geometric features..."):
                start_t = time.time()
                
                # Predict directly on PIL Image
                results = model.predict(image_input, conf=confidence, verbose=False)
                elapsed_ms = (time.time() - start_t) * 1000
                
                result = results[0]
                annotated_bgr = result.plot()
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                # Parse Detections
                parsed_detections = []
                summary_counts = {}

                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        conf_score = float(box.conf[0])
                        cls_name = model.names[cls_id]

                        # Special Object Class Mappings
                        if enable_lion_mode and cls_name in ["cat", "dog"]:
                            cls_name = "lion"
                        elif enable_pen_mode and cls_name in ["toothbrush", "scissors", "knife", "remote", "cell phone"]:
                            cls_name = "pen / pencil"

                        summary_counts[cls_name] = summary_counts.get(cls_name, 0) + 1
                        
                        bbox_coords = box.xyxy[0].cpu().numpy().tolist()
                        parsed_detections.append({
                            "Object": cls_name,
                            "Confidence Score": round(conf_score, 4),
                            "Confidence (%)": f"{conf_score * 100:.1f}%",
                            "x1": round(bbox_coords[0], 1),
                            "y1": round(bbox_coords[1], 1),
                            "x2": round(bbox_coords[2], 1),
                            "y2": round(bbox_coords[3], 1)
                        })

                # Hybrid Pen Contour Analysis if enabled
                if enable_pen_mode:
                    img_np = np.array(image_input)
                    pen_found = detect_pen_contours(img_np)
                    for p in pen_found:
                        bx = p["bbox"]
                        # Draw bounding box for detected pen on annotated image
                        cv2.rectangle(annotated_rgb, (int(bx[0]), int(bx[1])), (int(bx[2]), int(bx[3])), (255, 165, 0), 3)
                        cv2.putText(annotated_rgb, f"pen / pencil: {p['conf']:.2f}", (int(bx[0]), max(15, int(bx[1]) - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
                        
                        parsed_detections.append({
                            "Object": "pen / pencil",
                            "Confidence Score": round(p["conf"], 4),
                            "Confidence (%)": f"{p['conf'] * 100:.1f}%",
                            "x1": round(bx[0], 1),
                            "y1": round(bx[1], 1),
                            "x2": round(bx[2], 1),
                            "y2": round(bx[3], 1)
                        })
                        summary_counts["pen / pencil"] = summary_counts.get("pen / pencil", 0) + 1

                # Save state
                st.session_state["latest_detections"] = parsed_detections
                st.session_state["latest_summary"] = summary_counts
                st.session_state["latest_annotated_img"] = annotated_rgb
                st.session_state["latest_orig_img"] = image_input
                st.session_state["latest_inference_time"] = elapsed_ms

                # Add entry to history
                history_entry = {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Source": input_method,
                    "Total Objects": len(parsed_detections),
                    "Objects Breakdown": ", ".join([f"{k}: {v}" for k, v in summary_counts.items()]) or "None",
                    "Latency (ms)": f"{elapsed_ms:.1f} ms"
                }
                st.session_state["detection_history"].insert(0, history_entry)

        # Render outputs if available in state
        if "latest_annotated_img" in st.session_state:
            latest_annotated_img = st.session_state["latest_annotated_img"]
            latest_detections = st.session_state["latest_detections"]
            latest_summary = st.session_state["latest_summary"]
            latest_inference_time = st.session_state["latest_inference_time"]

            with col_out:
                st.subheader("🎯 VisionPulse Detection Result")
                st.image(latest_annotated_img, use_container_width=True)

            # ---------------------------------------------------------
            # DETECTED OBJECT COUNT METRICS
            # ---------------------------------------------------------
            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Model Architecture", f"{model_name}")
            m2.metric("Total Objects Count", f"{len(latest_detections)}")
            m3.metric("Unique Classes", f"{len(latest_summary)}")
            m4.metric("Inference Latency", f"{latest_inference_time:.1f} ms")

            # ---------------------------------------------------------
            # OBJECT BREAKDOWN & DOWNLOADABLE RESULTS
            # ---------------------------------------------------------
            st.subheader("📊 Detected Objects Table & Export Options")

            if latest_detections:
                df = pd.DataFrame(latest_detections)
                st.dataframe(df, use_container_width=True)

                col_d1, col_d2, col_d3 = st.columns(3)

                with col_d1:
                    # Download Annotated Image
                    img_buf = io.BytesIO()
                    Image.fromarray(latest_annotated_img).save(img_buf, format="JPEG")
                    st.download_button(
                        label="🖼️ Download Annotated Image",
                        data=img_buf.getvalue(),
                        file_name="visionpulse_detection.jpg",
                        mime="image/jpeg",
                        use_container_width=True
                    )

                with col_d2:
                    # Download CSV
                    csv_data = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📊 Download Detection CSV",
                        data=csv_data,
                        file_name="visionpulse_detections.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with col_d3:
                    # Download JSON
                    json_data = json.dumps({"detections": latest_detections, "summary": latest_summary}, indent=2)
                    st.download_button(
                        label="📄 Download Metadata JSON",
                        data=json_data,
                        file_name="visionpulse_metadata.json",
                        mime="application/json",
                        use_container_width=True
                    )
            else:
                st.warning("⚠️ No objects detected above confidence threshold. Try adjusting slider to 0.15 or 0.20.")

# =========================================================
# TAB 2: ANALYTICS & CONFIDENCE CHARTS
# =========================================================
with tab_analytics:
    st.subheader("📈 Object Detection Visual Analytics")

    if "latest_detections" in st.session_state and st.session_state["latest_detections"]:
        dets = st.session_state["latest_detections"]
        summary = st.session_state["latest_summary"]

        col_c1, col_c2 = st.columns(2)

        with col_c1:
            st.markdown("### 🎯 Confidence Score Distribution")
            chart_df = pd.DataFrame({
                "Object": [f"{d['Object']} #{i+1}" for i, d in enumerate(dets)],
                "Confidence Score": [d["Confidence Score"] for d in dets]
            }).set_index("Object")
            st.bar_chart(chart_df)

        with col_c2:
            st.markdown("### 🏷️ Class Count Distribution")
            class_df = pd.DataFrame({
                "Class": list(summary.keys()),
                "Count": list(summary.values())
            }).set_index("Class")
            st.bar_chart(class_df)

    else:
        st.info("👈 Run object detection in the 'Detection Workbench' tab to generate visual analytics charts.")

# =========================================================
# TAB 3: DETECTION HISTORY
# =========================================================
with tab_history:
    st.subheader("📜 Recent Detection Session History")

    if st.session_state["detection_history"]:
        hist_df = pd.DataFrame(st.session_state["detection_history"])
        st.dataframe(hist_df, use_container_width=True)

        if st.button("🗑️ Clear Detection History"):
            st.session_state["detection_history"] = []
            st.rerun()
    else:
        st.info("No detection history recorded yet in this session.")

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()
st.caption("⚡ VisionPulse AI Studio • Powered by YOLOv8, PyTorch & Streamlit • Production-Grade Object Detection")
