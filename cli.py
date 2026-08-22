"""Command Line Interface (CLI) for Machine Learning Object Detection Project."""

import argparse
import os
import sys
import json
from src.pipeline.inference_pipeline import ObjectDetectionPipeline
from src.utils.metrics import calculate_precision_recall
from samples.generate_samples import generate_sample_images


def load_config(config_path: str = "config/config.yaml"):
    """Load configuration from YAML file."""
    if os.path.exists(config_path):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except ImportError:
            pass
    return {}


def main():
    parser = argparse.ArgumentParser(
        description="Machine Learning Object Detection CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # --- Command: detect ---
    detect_parser = subparsers.add_parser("detect", help="Run object detection on image or video")
    detect_parser.add_argument("--source", type=str, required=True, help="Path to input image or video file")
    detect_parser.add_argument("--backend", type=str, default="yolo", choices=["yolo", "torchvision", "opencv"], help="Model backend")
    detect_parser.add_argument("--model-name", type=str, default="yolov8n.pt", help="Model weights or architecture name")
    detect_parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    detect_parser.add_argument("--iou", type=float, default=0.45, help="IoU NMS threshold")
    detect_parser.add_argument("--output", type=str, default=None, help="Path to save output annotated image/video")
    detect_parser.add_argument("--save-json", action="store_true", help="Save detection JSON metadata")

    # --- Command: generate-samples ---
    subparsers.add_parser("generate-samples", help="Generate synthetic sample images for testing")

    # --- Command: evaluate ---
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate detection metrics (Precision, Recall, F1)")
    eval_parser.add_argument("--preds", type=str, required=True, help="JSON file containing predictions")
    eval_parser.add_argument("--gts", type=str, required=True, help="JSON file containing ground truth annotations")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "generate-samples":
        path = generate_sample_images()
        print(f"Sample images created at: {path}")

    elif args.command == "detect":
        if not os.path.exists(args.source):
            print(f"Error: Source file '{args.source}' does not exist.")
            sys.exit(1)

        print(f"Initializing '{args.backend}' detector engine...")
        pipeline = ObjectDetectionPipeline(
            backend=args.backend,
            model_name=args.model_name,
            confidence_threshold=args.conf,
            iou_threshold=args.iou
        )

        out_path = args.output
        if not out_path:
            base, ext = os.path.splitext(args.source)
            out_path = f"{base}_detected{ext}"

        ext = os.path.splitext(args.source)[1].lower()
        if ext in [".mp4", ".avi", ".mov", ".mkv"]:
            print(f"Processing video: {args.source}")
            res = pipeline.process_video(args.source, out_path)
            print(f"Video detection complete! Output saved to: {res['output_video']}")
        else:
            print(f"Processing image: {args.source}")
            res = pipeline.process_image(args.source, output_path=out_path, save_json=args.save_json)
            print(f"\nDetection Summary:")
            print(f"- Total objects detected: {len(res['detections'])}")
            print(f"- Breakdown: {res['summary']}")
            print(f"- Saved output to: {os.path.abspath(out_path)}")

    elif args.command == "evaluate":
        with open(args.preds, "r") as f:
            preds = json.load(f).get("detections", [])
        with open(args.gts, "r") as f:
            gts = json.load(f).get("ground_truth", [])

        metrics = calculate_precision_recall(preds, gts)
        print("\nEvaluation Metrics:")
        print(f"- Precision: {metrics['precision']:.4f}")
        print(f"- Recall:    {metrics['recall']:.4f}")
        print(f"- F1 Score:  {metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
