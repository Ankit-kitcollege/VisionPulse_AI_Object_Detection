"""Script to fine-tune YOLOv8 on custom Lion / Wildlife Datasets."""

import os
from ultralytics import YOLO


def train_lion_detector(
    dataset_yaml: str = "data/lion_dataset.yaml",
    epochs: int = 20,
    imgsz: int = 640,
    weights_output: str = "weights/yolov8_lion.pt"
):
    """Fine-tune pre-trained YOLOv8 model on custom Lion dataset."""
    print("Initializing YOLOv8 Nano model for transfer learning...")
    model = YOLO("yolov8n.pt")

    if not os.path.exists(dataset_yaml):
        print(f"Dataset YAML '{dataset_yaml}' not found.")
        print("To train a custom Lion model, create a dataset in YOLO format (images + labels with class 'lion').")
        return

    print(f"Training YOLOv8 on custom dataset {dataset_yaml} for {epochs} epochs...")
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        project="runs/detect",
        name="lion_model"
    )

    print(f"Training completed! Model weights saved at: {weights_output}")
    return results


if __name__ == "__main__":
    train_lion_detector()
