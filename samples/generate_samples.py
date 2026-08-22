"""Script to generate synthetic sample images with shapes and objects for testing."""

import os
import cv2
import numpy as np


def generate_sample_images(output_dir: str = "samples"):
    """Generate clean sample images containing shapes, text, and synthetic objects."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Create a synthetic multi-object image (640x640)
    img = np.full((640, 640, 3), (240, 240, 240), dtype=np.uint8)

    # Add background texture/grid
    for x in range(0, 640, 40):
        cv2.line(img, (x, 0), (x, 640), (220, 220, 220), 1)
    for y in range(0, 640, 40):
        cv2.line(img, (0, y), (640, y), (220, 220, 220), 1)

    # Draw Rectangle 1 (Blue Box)
    cv2.rectangle(img, (50, 80), (220, 250), (255, 100, 0), -1)
    cv2.rectangle(img, (50, 80), (220, 250), (0, 0, 0), 2)
    cv2.putText(img, "BOX 1", (70, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Draw Circle 1 (Red Circle)
    cv2.circle(img, (450, 160), 80, (50, 50, 220), -1)
    cv2.circle(img, (450, 160), 80, (0, 0, 0), 2)
    cv2.putText(img, "CIRCLE", (410, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Draw Triangle (Green Triangle)
    pts = np.array([[320, 320], [220, 500], [420, 500]], np.int32)
    cv2.fillPoly(img, [pts], (50, 180, 50))
    cv2.polylines(img, [pts], True, (0, 0, 0), 2)
    cv2.putText(img, "TRIANGLE", (280, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Draw Small Box 2 (Yellow Box)
    cv2.rectangle(img, (480, 420), (600, 540), (0, 220, 255), -1)
    cv2.rectangle(img, (480, 420), (600, 540), (0, 0, 0), 2)
    cv2.putText(img, "TARGET", (495, 485), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    sample_path = os.path.join(output_dir, "sample_shapes.jpg")
    cv2.imwrite(sample_path, img)
    print(f"Generated sample image at: {os.path.abspath(sample_path)}")
    return sample_path


if __name__ == "__main__":
    generate_sample_images()
