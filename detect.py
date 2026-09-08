#!/usr/bin/env python3
"""Run the trained candy detector on an image, directory, or video.

Usage:
    uv run python detect.py path/to/image.png
    uv run python detect.py raw/images --model models/candy-yolo11s.pt --conf 0.5
"""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Detect candies with the trained YOLO11 model.")
    parser.add_argument("source", help="Image, directory, video, or camera index (e.g. 0)")
    parser.add_argument("--model", default="models/candy-yolo11s.pt", help="Path to model weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--show", action="store_true", help="Display results in a window")
    parser.add_argument("--save", action="store_true", help="Save annotated results under runs/detect/")
    args = parser.parse_args()

    model = YOLO(args.model)
    for result in model.predict(args.source, conf=args.conf, show=args.show, save=args.save, stream=True):
        detections = [
            f"{result.names[int(cls)]} ({conf:.2f})"
            for cls, conf in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())
        ]
        print(f"{result.path}: {', '.join(detections) if detections else 'no candy found'}")


if __name__ == "__main__":
    main()
