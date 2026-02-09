#!/usr/bin/env python3
"""Split a dataset of images and YOLO labels into train/validation folders.

Usage:
    python train_val_split.py --datapath raw --train_pct 0.8

Expects datapath to contain images/ and labels/ subdirectories.
Creates data/train/{images,labels} and data/validation/{images,labels}.
"""

import argparse
import os
import random
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Split images and labels into train/validation sets."
    )
    parser.add_argument(
        "--datapath",
        required=True,
        help="Path to data folder containing images/ and labels/ subdirectories",
    )
    parser.add_argument(
        "--train_pct",
        type=float,
        default=0.8,
        help="Fraction of images for training (default: 0.8)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible splits (default: 42)",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.datapath):
        print(f"Error: directory '{args.datapath}' not found.")
        sys.exit(1)
    if not 0.01 <= args.train_pct <= 0.99:
        print("Error: --train_pct must be between 0.01 and 0.99.")
        sys.exit(1)

    input_image_path = os.path.join(args.datapath, "images")
    input_label_path = os.path.join(args.datapath, "labels")

    if not os.path.isdir(input_image_path):
        print(f"Error: images directory '{input_image_path}' not found.")
        sys.exit(1)

    # Output directories
    base = os.path.dirname(os.path.abspath(__file__))
    dirs = {
        "train_img": os.path.join(base, "data", "train", "images"),
        "train_lbl": os.path.join(base, "data", "train", "labels"),
        "val_img": os.path.join(base, "data", "validation", "images"),
        "val_lbl": os.path.join(base, "data", "validation", "labels"),
    }

    # Clean and recreate output directories
    for d in dirs.values():
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    # Get all image files
    images = sorted(Path(input_image_path).glob("*"))
    images = [p for p in images if p.is_file()]
    print(f"Total images: {len(images)}")

    # Shuffle and split
    random.seed(args.seed)
    random.shuffle(images)
    train_count = int(len(images) * args.train_pct)
    train_images = images[:train_count]
    val_images = images[train_count:]

    print(f"Train: {len(train_images)}, Validation: {len(val_images)}")

    # Copy files
    for split_key, split_images in [("train", train_images), ("val", val_images)]:
        img_dir = dirs[f"{split_key}_img"]
        lbl_dir = dirs[f"{split_key}_lbl"]

        for img_path in split_images:
            shutil.copy2(img_path, os.path.join(img_dir, img_path.name))
            label_path = os.path.join(input_label_path, img_path.stem + ".txt")
            if os.path.exists(label_path):
                shutil.copy2(label_path, os.path.join(lbl_dir, img_path.stem + ".txt"))

    print("Done!")


if __name__ == "__main__":
    main()
