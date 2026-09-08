#!/usr/bin/env python3
"""Validate one or more models on the validation split and print a comparison table.

Usage:
    uv run python compare_models.py models/candy-yolo11s.pt models/candy-yolo11m.pt
"""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Compare YOLO models on the validation split.")
    parser.add_argument("models", nargs="+", help="Model weight files to compare")
    parser.add_argument("--data", default="data.yaml", help="Dataset yaml (default: data.yaml)")
    parser.add_argument("--device", default="cpu", help="Device: cpu, mps, 0, ...")
    args = parser.parse_args()

    rows = []
    for path in args.models:
        metrics = YOLO(path).val(data=args.data, device=args.device, plots=False, verbose=False)
        rows.append((path, metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map))

    print(f"\n{'Model':<40} {'Precision':>10} {'Recall':>8} {'mAP50':>8} {'mAP50-95':>9}")
    for path, p, r, m50, m in rows:
        print(f"{path:<40} {p:>10.3f} {r:>8.3f} {m50:>8.3f} {m:>9.3f}")


if __name__ == "__main__":
    main()
