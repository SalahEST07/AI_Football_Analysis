"""
YOLOv8 Training Script — Football Player Detection
====================================================
Trains a YOLOv8 model to detect:
  0: ball
  1: goalkeeper
  2: player
  3: referee

Usage
-----
  Basic training:
    python train_yolo.py

  Custom settings:
    python train_yolo.py --epochs 150 --batch 8 --img-size 1280 --model yolov8s.pt

  Resume interrupted training:
    python train_yolo.py --resume

  Evaluate only (skip training):
    python train_yolo.py --eval-only --weights runs/detect/football_detect/weights/best.pt

  Export model:
    python train_yolo.py --export --weights runs/detect/football_detect/weights/best.pt --export-format onnx
"""

import argparse
import os
import sys
from pathlib import Path

from ultralytics import YOLO


# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"
DEFAULT_MODEL = ROOT_DIR / "yolov8n.pt"       # pre-downloaded nano weights
PROJECT_NAME = "runs/detect"
EXPERIMENT_NAME = "football_detect"

CLASS_NAMES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 for football player detection"
    )

    # ── Model ───────────────────────────────
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL),
        help="Path to YOLOv8 pretrained weights or model config "
             "(default: yolov8n.pt in project root)",
    )

    # ── Training hyper-parameters ───────────
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs (default: 100)")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size — use -1 for auto-batch (default: 16)")
    parser.add_argument("--img-size", type=int, default=640,
                        help="Input image size in pixels (default: 640)")
    parser.add_argument("--lr0", type=float, default=0.01,
                        help="Initial learning rate (default: 0.01)")
    parser.add_argument("--lrf", type=float, default=0.01,
                        help="Final OneCycleLR learning rate fraction (default: 0.01)")
    parser.add_argument("--optimizer", type=str, default="auto",
                        choices=["SGD", "Adam", "AdamW", "auto"],
                        help="Optimizer (default: auto)")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early-stopping patience in epochs (default: 20)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Dataloader workers (default: 4)")

    # ── Data augmentation ───────────────────
    parser.add_argument("--augment", action="store_true", default=True,
                        help="Enable default augmentation (enabled by default)")
    parser.add_argument("--mosaic", type=float, default=1.0,
                        help="Mosaic augmentation probability (default: 1.0)")
    parser.add_argument("--mixup", type=float, default=0.1,
                        help="MixUp augmentation probability (default: 0.1)")
    parser.add_argument("--hsv-h", type=float, default=0.015,
                        help="HSV-Hue augmentation range (default: 0.015)")
    parser.add_argument("--hsv-s", type=float, default=0.7,
                        help="HSV-Saturation augmentation range (default: 0.7)")
    parser.add_argument("--hsv-v", type=float, default=0.4,
                        help="HSV-Value augmentation range (default: 0.4)")
    parser.add_argument("--degrees", type=float, default=0.0,
                        help="Rotation augmentation degrees (default: 0.0)")
    parser.add_argument("--translate", type=float, default=0.1,
                        help="Translation augmentation fraction (default: 0.1)")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="Scale augmentation range (default: 0.5)")
    parser.add_argument("--fliplr", type=float, default=0.5,
                        help="Horizontal flip probability (default: 0.5)")
    parser.add_argument("--flipud", type=float, default=0.0,
                        help="Vertical flip probability (default: 0.0)")

    # ── Run modes ───────────────────────────
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from last checkpoint")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training; only evaluate a trained model")
    parser.add_argument("--export", action="store_true",
                        help="Export the model after training / evaluation")
    parser.add_argument("--export-format", type=str, default="onnx",
                        choices=["onnx", "torchscript", "engine", "coreml",
                                 "tflite", "openvino"],
                        help="Export format (default: onnx)")
    parser.add_argument("--weights", type=str, default=None,
                        help="Path to trained weights for eval / export")

    # ── Output ──────────────────────────────
    parser.add_argument("--project", type=str, default=PROJECT_NAME,
                        help="Project directory for saving results")
    parser.add_argument("--name", type=str, default=EXPERIMENT_NAME,
                        help="Experiment / run name")
    parser.add_argument("--exist-ok", action="store_true",
                        help="Overwrite existing experiment folder")

    # ── Device ──────────────────────────────
    parser.add_argument("--device", type=str, default="",
                        help="Device: '' for auto, 'cpu', '0', '0,1', etc.")

    return parser.parse_args()


# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────
def train(args):
    """Run the YOLOv8 training loop."""
    print("\n" + "=" * 60)
    print("  YOLOv8 Football Detection — Training")
    print("=" * 60)
    print(f"  Model weights : {args.model}")
    print(f"  Dataset config: {DATA_YAML}")
    print(f"  Classes        : {CLASS_NAMES}")
    print(f"  Epochs         : {args.epochs}")
    print(f"  Batch size     : {args.batch}")
    print(f"  Image size     : {args.img_size}")
    print(f"  Device         : {args.device or 'auto'}")
    print("=" * 60 + "\n")

    # Validate dataset path
    if not DATA_YAML.exists():
        sys.exit(f"❌  data.yaml not found at {DATA_YAML}")

    # Load model
    if args.resume:
        # When resuming, point to the last checkpoint
        last_ckpt = (
            Path(args.project) / args.name / "weights" / "last.pt"
        )
        if not last_ckpt.exists():
            sys.exit(f"❌  Cannot resume — checkpoint not found: {last_ckpt}")
        model = YOLO(str(last_ckpt))
        print(f"⏩  Resuming from {last_ckpt}\n")
    else:
        model = YOLO(args.model)

    # Train
    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.img_size,
        lr0=args.lr0,
        lrf=args.lrf,
        optimizer=args.optimizer,
        patience=args.patience,
        workers=args.workers,
        device=args.device if args.device else None,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
        pretrained=True,
        # Augmentation
        augment=args.augment,
        mosaic=args.mosaic,
        mixup=args.mixup,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        fliplr=args.fliplr,
        flipud=args.flipud,
        # Logging / saving
        save=True,
        save_period=10,         # save checkpoint every 10 epochs
        plots=True,             # generate training plots
        verbose=True,
        resume=args.resume,
    )

    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"\n✅  Training complete! Best weights saved to: {best_weights}\n")
    return best_weights


# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────
def evaluate(weights_path: str):
    """Evaluate model on the validation and test sets."""
    print("\n" + "=" * 60)
    print("  YOLOv8 Football Detection — Evaluation")
    print("=" * 60 + "\n")

    model = YOLO(weights_path)

    # Validation set
    print("📊  Validating on validation set …")
    val_metrics = model.val(data=str(DATA_YAML), split="val")
    print(f"   mAP50      : {val_metrics.box.map50:.4f}")
    print(f"   mAP50-95   : {val_metrics.box.map:.4f}")

    # Per-class metrics
    print("\n   Per-class AP50:")
    for cls_id, cls_name in CLASS_NAMES.items():
        try:
            ap = val_metrics.box.ap50[cls_id]
            print(f"     {cls_name:12s}: {ap:.4f}")
        except (IndexError, AttributeError):
            print(f"     {cls_name:12s}: N/A")

    # Test set (if it exists)
    test_images = DATASET_DIR / "test" / "images"
    if test_images.exists() and any(test_images.iterdir()):
        print("\n📊  Validating on test set …")
        test_metrics = model.val(data=str(DATA_YAML), split="test")
        print(f"   mAP50      : {test_metrics.box.map50:.4f}")
        print(f"   mAP50-95   : {test_metrics.box.map:.4f}")

    print("\n✅  Evaluation complete!\n")


# ──────────────────────────────────────────────
# Export
# ──────────────────────────────────────────────
def export_model(weights_path: str, fmt: str = "onnx"):
    """Export model to the specified format."""
    print(f"\n📦  Exporting model to {fmt.upper()} …")
    model = YOLO(weights_path)
    export_path = model.export(format=fmt)
    print(f"✅  Exported to: {export_path}\n")
    return export_path


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    args = parse_args()

    # Determine weights path
    weights = args.weights

    if not args.eval_only:
        # ── Train ───────────────────────────
        best_weights = train(args)
        weights = str(best_weights)

    if weights is None:
        sys.exit("❌  No weights specified. Use --weights <path> with --eval-only")

    # ── Evaluate ────────────────────────────
    evaluate(weights)

    # ── Export (optional) ───────────────────
    if args.export:
        export_model(weights, args.export_format)

    print("🏁  All done!")


if __name__ == "__main__":
    main()
