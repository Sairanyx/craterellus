"""
Evaluate a trained YOLO on the held-out TEST split and produce the report deliverables.

Training/validation picked the model (yolo11s). This script reports the honest
final numbers on the test split the model never saw, and saves the qualitative
evidence the rubric asks for.

Run build_folders.py first (so dataset/yolo/ exists) and train.py (so a model exists).

Examples (run from the repo root):
    uv run src/yolo/predict.py                                   # eval models/yolo/best.pt on test
    uv run src/yolo/predict.py --model runs/yolo/yolo11s/weights/best.pt
    uv run src/yolo/predict.py --split val                       # re-check the val numbers instead

Writes to results/yolo/<name>/ (tracked in git — these are the deliverables):
  - test_metrics.json         precision / recall / mAP@50 / mAP@50-95 on the test split
  - confusion_matrix.png      (+ normalized), PR_curve.png, P/R/F1 curves
  - predictions/              test images with predicted boxes drawn, for the report/demo
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path


DATA = "dataset/yolo/data.yaml"
PROJECT = "results/yolo"


def git_commit() -> str:
    """Short commit hash, so results can be tied to the exact code. '' if unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return ""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="models/yolo/best.pt",
                   help="trained weights to evaluate")
    p.add_argument("--data", default=DATA)
    p.add_argument("--split", default="test", choices=["test", "val", "train"],
                   help="which split to evaluate on (default: the held-out test split)")
    p.add_argument("--imgsz", type=int, default=960,
                   help="must match training; the mushrooms are tiny")
    p.add_argument("--device", default="0",
                   help="'0' for the first GPU, 'cpu' to force CPU")
    p.add_argument("--conf", type=float, default=0.25,
                   help="confidence threshold for the saved annotated images (not for mAP)")
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--name", default="test_eval",
                   help="output folder name under results/yolo/")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"{args.data} not found — run: uv run src/split/build_folders.py")
    if not Path(args.model).exists():
        raise SystemExit(f"{args.model} not found — train a model first (src/yolo/train.py)")

    # Absolute, so Ultralytics writes exactly here and does not nest the output
    # under its own runs/ directory (it does that for a relative project path).
    args.project = str(Path(args.project).resolve())

    import torch
    import ultralytics
    from ultralytics import YOLO

    device = args.device
    if device != "cpu" and not torch.cuda.is_available():
        print("CUDA not available — falling back to CPU.")
        device = "cpu"

    print("=" * 60)
    print(f"Evaluating {args.model} on the '{args.split}' split")
    print("=" * 60)

    model = YOLO(args.model)

    # --- Metrics: the honest final numbers on the untouched split. ---------
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        plots=True,          # confusion matrix, PR/P/R/F1 curves
    )
    run_dir = Path(metrics.save_dir)

    box = metrics.box
    summary = {
        "precision": round(float(box.mp), 4),       # mean precision
        "recall": round(float(box.mr), 4),          # mean recall
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
    }

    # --- Qualitative evidence: draw predicted boxes on the test images. ----
    model.predict(
        source=str(Path(args.data).parent / f"images/{args.split}"),
        imgsz=args.imgsz,
        device=device,
        conf=args.conf,
        save=True,
        project=args.project,
        name=f"{args.name}/predictions",
        exist_ok=True,
        verbose=False,
    )

    # --- Reproducibility stamp + the numbers, written next to the plots. ---
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "model": args.model,
        "split": args.split,
        "imgsz": args.imgsz,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device != "cpu" else "cpu",
        "conf_for_images": args.conf,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "metrics": summary,
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(info, indent=2))

    print("\n" + "=" * 60)
    print(f"RESULTS on the '{args.split}' split")
    print("=" * 60)
    print(f"  precision   {summary['precision']:.3f}")
    print(f"  recall      {summary['recall']:.3f}")
    print(f"  mAP@50      {summary['mAP50']:.3f}")
    print(f"  mAP@50-95   {summary['mAP50_95']:.3f}")
    print("=" * 60)
    print(f"metrics json : {run_dir / 'test_metrics.json'}")
    print(f"plots        : {run_dir}/  (confusion_matrix.png, PR_curve.png, ...)")
    print(f"annotated    : {run_dir / 'predictions'}/")


if __name__ == "__main__":
    main()
