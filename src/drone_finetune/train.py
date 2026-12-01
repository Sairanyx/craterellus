"""
Teaches a copy of the YOLO model the room where we demo
Starts from best.pt and trains a little more on the forest photos plus the extra drone frames
Saves models/yolo/best_drone.pt which only the drone and webcam view use
The Gradio app and the report keep using best.pt

Run from the repo root after build_dataset.py
uv run src/drone_finetune/train.py
"""

import shutil
from pathlib import Path

from ultralytics import YOLO

START = Path("models/yolo/best.pt")
DATA = Path("dataset/yolo_drone/data.yaml")
OUT = Path("models/yolo/best_drone.pt")

model = YOLO(START)
model.train(
    data=str(DATA),
    imgsz=960,              # same as the drone view
    epochs=30,
    patience=10,            # stop early when val stops improving
    optimizer="AdamW",
    lr0=0.0005,             # small steps so it keeps what it knows about the forest
    batch=8,                # fits the 6 GB GPU at 960
    seed=0,
    project="runs/drone",
    name="finetune",
    exist_ok=True,
)

best = Path(model.trainer.save_dir) / "weights" / "best.pt"   # where Ultralytics really saved it
shutil.copy(best, OUT)
print(f"Saved {OUT}")

# Quick check on the forest val photos that it still finds mushrooms there

for name, weights in [("before", START), ("after", OUT)]:
    metrics = YOLO(weights).val(data="dataset/yolo/data.yaml", split="val", imgsz=960, verbose=False)
    print(f"{name}  forest val mAP50 {metrics.box.map50:.3f}  precision {metrics.box.mp:.3f}  recall {metrics.box.mr:.3f}")
