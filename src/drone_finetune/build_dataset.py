"""
Builds dataset/yolo_drone from the normal YOLO dataset plus the extra drone frames
The forest photos keep their train val and test split
Each extra video gives its first 80% of frames to train and the last 20% to val
The test split stays the forest test photos only

Run from the repo root after extract_frames.py
uv run src/drone_finetune/build_dataset.py
"""

import shutil
from pathlib import Path

FOREST = Path("dataset/yolo")
EXTRA = Path("dataset/drone_extra")
OUT = Path("dataset/yolo_drone")
TRAIN_SHARE = 0.8

if OUT.exists():
    shutil.rmtree(OUT)                       # start fresh every time

counts = {"train": 0, "val": 0, "test": 0}

# 1. Forest photos as links so nothing is copied twice

for split in ["train", "val", "test"]:
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)
    for image in (FOREST / "images" / split).glob("*.jpg"):
        (OUT / "images" / split / image.name).symlink_to(image.resolve())
        label = FOREST / "labels" / split / (image.stem + ".txt")
        shutil.copy(label, OUT / "labels" / split / label.name)
        counts[split] += 1

# 2. Extra frames per video split in time so near identical frames stay together

extra = {"train": 0, "val": 0}
for folder in sorted((EXTRA / "images").glob("*")):
    frames = sorted(folder.glob("*.jpg"))
    cut = round(len(frames) * TRAIN_SHARE)
    for n, image in enumerate(frames):
        split = "train" if n < cut else "val"
        label = EXTRA / "labels" / folder.name / (image.stem + ".txt")
        if not label.exists():
            continue                         # a deleted label means the frame was thrown out
        shutil.copy(image, OUT / "images" / split / image.name)
        shutil.copy(label, OUT / "labels" / split / label.name)
        extra[split] += 1

(OUT / "data.yaml").write_text(
    f"path: {OUT.resolve()}\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
    "  0: suppilovahvero\n"
)

print(f"Forest photos  train {counts['train']}  val {counts['val']}  test {counts['test']}")
print(f"Extra frames   train {extra['train']}  val {extra['val']}")
print(f"Saved {OUT / 'data.yaml'}")
