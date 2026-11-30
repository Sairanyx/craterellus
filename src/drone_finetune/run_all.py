"""
Runs the whole drone fine-tune with one command
1. Cuts frames from every video in dataset/drone_extra/videos/
   Videos with "mushroom" in the name get boxes from the model (--auto) and all others get empty labels (--empty)
   Videos that were cut before are skipped so fixed labels are kept
2. Builds dataset/yolo_drone
3. Trains models/yolo/best_drone.pt

Run from the repo root
uv run src/drone_finetune/run_all.py
"""

import subprocess
import sys
from pathlib import Path

VIDEOS = Path("dataset/drone_extra/videos")
IMAGES = Path("dataset/drone_extra/images")
HERE = Path("src/drone_finetune")


def run(*args):
    """Runs one of the scripts and stops everything if it fails"""
    subprocess.run([sys.executable, *map(str, args)], check=True)


videos = sorted(v for v in VIDEOS.glob("*") if v.suffix.lower() in (".mp4", ".mov"))
if not videos:
    sys.exit(f"No videos in {VIDEOS}")

# 1. Frames

for video in videos:
    if (IMAGES / video.stem).exists():
        print(f"{video.name}: already cut so skipped")
        continue
    mode = "--auto" if "mushroom" in video.stem.lower() else "--empty"
    print(f"{video.name}: cutting frames with {mode}")
    run(HERE / "extract_frames.py", video, mode)

# 2. Dataset and 3. training

run(HERE / "build_dataset.py")
run(HERE / "train.py")
