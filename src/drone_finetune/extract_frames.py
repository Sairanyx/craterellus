"""
Cuts frames from a phone or drone video so YOLO can learn the room where we demo
Videos without mushrooms (classroom) get empty label files so YOLO learns that nothing is there
Videos with mushrooms (terrarium) get boxes from the current model that we check by hand

Run from the repo root
uv run src/drone_finetune/extract_frames.py path/to/classroom.mp4 --empty
uv run src/drone_finetune/extract_frames.py path/to/terrarium.mp4 --auto

Frames go to dataset/drone_extra/images/<video name>/ and labels to dataset/drone_extra/labels/<video name>/
With --auto a copy with the boxes drawn goes to dataset/drone_extra/review/<video name>/ to check
"""

import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.append("src/yolo")
from boxes import draw_boxes

OUT = Path("dataset/drone_extra")
MODEL = Path("models/yolo/best.pt")
EVERY = 0.5             # seconds between two saved frames
LONG_SIDE = 960         # frames are shrunk so the long side is 960 like the drone
AUTO_CONF = 0.5         # boxes the model is at least 50% sure of become labels with --auto

parser = argparse.ArgumentParser()
parser.add_argument("video")
group = parser.add_mutually_exclusive_group(required=True)
group.add_argument("--empty", action="store_true", help="no mushrooms in this video")
group.add_argument("--auto", action="store_true", help="mushrooms in this video so the model draws the boxes")
args = parser.parse_args()

video = Path(args.video)
name = video.stem
images = OUT / "images" / name
labels = OUT / "labels" / name
review = OUT / "review" / name
images.mkdir(parents=True, exist_ok=True)
labels.mkdir(parents=True, exist_ok=True)

model = None
if args.auto:
    model = YOLO(MODEL)
    review.mkdir(parents=True, exist_ok=True)

capture = cv2.VideoCapture(str(video))
fps = capture.get(cv2.CAP_PROP_FPS) or 30
step = max(1, round(fps * EVERY))

i = 0
saved = 0
boxes = 0
while True:
    ok, frame = capture.read()
    if not ok:
        break
    if i % step == 0:
        h, w = frame.shape[:2]
        scale = LONG_SIDE / max(h, w)
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        stem = f"{name}_{saved:04d}"
        cv2.imwrite(str(images / f"{stem}.jpg"), frame)

        lines = []
        if model is not None:
            result = model(frame, imgsz=LONG_SIDE, conf=AUTO_CONF, verbose=False)[0]
            for cx, cy, bw, bh in result.boxes.xywhn.tolist():      # YOLO numbers from 0 to 1
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            cv2.imwrite(str(review / f"{stem}.jpg"), draw_boxes(frame, result))
            boxes += len(lines)
        (labels / f"{stem}.txt").write_text("\n".join(lines))       # empty file means no mushroom
        saved += 1
    i += 1

capture.release()
print(f"{name}: {saved} frames saved with {boxes} boxes")
if args.auto:
    print(f"Check the boxes in {review} and delete or fix wrong label files before training")
