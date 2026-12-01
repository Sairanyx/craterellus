"""
Test the drone view with the laptop webcam instead of the Tello
Same YOLO model, threshold and window as fly.py so it shows what the drone would see

Run from the repo root
uv run app/drone/webcam.py

Press q in the window or Ctrl+C in the terminal to stop
"""

import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

sys.path.append("src/yolo")
from boxes import draw_boxes

MODEL = Path("models/yolo/best_drone.pt")          # the copy taught the demo room (src/drone_finetune)
if not MODEL.exists():
    MODEL = Path("models/yolo/best.pt")             # otherwise the normal model
CONF = 0.7                          # stricter for the webcam test

model = YOLO(MODEL)
camera = cv2.VideoCapture(0)        # the first webcam
camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # MJPG gives full HD at a smooth frame rate
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

cv2.namedWindow("Tello live", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_FREERATIO)   # same window as the drone

try:
    while True:
        ok, frame = camera.read()
        if not ok:
            print("No picture from the webcam")
            break
        results = model(frame, imgsz=960, conf=CONF, verbose=False)
        cv2.imshow("Tello live", draw_boxes(frame, results[0]))
        if cv2.waitKey(1) == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
