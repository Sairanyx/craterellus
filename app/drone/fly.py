"""
Fly the Tello drone with the PS5 controller and watch the camera
Finds mushrooms with YOLO if the model is there and otherwise just streams

Run from the repo root with the laptop on the TELLO Wi-Fi
uv run app/drone/fly.py

Keep the controller close and know the controls (see docs/drone.md) and make sure there is space
"""

import os
os.environ["YOLO_OFFLINE"] = "1"    # the Tello Wi-Fi has no internet so skip the Ultralytics online check

import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

import controller
import drone

sys.path.append("src/yolo")
from boxes import draw_boxes

# Load YOLO if the model is there

MODEL = Path("models/yolo/best_drone.pt")          # the copy taught the demo room (src/drone_finetune)
if not MODEL.exists():
    MODEL = Path("models/yolo/best.pt")             # otherwise the normal model
CONF = 0.8                          # stricter than the app (0.5) because indoor things look like mushrooms

if MODEL.exists():
    model = YOLO(MODEL)
    print(f"YOLO lock and loaded!: {MODEL}")
else:
    model = None
    print("YOLO not locked and not loaded, just streaming for now")

# Connect and open the drone window

drone.connect()
drone.start_video()

cv2.namedWindow("Tello live", cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_FREERATIO)   # no toolbar and the video fills the 4:3 window from the Hyprland rule


def window_closed():
    """True once the drone window is closed (OpenCV raises an error for a closed window)"""
    try:
        return cv2.getWindowProperty("Tello live", cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


# Main loop with buttons sticks and camera about 20 times a second

shown = False                                         # the window exists only after the first frame

try:
    while True:
        if shown and window_closed():
            break                                     # window closed so land and stop (checked before drawing again)

        presses = controller.new_presses()
        if controller.OPTION in presses:
            drone.emergency()
            break
        if controller.X in presses:
            drone.take_off()
        if controller.O in presses:
            drone.land()

        drone.move(*controller.movement())            # sticks → side front height turn

        frame = cv2.cvtColor(drone.get_frame(), cv2.COLOR_RGB2BGR)   # OpenCV and YOLO use BGR
        if model is not None:
            results = model(frame, imgsz=960, conf=CONF, verbose=False)   # same size YOLO was trained on
            frame = draw_boxes(frame, results[0])
        cv2.imshow("Tello live", frame)
        cv2.waitKey(1)                                # lets the window redraw
        shown = True

        time.sleep(0.05)                              # about 20 loops a second

finally:
    drone.stop()                                      # always land and disconnect even after a crash or Ctrl+C
