"""
Draws YOLO boxes in the amber colour we have with the
confidence above each box.
"""

import cv2

AMBER = (0, 176, 255)    # BGR, this is the colour order OpenCV and YOLO use
DARK = (20, 30, 20)      # dark text on the amber tag
CONF = 0.5               # boxes under 50% are most likely leaves so filtering them out
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_boxes(frame, result):
    """Draws the boxes of one YOLO result on a BGR frame and then returns it"""
    out = frame.copy()
    thick = max(3, out.shape[1] // 300)            # line width follows the photo size, not the box
    scale = out.shape[1] / 1000                    # same text size on every box
    for box, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), AMBER, thick)

        text = f"{conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thick)
        top = max(y1 - th - 2 * thick, 0)          # tag above the box, or at the top edge
        cv2.rectangle(out, (x1, top), (x1 + tw + 2 * thick, top + th + 2 * thick), AMBER, -1)
        cv2.putText(out, text, (x1 + thick, top + th + thick), FONT, scale, DARK, thick)
    return out