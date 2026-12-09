# YOLO

A COCO-pretrained **YOLO11s** fine-tuned to one class: `suppilovahvero`. It finds every mushroom in the photo and draws a box around it.

## Training

- **Data:** the same split as the CNN, 283 / 57 / 57 photos (`uv run src/split/build_folders.py` builds `dataset/yolo/`)
- **Image size 960:** the mushrooms are small (82% of boxes are under 1% of the photo)
- **100 epochs**, patience 30, seed 0, on a GTX 1650
- **Code:** `src/yolo/train.py`

## Model choice (val)

| model | mAP@0.5 |
|---|---|
| yolo11n | 0.848 |
| **yolo11s** | **0.866** |
| yolo11m | 0.851 |

The small model won. Curves per model: `results/yolo/training/`.

## Test

| precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0.74 | 0.65 | 0.72 | 0.49 |

`uv run src/yolo/predict.py` writes these and the plots to `results/yolo/test_eval/`.

## In the demo

- **App and drone:** boxes from 50%, so it rather finds a look-alike now and then than misses a mushroom
- About 0.07 s per photo, fast enough for live video

## Model

R2 `models/yolo/best.pt`.
