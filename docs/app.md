# Demo app

`uv run app/gradio/app.py` then open http://127.0.0.1:7870

Needs `dataset/` and `models/` from R2. Works offline except for the font.

## Tabs

| tab | what it shows |
|---|---|
| **Photo** | a test photo or your own. **CNN** tints the mushrooms amber, **YOLO** draws amber boxes, **Compare** shows both. **Show labels** puts the real mushrooms next to it |
| **Video** | a GoPro clip with YOLO next to the original, streamed in 2 s pieces |
| **Stream** | opens the live drone window (`app/drone/fly.py`), see [drone.md](drone.md) |
| **Results** | all CNN runs, their curves and the final test |

## Good to know

- CNN runs 1 to 4 look at the whole photo. Runs 5 and 6 slide over it in windows (`src/cnn/heatmap.py`), about 4 to 6 s per photo
- The CNN banner says only "Mushroom found" because the best window almost always scores 100%
- YOLO (YOLO11s) shows boxes from 50% in the app and from 70% on the drone
- The CNN is too slow for video so video and the drone use YOLO only
- Keras runs on PyTorch in the app because TensorFlow and PyTorch together crash on the GPU
- If there's a new YOLO model, put it in `models/yolo/best.pt` and restart
