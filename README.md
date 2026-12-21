<p align="center">
  <img src="assets/logo.svg" height="120" alt="">
  <img src="assets/name_mushroom.svg" height="90" alt="Craterellus">
</p>

**Craterellus** is a deep-learning project that finds **suppilovahvero** (*Craterellus tubaeformis*, the winter chanterelle) in forest photos.

Today mushrooms are counted by people walking through the forest, which is slow and tramples the moss, the plants and the mushrooms themselves. The long-term idea is a drone that does the first survey from the air instead so the forest floor and its flora and fauna are left alone.

The mushroom is small and brown and looks like the dead leaves around it, which makes it hard to spot even for a person. We took and labelled our own forest photos, trained two models to find it, and ran them on photos, on video and on a small drone's live camera as a first step.

![A test photo with its real labels, the CNN heatmap and the YOLO boxes](docs/images/hero.jpg)
<p align="center"><i>A test photo the models never saw: the real mushrooms, where the CNN looks and the boxes YOLO draws</i></p>

## What it does

- **CNN, our own model in Keras:** is there a mushroom in this photo? A sliding window shows where.
- **YOLO11s, fine-tuned:** draws a box around every mushroom, fast enough for live video.
- **Demo:** a Gradio app for photos and video and a Tello drone flown with a PS5 controller that runs YOLO on its live camera.

```mermaid
flowchart LR
    A[399 forest photos] --> B[Pipeline<br/>clean + catalog]
    B --> C[1,533 boxes<br/>labelled by hand]
    C --> D[Split by spot<br/>283 / 57 / 57]
    D --> E[CNN<br/>our own, Keras]
    D --> F[YOLO11s<br/>fine-tuned]
    E --> G[Gradio app]
    F --> G
    F --> H[Tello drone<br/>live]
```

## Results (test set)

| | CNN (run 6) | YOLO11s |
|---|---|---|
| answers | mushroom or not | a box per mushroom |
| test | 46 of 50 mushroom photos found, no false alarms on empty photos | precision 0.74, recall 0.65, mAP@0.5 0.72 |
| speed | about 7 s per photo | 0.07 s per photo |

## The hard part: tiny mushrooms

The median mushroom covers **0.3%** of the photo. Shrunk to 224 px, a whole photo leaves the CNN almost nothing to see, so it never got past guessing. Training on crops around the mushrooms fixed it.

![Whole photo vs a crop at 224 px](docs/images/whole_vs_crop.jpg)

![Validation score per CNN run](docs/images/runs_bar.jpg)

## YOLO: a box per mushroom

YOLO11s, pretrained on everyday objects, was fine-tuned on our boxes at 960 px so the small mushrooms keep enough detail. It is about 100 times faster than the CNN, which is why it runs live on the drone.

![YOLO boxes on test photos](docs/images/yolo_found.jpg)

## On the drone

A Ryze Tello streams its camera to the laptop, which runs YOLO on every frame and shows boxes from 50% confidence. It is flown with a PS5 controller.

<p align="center"><img src="docs/images/drone_live.jpg" width="600" alt="Live view from the Tello with YOLO boxes on real mushrooms"></p>

## A fair test

The split keeps photos from the same spot together, so near-identical shots never end up in both train and test.

![Train, val and test photos on the map](docs/images/split_map.jpg)

## Try it

You need [uv](https://docs.astral.sh/uv/), about 12 GB of free space and preferably an NVIDIA GPU. Tested on Linux.

```bash
git clone https://github.com/Sairanyx/craterellus.git
cd craterellus
curl -LO https://github.com/Sairanyx/craterellus/releases/download/v1.0/craterellus_demo.zip
unzip craterellus_demo.zip               # both models, 10 test photos and a video
uv sync                                  # Python 3.12 and the packages
uv run app/gradio/app.py                 # open http://127.0.0.1:7870
```

Click **Shuffle test photo** or **Load test video**, or use your own. Videos need `ffmpeg`.

## Work on it

Training and the full photo and video set need the data from storage, see [storage.md](docs/storage.md).

```bash
uv run src/split/build_folders.py        # train / val / test folders
uv run app/drone/fly.py                  # the drone alone (laptop on the TELLO Wi-Fi)
```

## Docs

| doc | what |
|---|---|
| [dataset.md](docs/dataset.md) | the photos and how they were taken |
| [storage.md](docs/storage.md) | R2 bucket, download and upload |
| [labelling.md](docs/labelling.md) | how the boxes were drawn |
| [split.md](docs/split.md) | the leak-free split |
| [cnn.md](docs/cnn.md) | CNN runs, test and errors |
| [yolo.md](docs/yolo.md) | YOLO training and test |
| [comparison.md](docs/comparison.md) | CNN and YOLO compared in depth |
| [app.md](docs/app.md) | the Gradio demo |
| [drone.md](docs/drone.md) | flying the Tello |

## Repo

```
src/        pipeline, labels, split, cnn, yolo
app/        gradio demo and drone
dataset/    labels and split.csv in git, photos from R2
models/     from R2
results/    curves, tables, confusion matrices
docs/       one doc per part
```

## Team

| | |
|---|---|
| Benjamin | photos, pipeline and storage |
| Zoi | labelling |
| Eddie | photos, split, CNN, app and drone |
| Sasha | split and YOLO |
| Claudia | model comparison and graphs |

## License

- **Code and models:** [AGPL-3.0](LICENSE), the same license as the [Ultralytics](https://github.com/ultralytics/ultralytics) library we train and run YOLO with
- **Photos, videos and labels:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), free to use if you credit the Craterellus team and link to this repo

---

Part of my portfolio. More projects and my studies: [journey-to-ai-robotics](https://github.com/Sairanyx/journey-to-ai-robotics)
