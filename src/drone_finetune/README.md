# Drone fine-tune

Teaches a copy of the YOLO model the room where we demo, so cream and brown things there stop looking like mushrooms.

- Only the drone (`app/drone/fly.py`) and the webcam test (`app/drone/webcam.py`) use it
- The Gradio app and the report keep Sasha's `models/yolo/best.pt`
- The forest test photos are never used for training here, so the report numbers stay the same
- In the presentation say it in one line: for the live demo we fine-tuned a copy on frames from this room

All commands run from the repo root.

## Quick way: one command

Put the videos in `dataset/drone_extra/videos/` (see step 1) and run

```bash
uv run src/drone_finetune/run_all.py
```

- Videos with **`mushroom` in the name** get boxes from the model (`--auto`). All others get empty labels (`--empty`)
- Videos that were already cut are skipped, so labels you fixed by hand are kept
- Then it builds the dataset and trains `models/yolo/best_drone.pt`

To check the `--auto` boxes first: run it once, stop it with Ctrl+C when training starts, check `dataset/drone_extra/review/`
(see step 2), then run it again. It skips the cutting and trains on the fixed labels.

The steps below do the same thing one by one.

## 1. Film the videos

You can use 1, 2, 3 or more videos. More short videos from different angles are better than one long one.
Low resolution is fine because the frames are shrunk to 960 px anyway. `.mp4` and `.mov` both work.

- **Classroom without mushrooms** (1 to 2 minutes each): film everything that got a wrong box, like cream and beige things, walls, desks, bags and the floor where the terrarium stands. Film from the drone's height and angle under the classroom lights
- **Terrarium with mushrooms** (optional): the bought mushrooms in the terrarium, from the drone's height

Put the videos here (the folder is gitignored so they never go to GitHub):

```bash
mkdir -p dataset/drone_extra/videos
```

Give each video a clear name, because the name becomes the name of its frame folder. For example
`classroom_front.mp4`, `classroom_floor.mp4` and `terrarium_mushrooms.mp4`.

## 2. Cut the frames

Run this once per video. It saves a frame every half second.

- `--empty` for a video **without** mushrooms. Every frame gets an empty label file, which tells YOLO there is nothing there
- `--auto` for a video **with** mushrooms. The current model draws the boxes and they become the labels

```bash
uv run src/drone_finetune/extract_frames.py dataset/drone_extra/videos/classroom_front.mp4 --empty
uv run src/drone_finetune/extract_frames.py dataset/drone_extra/videos/classroom_floor.mp4 --empty
uv run src/drone_finetune/extract_frames.py dataset/drone_extra/videos/terrarium_mushrooms.mp4 --auto
```

Each run prints how many frames it saved. The frames go to `dataset/drone_extra/images/<video name>/`
and the labels to `dataset/drone_extra/labels/<video name>/`.

### Check the `--auto` boxes

For `--auto` videos a copy of every frame with the boxes drawn goes to `dataset/drone_extra/review/<video name>/`.
Look through them:

- **Box on a mushroom:** fine
- **Box on something that is not a mushroom, or a mushroom without a box:** delete that frame's label file in `dataset/drone_extra/labels/<video name>/` (same name, `.txt`). Frames without a label file are left out

## 3. Build the dataset

```bash
uv run src/drone_finetune/build_dataset.py
```

This makes `dataset/yolo_drone/` from the forest photos plus all the new frames.

- The forest photos keep their train, val and test split
- Each video gives its first 80% of frames to train and the last 20% to val, so near identical frames stay together
- Test is only the forest test photos

It prints how many forest photos and extra frames went to train and val. Run it again after adding or deleting frames.

## 4. Train

```bash
uv run src/drone_finetune/train.py
```

- Starts from `models/yolo/best.pt` and trains a little more (up to 30 epochs with small steps so it keeps what it knows)
- Stops early when val stops improving
- Saves **`models/yolo/best_drone.pt`**
- At the end it prints forest val mAP50 before and after. It should stay about the same. If it drops a lot, use fewer or better frames

It takes about 20 to 40 minutes on the laptop GPU. Plug in the charger.

## 5. Try it

```bash
uv run app/drone/webcam.py      # with the laptop webcam, press q to stop
uv run app/drone/fly.py         # with the Tello and the PS5 controller
```

Both load `best_drone.pt` when it exists and `best.pt` otherwise.
The drone and webcam show a box only from 80% confidence (`CONF` in `fly.py`).
If real mushrooms are missed try 0.7. If room objects still get boxes try 0.85.

To go back to the normal model delete or rename `models/yolo/best_drone.pt`.

## Start over

```bash
rm -rf dataset/drone_extra/images dataset/drone_extra/labels dataset/drone_extra/review dataset/yolo_drone
```

The videos in `dataset/drone_extra/videos/` stay.
