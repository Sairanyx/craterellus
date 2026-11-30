<p align="center">
  <img src="assets/logo.svg" height="120" alt="">
  <img src="assets/name_mushroom.svg" height="90" alt="Craterellus">
</p>

A drone that finds **suppilovahvero** (*Craterellus tubaeformis*) on the forest floor, without trampling it.

**What we build:**
- **CNN:** says whether a photo has a mushroom.
- **YOLO:** says whether there's a mushroom, and draws a box around each one.
- **Demo:** a Gradio app runs both models on photos and video, and YOLO runs live on a Ryze Tello flying over a 1 m × 1 m terrarium.

How it fits together: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Each part has its own doc in [docs/](docs/).

## Setup

```bash
git clone https://github.com/Sairanyx/craterellus.git
cd craterellus
uv sync                    # install packages (Python 3.12)
cp .env.example .env       # then paste in the R2 keys (sent privately)
```
- **New package:** `uv add <name>`, then commit `pyproject.toml` and `uv.lock`.

## Data

Photos, videos and trained models are in **Cloudflare R2**, not in git.
**R2 object storage** is Cloudflare's online storage for big files: a shared drive that scripts can read from and write to with one command.

### The `craterellus` bucket
```
craterellus/
├── raw/                    originals as taken (locked: can't be changed or deleted)
│   ├── photos_<name>/      one folder per phone
│   ├── photos_drone/
│   ├── videos_drone/
│   ├── videos_mushrooms/
│   └── videos_no_mushrooms/
├── clean/                  pipeline output, what everyone works from
│   ├── photos/
│   │   ├── mushroom/
│   │   └── no_mushroom/
│   ├── videos/
│   │   ├── mushroom/
│   │   └── no_mushroom/
│   └── catalog.csv         one row per file: source, time, GPS, label
└── models/                 trained models
    ├── cnn/                run1_baseline.keras … run6_bigger_model.keras (final = run 6)
    └── yolo/               best.pt
```
- **Labels** (YOLO `.txt` boxes) are small, so they live in **git**, in `dataset/labels/`. See [docs/labelling.md](docs/labelling.md).
- **Empty folders** hold a 0-byte `.keep` file, because R2 can't have empty folders, so we can delete these once we have some data there in clean and models folders.

### Connect (once)
Install rclone first (Ubuntu):
```bash
sudo -v ; curl https://rclone.org/install.sh | sudo bash
rclone version          # needs 1.59 or newer for Cloudflare
```

Then:
```bash
set -a; source .env; set +a
rclone config create r2 s3 provider=Cloudflare \
  access_key_id="$R2_ACCESS_KEY_ID" secret_access_key="$R2_SECRET_ACCESS_KEY" \
  endpoint="$R2_ENDPOINT" acl=private no_check_bucket=true
rclone lsf r2:craterellus       # should list raw/ clean/ models/
```

### Download and upload
The local `dataset/` and `models/` folders mirror the bucket.
- **Run from the repo root** (`Craterellus/`), so files land in the right place.
- **`rclone copy FROM TO`:** paths starting with `r2:` are the bucket, the rest are on your local.
  - `r2:... dataset/...` downloads.
  - `dataset/... r2:...` uploads.

```bash
rclone copy r2:craterellus/clean  dataset/clean --exclude ".keep" -P   # photos + videos
rclone copy r2:craterellus/models models        --exclude ".keep" -P   # trained models
rclone copy r2:craterellus/raw    dataset/raw   -P                     # originals (only needed for the pipeline)

rclone copy dataset/clean r2:craterellus/clean --exclude ".gitkeep" -P   # upload
```
- **Always `copy`, never `sync` or `delete`:** `sync` deletes files that aren't on your side.
- **Don't overwrite:** new files get new names.

## Run

Always from the repo root, after downloading `clean/` and `models/` from R2.

```bash
uv run src/split/build_folders.py        # train / val / test folders for YOLO and CNN from dataset/split.csv
uv run src/cnn/make_crops.py             # crops around the mushrooms for CNN runs 5 and 6
uv run src/cnn/run6_bigger_model.py      # train a CNN (any runN_*.py)
uv run app/gradio/app.py                 # the demo app at http://127.0.0.1:7870
uv run app/drone/fly.py                  # the drone alone (laptop on the TELLO Wi-Fi)
```

## Repo

```
craterellus/
├── src/
│   ├── pipeline/      photo, video and live pipelines + catalog
│   ├── labels/        label checks
│   ├── split/         leak-free split and the train / val / test folders
│   ├── cnn/           CNN runs 1 to 7, crops, sliding-window heatmap
│   └── yolo/          YOLO training, box drawing
├── app/
│   ├── gradio/        demo app: photo, video, drone, results
│   └── drone/         Tello + PS5 controller
├── dataset/
│   ├── raw/           ← from R2 (not in git)
│   ├── clean/         ← from R2 (not in git)
│   ├── labels/        YOLO .txt boxes (in git)
│   ├── split.csv      which photo is in train, val or test (in git)
│   └── yolo/ cnn/ cnn_crops/   made by the scripts above (not in git)
├── models/            ← from R2: cnn/, yolo/ (not in git)
├── results/           curves, tables, confusion matrices
├── report/            report + presentation
└── docs/              one doc per part
```

## Branches

- `main`: finished work, changed only through a PR.
- `development`: features are merged here.
- `feature/*`: one branch per part.
