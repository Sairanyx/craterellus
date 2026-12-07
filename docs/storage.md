# Storage

Photos, videos and trained models are in **Cloudflare R2**, not in git.
Labels (`dataset/labels/`), the split (`dataset/split.csv`), code, results and docs are in git.

## The `craterellus` bucket

```
craterellus/
├── raw/                    originals as taken (locked: can't be changed or deleted)
│   ├── photos_<name>/      one folder per phone
│   ├── photos_drone/
│   ├── videos_drone/
│   ├── videos_mushrooms/
│   └── videos_no_mushrooms/
├── clean/                  pipeline output, what everyone works from
│   ├── photos/{mushroom,no_mushroom}/
│   ├── videos/{mushroom,no_mushroom}/
│   └── catalog.csv         one row per file: source, time, GPS, label
└── models/
    ├── cnn/                run1_baseline.keras … run6_bigger_model.keras (final = run 6)
    └── yolo/               best.pt (YOLO11s)
```

## Connect (once)

Install rclone 1.59 or newer:
```bash
sudo -v ; curl https://rclone.org/install.sh | sudo bash
```

Put the R2 keys in `.env` (copy `.env.example`), then:
```bash
set -a; source .env; set +a
rclone config create r2 s3 provider=Cloudflare \
  access_key_id="$R2_ACCESS_KEY_ID" secret_access_key="$R2_SECRET_ACCESS_KEY" \
  endpoint="$R2_ENDPOINT" acl=private no_check_bucket=true
rclone lsf r2:craterellus       # should list raw/ clean/ models/
```

## Download and upload

Run from the repo root. The local `dataset/` and `models/` folders mirror the bucket.

```bash
rclone copy r2:craterellus/clean  dataset/clean --exclude ".keep" -P   # photos + videos
rclone copy r2:craterellus/models models        --exclude ".keep" -P   # trained models
rclone copy r2:craterellus/raw    dataset/raw   -P                     # originals (only for the pipeline)

rclone copy dataset/clean r2:craterellus/clean --exclude ".gitkeep" -P   # upload
```

- **Always `copy`, never `sync` or `delete`:** `sync` deletes files that aren't on your side.
- **Don't overwrite:** new files get new names.
