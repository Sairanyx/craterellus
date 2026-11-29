# Split

The plit mainly makes sure that photos of the same mushroom patch must never end up in two splits.
Otherwise the model sees the same spot in train and test and the test score is too good.

## How

1. Only phone photos. Videos are for the demo and drone photos were taken indoors
2. GPS to metres and photos within **3 m** of each other form one **patch** (DBSCAN)
3. Mushroom and empty photos are grouped separately. Photos without GPS join the photo taken just before them
4. Whole patches go to train, val or test with `StratifiedGroupKFold` (6 folds, seed 0). The two smallest folds become val and test

## Result

| split | mushroom photos | empty photos |
|---|---|---|
| train | 249 | 34 |
| val | 50 | 7 |
| test | 50 | 7 |

48 patches in total. Saved in `dataset/split.csv` (filename, split, patch).

## Scripts

| script | what it does |
|---|---|
| `src/split/split.py` | makes `dataset/split.csv` |
| `src/split/build_folders.py` | copies the photos into `dataset/yolo/` (with `data.yaml`) and `dataset/cnn/` |
| `src/split/map_photos.py` | map of the photos and patches |

## Limitations

- One spot makes up most of val and of test
- Only 7 empty photos in val and test
- One forest on one morning with two phones
