# CNN

Our own CNNs in Keras: **is there a suppilovahvero mushroom in this photo?**
In total there are 6 CNNs. One change per run, judged on val. Test used once at the end for the best one, run6.

## Runs (val)

| run | change | balanced acc | ROC AUC |
|---|---|---|---|
| 1 | baseline, whole photos 224 | 0.50 | 0.83 |
| 2 | + class weights | 0.46 | 0.46 |
| 3.0 | + 448 px | 0.50 | 0.50 |
| 3.1 | + learning rate 1e-4 | 0.50 | 0.87 |
| 4 | + augmentation, dropout, L2, early stopping | 0.50 | 0.94 |
| 5 | **crops around mushrooms** | 0.94 | 0.99 |
| 6 | + bigger model, BatchNorm, GAP, LR schedule | **0.96** | **0.99** |

Whole photos failed: a mushroom is about 15 px in a 224 px image. Crops fixed it on run 5.
Details per run: `results/cnn/tuning_table.csv` and `results/cnn/runN_*/`.

## Setup

- **Input:** whole photos shrunk to 224 × 224 (448 × 448 in runs 3 and 4). Runs 5 and 6 use crops around the mushrooms
  (2.5 × the mushroom, at least 128 px) saved at 224 × 224 plus 2 empty crops per mushroom crop (`src/cnn/make_crops.py`)
- **Preprocessing:** `Rescaling(1/255)` inside the model turns pixels from 0 to 255 into 0 to 1
- **Augmentation (runs 4 to 6, train only):** flips, rotation, brightness and contrast
- **Output:** one sigmoid unit with binary cross-entropy. Adam optimizer
- **EarlyStopping and ModelCheckpoint** watch **`val_loss`**. The model with the lowest val loss is kept
- **Reproducibility:** seed 0, Python 3.12, TensorFlow 2.21, Keras 3.15, scikit-learn 1.9, on an RTX 4050 (6 GB)

## Final test (run 6)

| | test crops | test photos |
|---|---|---|
| balanced accuracy | 0.93 | 0.96 |
| precision | 0.98 | 1.00 |
| recall | 0.87 | 0.92 |

Photos use a sliding window. A photo is "mushroom" if any window scores at least 0.99 (chosen on val).
Figures: `results/cnn/run7_final_test/`.

## Errors (test crops)

- **False positives (5 of 474 empty crops):** brown and beige dead leaves and a pale piece of bark. Same colour and size as a mushroom cap
- **False negatives (30 of 237 mushroom crops):** mostly pale grey caps seen from the side, blurry close-ups and mushrooms at the edge of the crop.
  Several are crops of the same few mushrooms so the mistakes are not independent. About a third score between 0.3 and 0.5 so a lower threshold would catch them

Pictures: `false_positives_crops.png` and `false_negatives_crops.png` in `results/cnn/run7_final_test/`.

## Limitations

- Only 7 empty photos in val and test.
- Leaves and sticks can score high, so the threshold is high.
- About 7 s per photo with the sliding window, too slow for video (YOLO does video).

## Models

R2 `models/cnn/`. Final: `run6_bigger_model.keras`.
