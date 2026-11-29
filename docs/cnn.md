# CNN

Custom CNNs from scratch: **is there a suppilovahvero mushroom in this photo?**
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

## Final test (run 6)

| | test crops | test photos |
|---|---|---|
| balanced accuracy | 0.93 | 0.96 |
| precision | 0.98 | 1.00 |
| recall | 0.87 | 0.92 |

Photos use a sliding window. A photo is "mushroom" if any window scores at least 0.99 (chosen on val).
Figures: `results/cnn/run7_final_test/`.

## Limitations

- Only 7 empty photos in val and test.
- Leaves and sticks can score high, so the threshold is high.
- About 1 s per photo, too slow for video (YOLO does video).

## Models

R2 `models/cnn/`. Final: `run6_bigger_model.keras`.
