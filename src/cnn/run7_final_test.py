"""
Run 7: final test of the run 6 model.
Part 1 tests on the test crops at threshold 0.5 like validation.
Part 2 slides the model over whole photos. A photo is mushroom if any window
is above a threshold chosen on the val photos. Then the test photos are scored once.

Result part 1: on unseen test crops the CNN reaches balanced accuracy 0.93 and ROC AUC 0.99.
It rarely raises false alarms but misses about 1 in 8 mushrooms.

Result part 2: the threshold chosen on val photos is 0.99 with val balanced accuracy around 0.83.
On the test photos it finds 46 of 50 mushroom photos with no false alarms on the 7 empty ones.
Balanced accuracy around 0.96 and ROC AUC around 0.99. The heatmaps mark the right spot
but at this high threshold smaller mushrooms next to a big one are often missed.
Only 7 empty photos per split so one photo moves balanced accuracy by about 0.07.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
from pathlib import Path

from PIL import Image
from tqdm import tqdm

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from tensorflow import keras

sys.path.append("src/split")
from nice_printing import section

MODEL = Path("results/cnn/run6_bigger_model/model.keras")
OUT = Path("results/cnn/run7_final_test")
OUT.mkdir(parents=True, exist_ok=True)

model = keras.models.load_model(MODEL)


# Part 1: test crops

section("1. Test crops")
test = keras.utils.image_dataset_from_directory(
    "dataset/cnn_crops/test",
    label_mode="binary",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False,
)
class_names = test.class_names

y_true = np.concatenate([y.numpy() for _, y in test]).ravel().astype(int)
y_prob = model.predict(test, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
print(f"Precision: {precision_score(y_true, y_pred):.3f}")
print(f"Recall:    {recall_score(y_true, y_pred):.3f}")
print(f"F1:        {f1_score(y_true, y_pred):.3f}")
print(f"Balanced:  {balanced_accuracy_score(y_true, y_pred):.3f}")
print(f"ROC AUC:   {roc_auc_score(y_true, y_prob):.3f}")

cm = confusion_matrix(y_true, y_pred)
print(cm)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", colorbar=False)
plt.title("run 6 model on test crops")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix_crops.png", dpi=150)
plt.close()

# Part 2: whole photos with a sliding window

WINDOWS = [400, 650, 1000]    # window sides in original pixels for small, middle and big mushrooms


def photo_windows(image):
    """Cuts overlapping squares of each size with steps of half a window."""
    crops = []
    places = []
    for side in WINDOWS:
        step = side // 2
        for y in range(0, image.height - side + 1, step):
            for x in range(0, image.width - side + 1, step):
                crop = image.crop((x, y, x + side, y + side)).resize((224, 224))
                crops.append(np.array(crop))
                places.append([x, y, side])
    return np.array(crops), places


def score_photos(split):
    """Highest window score for every photo in a split, with the true label."""
    photos = sorted(Path("dataset/cnn", split).glob("*/*.jpg"))
    labels = []
    scores = []
    for photo in tqdm(photos, desc=split):
        crops, _ = photo_windows(Image.open(photo))
        probs = model.predict(crops, verbose=0).ravel()
        scores.append(probs.max())
        labels.append(1 if photo.parent.name == "Target_Present" else 0)
    return np.array(labels), np.array(scores)


section("2. Threshold on val photos")
val_true, val_scores = score_photos("val")
best_t = 0.5
best_bal = 0
for t in np.arange(0.50, 1.00, 0.01):
    bal = balanced_accuracy_score(val_true, val_scores >= t)
    if bal > best_bal:
        best_bal = bal
        best_t = t
print(f"Threshold: {best_t:.2f} (val balanced accuracy {best_bal:.3f})")


section("3. Test photos")
test_true, test_scores = score_photos("test")
test_pred = (test_scores >= best_t).astype(int)

print(f"Accuracy:  {accuracy_score(test_true, test_pred):.3f}")
print(f"Precision: {precision_score(test_true, test_pred):.3f}")
print(f"Recall:    {recall_score(test_true, test_pred):.3f}")
print(f"F1:        {f1_score(test_true, test_pred):.3f}")
print(f"Balanced:  {balanced_accuracy_score(test_true, test_pred):.3f}")
print(f"ROC AUC:   {roc_auc_score(test_true, test_scores):.3f}")

cm = confusion_matrix(test_true, test_pred)
print(cm)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", colorbar=False)
plt.title("run 6 model on test photos")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix_photos.png", dpi=150)
plt.close()


section("4. Heatmap examples")
for photo in sorted(Path("dataset/cnn/test").glob("*/*.jpg"))[::10]:
    image = Image.open(photo)
    crops, places = photo_windows(image)
    probs = model.predict(crops, verbose=0).ravel()

    heat = np.zeros((image.height, image.width))
    for (x, y, side), p in zip(places, probs):
        if p >= best_t:
            heat[y:y + side, x:x + side] = np.maximum(heat[y:y + side, x:x + side], p)

    plt.figure(figsize=(8, 6))
    plt.imshow(image)
    plt.imshow(np.ma.masked_where(heat == 0, heat), cmap="jet", alpha=0.4, vmin=0, vmax=1)
    plt.title(f"{photo.parent.name}   max score {probs.max():.2f}")
    plt.axis("off")
    plt.savefig(OUT / f"heatmap_{photo.stem}.jpg", dpi=100, bbox_inches="tight")
    plt.close()