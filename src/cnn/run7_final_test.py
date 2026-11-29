"""
Run 7 is the final test of the run 6 model and is done once
Part 1 scores the test crops at threshold 0.5
Part 2 slides the model over the whole test photos with a threshold of 0.99 picked on the val photos

Result on test crops is balanced accuracy 0.93 with few false alarms and about 1 in 8 mushrooms missed
Result on test photos is 46 of 50 mushroom photos found and no false alarms on the 7 empty ones
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"      # hides TensorFlow's info messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"     # and the oneDNN notice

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

model = keras.models.load_model(MODEL)          # run 6 at its best epoch


# Part 1: test crops

section("1. Test crops")
test = keras.utils.image_dataset_from_directory(
    "dataset/cnn_crops/test",
    label_mode="binary",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False,                              # fixed order so the labels line up with the predictions
)
class_names = test.class_names

y_true = np.concatenate([y.numpy() for _, y in test]).ravel().astype(int)   # the real labels
y_prob = model.predict(test, verbose=0).ravel()   # the model scores from 0 to 1
y_pred = (y_prob >= 0.5).astype(int)            # same 0.5 as validation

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

# Wrong test crops for the error analysis (up to 10 of each)

paths = np.array(test.file_paths)                         # same order as y_true because shuffle=False
false_pos = np.where((y_pred == 1) & (y_true == 0))[0]    # empty crops called mushroom
false_neg = np.where((y_pred == 0) & (y_true == 1))[0]    # mushrooms that were missed
for name, wrong in [("false_positives", false_pos), ("false_negatives", false_neg)]:
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), wrong[:10]):
        ax.imshow(Image.open(paths[i]))
        ax.set_title(f"score {y_prob[i]:.2f}")
    fig.suptitle(f"{name.replace('_', ' ')} on test crops ({len(wrong)} in total)")
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_crops.png", dpi=120)
    plt.close(fig)

# Part 2: whole photos with a sliding window

WINDOWS = [400, 650, 1000]    # window sides in original pixels for small middle and big mushrooms


def photo_windows(image):
    """Cuts overlapping squares of each size with steps of half a window"""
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
    """Highest window score for every photo in a split and its real label"""
    photos = sorted(Path("dataset/cnn", split).glob("*/*.jpg"))
    labels = []
    scores = []
    for photo in tqdm(photos, desc=split):
        crops, _ = photo_windows(Image.open(photo))
        probs = model.predict(crops, verbose=0).ravel()
        scores.append(probs.max())                  # one confident window is enough
        labels.append(1 if photo.parent.name == "Target_Present" else 0)   # the folder name is the real label
    return np.array(labels), np.array(scores)


section("2. Threshold on val photos")
val_true, val_scores = score_photos("val")

# Try 0.50 to 0.99 and keep the threshold with the best balanced accuracy on val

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
test_pred = (test_scores >= best_t).astype(int)   # the threshold from val used once on test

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
for photo in sorted(Path("dataset/cnn/test").glob("*/*.jpg"))[::10]:   # every 10th test photo
    image = Image.open(photo)
    crops, places = photo_windows(image)
    probs = model.predict(crops, verbose=0).ravel()

    heat = np.zeros((image.height, image.width))
    for (x, y, side), p in zip(places, probs):
        if p >= best_t:                         # colour the windows above the threshold
            heat[y:y + side, x:x + side] = np.maximum(heat[y:y + side, x:x + side], p)

    plt.figure(figsize=(8, 6))
    plt.imshow(image)
    plt.imshow(np.ma.masked_where(heat == 0, heat), cmap="jet", alpha=0.4, vmin=0, vmax=1)
    plt.title(f"{photo.parent.name}   max score {probs.max():.2f}")
    plt.axis("off")
    plt.savefig(OUT / f"heatmap_{photo.stem}.jpg", dpi=100, bbox_inches="tight")
    plt.close()