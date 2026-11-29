"""
Run 3.1: same as run 3.0 (448 px, batch 16, class weights), but learning rate 1e-4 instead of 1e-3.
Run 3.0 died in epoch 1 (dying ReLU), so a smaller learning rate should let it train.
"""


import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"      # hides TensorFlow's info messages
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"     # and the oneDNN notice

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.metrics import roc_auc_score  
from tensorflow import keras
from tensorflow.keras import layers

sys.path.append("src/split")
from nice_printing import section

# Hyperparameters

SEED = 0         # same randomness every time for starting weights and shuffle order
SIZE = 448       # photos are shrunk to 224 x 224 , suspecting too small
BATCH = 16       # 448 px with batch 32 like run 1 and run 2 did not fit in the 6 GB GPU so changed to 16
LR = 1e-4        # Adam learning rate of 0.001 killed the network on run 3.0 so 10x smaller now
EPOCHS = 30      # Fixed like run 1
RUN_NAME = "run3_1_lower_lr"
OUT = Path("results/cnn") / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)


keras.utils.set_random_seed(SEED)

section("0. Versions")
print("Python:    ", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("GPUs:      ", tf.config.list_physical_devices("GPU"))


# Data

section("1. Data")
train = keras.utils.image_dataset_from_directory(           # using the Target_Absent = 0 and the Target_Present = 1
    "dataset/cnn/train",
    label_mode="binary",
    image_size=(SIZE, SIZE),
    batch_size=BATCH, 
    shuffle=True, seed=SEED,
)
val = keras.utils.image_dataset_from_directory(
    "dataset/cnn/val",
    label_mode="binary",
    image_size=(SIZE, SIZE),
    batch_size=BATCH,
    shuffle=False,
)

print("Classes:", train.class_names)

n_present = len(list(Path("dataset/cnn/train/Target_Present").glob("*.jpg")))
n_absent = len(list(Path("dataset/cnn/train/Target_Absent").glob("*.jpg")))
total = n_present + n_absent
class_weight = {0: total / (2 * n_absent), 1: total / (2 * n_present)}
print("Class weights:", class_weight)


# Model 

section("2. Model")
model = keras.Sequential([
    layers.Input(shape=(SIZE, SIZE, 3)),
    layers.Rescaling(1.0 / 255),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D((2,2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()
with open(OUT / "summary.txt", "w") as f:
    model.summary(print_fn=lambda line: f.write(line + "\n"))


# Train

section("3. Train")
history = model.fit(train, validation_data=val, epochs=EPOCHS, class_weight=class_weight,
                    shuffle=False, verbose=2)
model.save(OUT / "model.keras")

hist_df = pd.DataFrame(history.history)
hist_df.to_csv(OUT / "history.csv", index_label="epoch")
(OUT / "epochs.txt").write_text(hist_df.round(4).to_string())     # readable epoch-by-epoch table

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(hist_df["loss"], label="train")
ax1.plot(hist_df["val_loss"], label="val")
ax1.set_title("Loss")
ax1.set_xlabel("epoch")
ax1.legend()

ax2.plot(hist_df["accuracy"], label="train")
ax2.plot(hist_df["val_accuracy"], label="val")
ax2.set_title("Accuracy")
ax2.set_xlabel("epoch")
ax2.legend()

fig.tight_layout()
fig.savefig(OUT / "curves.png", dpi=150)
plt.close(fig)


# Validation

section("4. Validation")
y_true = np.concatenate([y.numpy() for _, y in val]).ravel().astype(int)
y_prob = model.predict(val, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

train_acc = hist_df["accuracy"].iloc[-1]
val_acc = accuracy_score(y_true, y_pred)
val_prec = precision_score(y_true, y_pred, zero_division=0)
val_rec = recall_score(y_true, y_pred, zero_division=0)
val_f1 = f1_score(y_true, y_pred, zero_division=0)
val_bal = balanced_accuracy_score(y_true, y_pred)     # average of "mushrooms right" and "empty right"
val_auc = roc_auc_score(y_true, y_prob)            # threshold-free: does it rank empty photos lower?
cm = confusion_matrix(y_true, y_pred)

print(f"Train acc:      {train_acc:.3f}")
print(f"Val acc:       {val_acc:.3f}")
print(f"Val precision: {val_prec:.3f}")
print(f"Val recall:    {val_rec:.3f}")
print(f"Val F1:        {val_f1:.3f}")
print(f"Val balanced:  {val_bal:.3f}")
print(f"Val AUC:       {val_auc:.3f}")
print("Confusion matrix (rows=true [0,1], cols=pred [0,1]):")
print(cm)

disp = ConfusionMatrixDisplay(cm, display_labels=train.class_names)
disp.plot(cmap="Blues", colorbar=False)
plt.title(f"{RUN_NAME} (val)")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=150)
plt.close()

row = {
    "run": RUN_NAME,
    "what_changed": "run 3.0 + learning rate 1e-4",
    "train_acc": round(train_acc, 3),
    "val_acc": round(val_acc, 3),
    "gap": round(train_acc - val_acc, 3),
    "val_precision": round(val_prec, 3),
    "val_recall": round(val_rec, 3),
    "val_f1": round(val_f1, 3),
    "val_bal_acc": round(val_bal, 3),
    "val_auc": round(val_auc, 3),
    "epochs": len(hist_df),
    "learnings": "Trains now (train loss 0.77->0.37, val loss 0.62->0.25 at epoch ~18, then rises: first overfitting). At threshold 0.5 still calls all 57 'mushroom' (balanced 0.50), but the empty photos score clearly lower (0.69-0.99 vs mushroom median 0.99): ROC AUC 0.87. It learned a difference; the 0.5 threshold hides it. Next: regularization, since overfitting now shows.",
}

table_path = Path("results/cnn/tuning_table.csv")
if table_path.exists():
    table = pd.read_csv(table_path)
    table = table[table["run"] != RUN_NAME]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
else:
    table = pd.DataFrame([row])
table.to_csv(table_path, index=False)
print("\nSaved:", OUT)
