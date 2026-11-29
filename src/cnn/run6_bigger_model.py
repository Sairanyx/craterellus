"""
Run 6 is run 5 with a bigger model
Five conv blocks with BatchNorm and GlobalAveragePooling plus a learning rate schedule
About 1M parameters against 2.6M in run 5 because GlobalAveragePooling replaces the big Flatten layer

Result is the best run with balanced accuracy around 0.96 and ROC AUC around 0.99 on validation crops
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
SIZE = 224                                              # crops are saved at 224
BATCH = 32       # 224 fits in the GPU again
LR = 1e-4        # Adam and same as run 4
EPOCHS = 100     # upper limit added and EarlyStopping stops it sooner
RUN_NAME = "run6_bigger_model"
OUT = Path("results/cnn") / RUN_NAME
OUT.mkdir(parents=True, exist_ok=True)


keras.utils.set_random_seed(SEED)                       # same start every run so results can be repeated

section("0. Versions")
print("Python:    ", sys.version.split()[0])
print("TensorFlow:", tf.__version__)
print("GPUs:      ", tf.config.list_physical_devices("GPU"))


# Data

section("1. Data")
train = keras.utils.image_dataset_from_directory(       # folder names become the labels Target_Absent 0 and Target_Present 1
    "dataset/cnn_crops/train",
    label_mode="binary",
    image_size=(SIZE, SIZE),
    batch_size=BATCH, 
    shuffle=True, seed=SEED,                            # new order every epoch but the same in every run
)
val = keras.utils.image_dataset_from_directory(
    "dataset/cnn_crops/val",
    label_mode="binary",
    image_size=(SIZE, SIZE),
    batch_size=BATCH,
    shuffle=False,                                      # fixed order so the labels line up with the predictions
)

print("Classes:", train.class_names)

n_present = len(list(Path("dataset/cnn_crops/train/Target_Present").glob("*.jpg")))
n_absent = len(list(Path("dataset/cnn_crops/train/Target_Absent").glob("*.jpg")))
total = n_present + n_absent
class_weight = {0: total / (2 * n_absent), 1: total / (2 * n_present)}   # the rarer class counts more in the loss
print("Class weights:", class_weight)

augment = keras.Sequential([                            # random changes for the train images only
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.25),
    layers.RandomBrightness(0.2),
    layers.RandomContrast(0.2),
])
class_names = train.class_names                         # saved here because .map() below drops them
train = train.map(lambda x, y: (augment(x, training=True), y))   # a new random version of every image each epoch

# Model 

section("2. Model")
model = keras.Sequential([
    layers.Input(shape=(SIZE, SIZE, 3)),
    layers.Rescaling(1.0 / 255),                        # pixels from 0 to 255 into 0 to 1

    layers.Conv2D(32, (3, 3), activation="relu"),       # each block finds patterns and pooling halves the size
    layers.BatchNormalization(),                        # keeps the values stable so the deeper model trains well
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(256, (3, 3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(256, (3, 3), activation="relu"),
    layers.BatchNormalization(),

    layers.GlobalAveragePooling2D(),                    # one average per feature map instead of Flatten
    layers.Dropout(0.5),                                # switches off half the units at random against overfitting
    layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4)),   # L2 keeps the weights small
    layers.Dropout(0.3),                                # and 30% here
    layers.Dense(1, activation="sigmoid"),              # one score from 0 to 1 where 1 means mushroom
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR),
    loss="binary_crossentropy",                         # the loss for a yes or no question
    metrics=["accuracy"],
)

model.summary()
with open(OUT / "summary.txt", "w") as f:               # the layer table saved to a file
    model.summary(print_fn=lambda line: f.write(line + "\n"))


# Train

section("3. Train")
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),   # stops when val loss stops improving and goes back to the best epoch
    keras.callbacks.ModelCheckpoint(OUT / "model.keras", monitor="val_loss", save_best_only=True),   # saves the model at its best val loss
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),   # halves the learning rate when val loss stalls for 5 epochs
]

history = model.fit(train, validation_data=val, epochs=EPOCHS, class_weight=class_weight,
                    callbacks=callbacks, shuffle=False, verbose=2)   # the dataset already shuffles itself

hist_df = pd.DataFrame(history.history)                 # loss and accuracy of every epoch
hist_df.to_csv(OUT / "history.csv", index_label="epoch")
(OUT / "epochs.txt").write_text(hist_df.round(6).to_string())     # 6 decimals so the small learning rates show

best = hist_df["val_loss"].idxmin()                       # the epoch EarlyStopping went back to
train_acc = hist_df["accuracy"][best]

# Loss and accuracy curves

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
y_true = np.concatenate([y.numpy() for _, y in val]).ravel().astype(int)   # the real labels
y_prob = model.predict(val, verbose=0).ravel()          # the model scores from 0 to 1
y_pred = (y_prob >= 0.5).astype(int)                    # 0.5 or more means mushroom

val_acc = accuracy_score(y_true, y_pred)
val_prec = precision_score(y_true, y_pred, zero_division=0)
val_rec = recall_score(y_true, y_pred, zero_division=0)
val_f1 = f1_score(y_true, y_pred, zero_division=0)
val_bal = balanced_accuracy_score(y_true, y_pred)     # average of "mushrooms right" and "empty right"
val_auc = roc_auc_score(y_true, y_prob)                 # without a threshold how well it ranks mushrooms above empty photos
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

# Confusion matrix picture

disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
disp.plot(cmap="Blues", colorbar=False)
plt.title(f"{RUN_NAME} (val)")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=150)
plt.close()

# One row for the tuning table

row = {
    "run": RUN_NAME,
    "what_changed": "run 5 + 5 conv blocks + BatchNorm + GlobalAveragePooling + LR schedule",
    "train_acc": round(train_acc, 3),
    "val_acc": round(val_acc, 3),
    "gap": round(train_acc - val_acc, 3),
    "val_precision": round(val_prec, 3),
    "val_recall": round(val_rec, 3),
    "val_f1": round(val_f1, 3),
    "val_bal_acc": round(val_bal, 3),
    "val_auc": round(val_auc, 3),
    "epochs": len(hist_df),
    "learnings": "Best run so far with less than half the parameters of run 5. Train and val fall together with almost no gap and the learning rate schedule keeps improving it until epoch 53. Balanced accuracy around 0.96 and ROC AUC around 0.99 on crops.",
}

table_path = Path("results/cnn/tuning_table.csv")
if table_path.exists():
    table = pd.read_csv(table_path)
    table = table[table["run"] != RUN_NAME]             # drop the old row of this run so a rerun replaces it
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
else:
    table = pd.DataFrame([row])
table.to_csv(table_path, index=False)
print("\nSaved:", OUT)
