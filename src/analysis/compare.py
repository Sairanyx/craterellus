"""Rebuild report tables and figures from tracked experimental artifacts."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset"
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "analysis"
COLORS = ("#287678", "#c47635", "#49688e")
SPLITS = ["train", "val", "test"]


def save_figure(fig, filename):
    fig.savefig(OUTPUT / filename, dpi=240, bbox_inches="tight")
    plt.close(fig)


def dataset_analysis():
    split = pd.read_csv(DATA / "split.csv")
    labels = pd.read_csv(DATA / "label_status.csv")
    binary_labels = pd.read_csv(DATA / "cnn_labels.csv")
    if set(split["split"]) != set(SPLITS) or split.groupby("patch")["split"].nunique().gt(1).any():
        raise ValueError("Invalid split names or a patch appears in multiple splits")

    images = labels.merge(binary_labels, on="filename", validate="one_to_one", how="outer")
    images = images.merge(split, on="filename", validate="one_to_one", how="outer")
    if images[["n_boxes", "target_present", "label"]].isna().any().any():
        raise ValueError("Missing labels for one or more images")
    if not (images["target_present"].eq(images["n_boxes"].gt(0)) & images["label"].eq(images["target_present"])).all():
        raise ValueError("Image labels disagree with instance counts")

    boxes = []
    annotation_files = {path.stem: path for path in (DATA / "labels").glob("*.txt")}
    if set(annotation_files) != {Path(name).stem for name in images["filename"]}:
        raise ValueError("Annotations do not match the label inventory")
    for image in images.itertuples(index=False):
        rows = annotation_files[Path(image.filename).stem].read_text().splitlines()
        if len(rows) != image.n_boxes:
            raise ValueError(f"Annotation count mismatch for {image.filename}")
        for row in rows:
            category, x, y, width, height = map(float, row.split())
            if category != 0 or not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError(f"Invalid YOLO annotation for {image.filename}")
            boxes.append((image.split, width * height))
    box_data = pd.DataFrame(boxes, columns=["split", "relative_area"])

    summary = []
    for name in [*SPLITS, "all"]:
        subset = images if name == "all" else images.loc[images["split"].eq(name)]
        areas = box_data if name == "all" else box_data.loc[box_data["split"].eq(name)]
        patches = subset["patch"].value_counts()
        summary.append({
            "split": name,
            "photos": len(subset),
            "positive": int(subset["label"].sum()),
            "negative": int(subset["n_boxes"].eq(0).sum()),
            "single_instance": int(subset["n_boxes"].eq(1).sum()),
            "multiple_instances": int(subset["n_boxes"].gt(1).sum()),
            "boxes": len(areas),
            "boxes_under_1pct": int(areas["relative_area"].lt(.01).sum()),
            "patches": len(patches),
            "largest_patch_photos": int(patches.iloc[0]),
            "always_positive_accuracy": subset["label"].mean(),
        })
    table = pd.DataFrame(summary)
    table.to_csv(OUTPUT / "dataset_summary.csv", index=False, float_format="%.6f")

    images.groupby(["split", "n_boxes"], dropna=False).size().rename("photos").reset_index().to_csv(
        OUTPUT / "dataset_instance_counts.csv", index=False
    )
    images.dropna(subset=["patch"]).groupby(["split", "patch"]).agg(
        photos=("filename", "size"), positive=("label", "sum"), boxes=("n_boxes", "sum")
    ).reset_index().to_csv(OUTPUT / "dataset_patch_counts.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    counts = table.iloc[:3].set_index("split")
    columns = ["negative", "single_instance", "multiple_instances"]
    counts[columns].plot.bar(stacked=True, color=COLORS, ax=axes[0], rot=0)
    axes[0].set(title="Most photos contain multiple targets", xlabel="Split", ylabel="Photos")
    axes[0].legend(["Zero", "One", "Multiple"], title="Mushrooms per photo", frameon=False)

    percent = box_data["relative_area"].sort_values().reset_index(drop=True) * 100
    axes[1].step(percent, (percent.index + 1) / len(percent) * 100, where="post", color=COLORS[0])
    axes[1].axvline(1, color=COLORS[1], linestyle="--", label="1% of image area")
    axes[1].set(xscale="log", ylim=(0, 100), title="Most annotations cover little of the image",
                xlabel="Bounding box area (% of image, log scale)", ylabel="Cumulative share of boxes (%)")
    axes[1].legend(frameon=False, loc="lower right")
    save_figure(fig, "dataset_composition.png")


CNN_CONFIG = [
    ("Run 1", "whole photo", 224, 32, .001, "Four conv/pool blocks, flatten, dense head; unweighted"),
    ("Run 2", "whole photo", 224, 32, .001, "Run 1 with class weights"),
    ("Run 3", "whole photo", 448, 16, .001, "Larger flatten head; class weights"),
    ("Run 3.1", "whole photo", 448, 16, .0001, "Run 3 with lower learning rate"),
    ("Run 4", "whole photo", 448, 16, .0001, "Class weights, augmentation, dropout, L2, early stopping"),
    ("Run 5", "crop", 224, 32, .0001, "Box-centered and background crops; run 4 regularization"),
    ("Run 6", "crop", 224, 32, .0001, "Five conv blocks, BatchNorm, GAP, run 5 regularization, plateau LR schedule"),
]


def cnn_analysis():
    cnn = RESULTS / "cnn"
    tuning = pd.read_csv(cnn / "tuning_table.csv").set_index("run")
    if len(tuning) != len(CNN_CONFIG):
        raise ValueError("CNN configuration and tuning table have different run counts")

    fig, axes = plt.subplots(7, 2, figsize=(10, 15), layout="constrained")
    fig.suptitle("CNN learning curves by experiment", fontsize=16)
    records = []
    for index, (run, config) in enumerate(zip(tuning.index, CNN_CONFIG, strict=True)):
        name, unit, resolution, batch, lr, techniques = config
        history = pd.read_csv(cnn / run / "history.csv")
        history["epoch"] += 1
        metrics = tuning.loc[run]
        if len(history) != metrics["epochs"]:
            raise ValueError(f"Epoch count mismatch for {run}")
        minimum = history.loc[history["val_loss"].idxmin()]
        # The early runs saved the last epoch. Only runs 4–6 restored the best checkpoint.
        selected = history.iloc[-1] if index < 4 else minimum
        summary = (cnn / run / "summary.txt").read_text()
        params = int(re.search(r"Total params: ([\d,]+)", summary)[1].replace(",", ""))
        records.append({
            "run": name, "run_directory": run, "unit": unit, "resolution_px": resolution,
            "batch_size": batch, "initial_adam_lr": lr, "techniques": techniques,
            "main_change": metrics["what_changed"], "parameters": params, "epochs": len(history),
            "selected_epoch": int(selected["epoch"]), "minimum_val_loss_epoch": int(minimum["epoch"]),
            "selection": "final epoch" if index < 4 else "minimum validation loss",
            "reported_train_accuracy": metrics["train_acc"], "reported_val_accuracy": metrics["val_acc"],
            "reported_accuracy_gap": metrics["train_acc"] - metrics["val_acc"],
            "selected_epoch_train_loss": selected["loss"], "selected_epoch_val_loss": selected["val_loss"],
            "val_balanced_accuracy": metrics["val_bal_acc"], "val_roc_auc": metrics["val_auc"],
        })
        for ax, metric in zip(axes[index], ["accuracy", "loss"], strict=True):
            ax.plot(history["epoch"], history[metric], color=COLORS[0], label="Train")
            ax.plot(history["epoch"], history[f"val_{metric}"], color=COLORS[1], label="Validation")
            ax.axvline(selected["epoch"], color="#555555", linestyle="--", label="Selected epoch")
            ax.set(title=f"{name} · {unit} · {metric}", xlabel="Epoch", xlim=(1, len(history)))
            if metric == "accuracy":
                ax.set_ylim(0, 1.03)
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(frameon=False, loc="lower right", ncol=3, fontsize=8)
    save_figure(fig, "cnn_learning_curves.png")

    summary = pd.DataFrame(records)
    summary.to_csv(OUTPUT / "cnn_runs.csv", index=False, float_format="%.6f")
    baseline = pd.read_csv(OUTPUT / "dataset_summary.csv").set_index("split").loc["val", "always_positive_accuracy"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True,
                             gridspec_kw={"width_ratios": [5, 2]})
    for ax, (unit, group) in zip(axes, summary.groupby("unit", sort=False), strict=True):
        for metric, color, label in zip(
            ["reported_val_accuracy", "val_balanced_accuracy", "val_roc_auc"], COLORS,
            ["Accuracy", "Balanced accuracy", "ROC AUC"], strict=True
        ):
            ax.plot(group["run"], group[metric] * 100, marker="o", color=color, label=label)
        ax.set(title=f"Validation on {unit}s", ylim=(0, 103))
        ax.grid(axis="y", alpha=.2)
    axes[0].axhline(baseline * 100, color="#555555", linestyle="--", label="Always-positive photo accuracy")
    axes[0].set_ylabel("Metric value (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    save_figure(fig, "cnn_validation_metrics.png")


def cnn_test_analysis():
    # These four counts per unit are transcribed from the saved confusion-matrix PNGs.
    # Run 7 applies the run 6 checkpoint, so it has no separate training history.
    records = []
    for unit, threshold, tn, fp, fn, tp in [
        ("photo", .99, 7, 0, 4, 46),
        ("crop", .50, 469, 5, 30, 207),
    ]:
        recall = tp / (tp + fn)
        specificity = tn / (tn + fp)
        records.append({
            "unit": unit, "threshold": threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": (tp + tn) / (tp + tn + fp + fn),
            "balanced_accuracy": (recall + specificity) / 2,
            "precision": tp / (tp + fp), "recall": recall, "specificity": specificity,
            "f1": 2 * tp / (2 * tp + fp + fn),
            "source": f"results/cnn/run7_final_test/confusion_matrix_{unit}s.png",
        })
    pd.DataFrame(records).to_csv(OUTPUT / "cnn_test_metrics.csv", index=False, float_format="%.6f")


def yolo_analysis():
    # Keep one row per evaluation so saved variant exports can use the same schema.
    source = RESULTS / "yolo" / "test_eval" / "test_metrics.json"
    evaluation = json.loads(source.read_text())
    metrics = evaluation["metrics"]
    if evaluation["split"] != "test" or any(not 0 <= value <= 1 for value in metrics.values()):
        raise ValueError(f"Unexpected detector test metrics in {source}")
    record = {
        "variant": "YOLO11s",  # Named by src/yolo/predict.py; JSON identifies the checkpoint path.
        "unit": "box", "split": evaluation["split"], "checkpoint": evaluation["model"],
        "input_size_px": evaluation["imgsz"], "gpu": evaluation["gpu"],
        "image_export_confidence": evaluation["conf_for_images"],
        "precision": metrics["precision"], "recall": metrics["recall"],
        "map50": metrics["mAP50"], "map50_95": metrics["mAP50_95"],
        "map_gap_percentage_points": 100 * (metrics["mAP50"] - metrics["mAP50_95"]),
        "source": source.relative_to(ROOT).as_posix(),
    }
    pd.DataFrame([record]).to_csv(OUTPUT / "yolo_test_metrics.csv", index=False, float_format="%.6f")


def comparison_table():
    cnn = pd.read_csv(OUTPUT / "cnn_test_metrics.csv").set_index("unit").loc["photo"]
    yolo = pd.read_csv(OUTPUT / "yolo_test_metrics.csv").iloc[0]
    rows = [
        ("Training", "Custom Keras CNN trained from scratch", "COCO-pretrained detector fine-tuned on one class"),
        ("Prediction unit", "Photo presence", "Individual mushroom box"),
        ("Test input", "Three window sizes, resized to 224 × 224", f"{yolo.input_size_px} px detector input"),
        ("Aggregation", "Highest window score", "Confidence-ranked predictions with overlap suppression"),
        ("Localization", "Window heatmap for visual guidance", "Coordinates and confidence for each returned box"),
        ("Native test results",
         f"{cnn.accuracy:.2%} accuracy; {cnn.balanced_accuracy:.2%} balanced accuracy; "
         f"{cnn.precision:.2%} photo precision; {cnn.recall:.2%} photo recall",
         f"{yolo.map50:.2%} mAP@50; {yolo.map50_95:.2%} mAP@50–95; "
         f"{yolo.precision:.2%} box precision; {yolo.recall:.2%} box recall"),
        ("Decision settings",
         f"{cnn.threshold:.2f} on validation-selected photo scores",
         f"{yolo.image_export_confidence:.2f} for the separate annotated image export"),
        ("Demo settings", "0.99 for presence, denser sliding windows", "0.50 in Gradio, 0.70 for drone/webcam"),
        ("Project use", "Screen photos for target presence", "Point to individual targets in photos and video"),
    ]
    pd.DataFrame(rows, columns=["dimension", "cnn", "yolo"]).to_csv(
        OUTPUT / "model_comparison.csv", index=False
    )


SLIDE_COLORS = ("#315a82", "#147d78", "#bc642e", "#173047")
YOLO_REFERENCE_PARAMS = {"YOLO11n": 2.6, "YOLO11s": 9.4, "YOLO11m": 20.1}
YOLO_METRICS = ["Precision", "Recall", "mAP@50", "mAP@50–95"]


def slide_bars(ax, labels, values, colors, maximum, number_format):
    bars = ax.barh(labels, values, color=colors, height=.54)
    ax.bar_label(bars, labels=[number_format.format(v) for v in values], padding=8, fontsize=14)
    ax.invert_yaxis()
    ax.set_xlim(0, maximum)
    ax.tick_params(axis="y", labelsize=14, length=0, pad=10)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)


def cnn_architecture_figure():
    runs = pd.read_csv(OUTPUT / "cnn_runs.csv")
    photos = runs["unit"].eq("whole photo")
    previous, final = runs.iloc[-2], runs.iloc[-1]
    reduction = 100 * (1 - final.parameters / previous.parameters)
    gain = 100 * (final.val_balanced_accuracy - previous.val_balanced_accuracy)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7), layout="constrained")
    fig.suptitle("Run 6 improved crop validation with fewer parameters", fontsize=24, weight="bold")
    names = runs["run"].str.replace("Run ", "", regex=False)
    slide_bars(axes[0], names, runs["parameters"] / 1e6,
               [SLIDE_COLORS[0] if photo else SLIDE_COLORS[1] for photo in photos], 14, "{:.2f}M")
    axes[0].set_title(f"Model size · Run 5 to 6: −{reduction:.0f}%", loc="left", fontsize=17)
    axes[0].set_ylabel("CNN run", fontsize=14)

    ax = axes[1]
    ax.axvspan(-.45, 4.5, color=SLIDE_COLORS[0], alpha=.08)
    ax.axvspan(4.5, 6.45, color=SLIDE_COLORS[1], alpha=.12)
    for indices in (runs.index[photos], runs.index[~photos]):
        subset = runs.loc[indices]
        ax.plot(indices, subset["val_balanced_accuracy"] * 100, "o-", color=SLIDE_COLORS[1],
                linewidth=2.5, label="Balanced accuracy" if indices[0] == 0 else None)
        ax.plot(indices, subset["val_roc_auc"] * 100, "s--", color=SLIDE_COLORS[2],
                linewidth=2.5, label="ROC AUC" if indices[0] == 0 else None)
    ax.set(ylim=(0, 105), xlim=(-.45, 6.45), xticks=runs.index, xticklabels=names,
           ylabel="Validation score (%)", xlabel="CNN run")
    ax.set_title(f"Validation · Run 5 to 6: +{gain:.1f} pts balanced accuracy", loc="left", fontsize=16)
    ax.text(2, 9, "Whole photos", ha="center", color=SLIDE_COLORS[0], fontsize=14, weight="bold")
    ax.text(5.5, 9, "Crops", ha="center", color=SLIDE_COLORS[1], fontsize=14, weight="bold")
    ax.legend(loc="center right", frameon=False, fontsize=12)
    ax.tick_params(labelsize=12)
    save_figure(fig, "cnn_architecture_comparison.png")


def final_performance_figures():
    cnn = pd.read_csv(OUTPUT / "cnn_test_metrics.csv").set_index("unit").loc["photo"]
    yolo = pd.read_csv(OUTPUT / "yolo_test_metrics.csv").iloc[0]
    box_scores = 100 * yolo[["precision", "recall", "map50", "map50_95"]].astype(float)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    fig.suptitle("YOLO box scores on the held-out test set", fontsize=24, weight="bold")
    slide_bars(ax, YOLO_METRICS, box_scores, [SLIDE_COLORS[1]] * 2 + [SLIDE_COLORS[0], SLIDE_COLORS[2]],
               113, "{:.2f}%")
    ax.text(0, -.09, f"{yolo.map_gap_percentage_points:.2f} percentage points lower when AP averages "
            "IoU thresholds from 0.50 to 0.95.", transform=ax.transAxes, fontsize=14)
    save_figure(fig, "yolo_detection_performance.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    fig.suptitle("The CNN flags photos. YOLO locates mushrooms.", fontsize=25, weight="bold")
    slide_bars(left, ["Accuracy", "Balanced accuracy", "Photo precision", "Photo recall"],
               100 * cnn[["accuracy", "balanced_accuracy", "precision", "recall"]].astype(float),
               [SLIDE_COLORS[0]] * 4, 124, "{:.1f}%")
    slide_bars(right, YOLO_METRICS, box_scores, [SLIDE_COLORS[1]] * 4, 124, "{:.1f}%")
    left.set_title("CNN · one decision per photo", loc="left", fontsize=18, weight="bold")
    right.set_title("YOLO · one prediction per box", loc="left", fontsize=18, weight="bold")
    left.text(0, -.06, f"{cnn.tp} of {cnn.tp + cnn.fn} positive photos found\n"
              f"{cnn.fp} false alarms across {cnn.tn + cnn.fp} negative photos",
              transform=left.transAxes, fontsize=14)
    right.text(0, -.06, "Box scores depend on matching individual targets.\n"
               "Tighter overlap requirements lower AP.", transform=right.transAxes, fontsize=14)
    save_figure(fig, "cnn_vs_yolo.png")


def detection_example_figure():
    montage_dir = RESULTS / "yolo" / "test_eval"
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    fig.suptitle("One detection can flag a photo and still miss nearby mushrooms",
                 fontsize=21, weight="bold")
    for ax, suffix, title in zip(axes, ["labels", "pred"], ["Ground truth", "YOLO predictions"], strict=True):
        ax.imshow(plt.imread(montage_dir / f"val_batch0_{suffix}.jpg"))
        # Photo 20261025_114413_eddie.jpg is in row 4, column 2 of both montages.
        # Frame the forest image inside the tile, keeping the original overlays.
        ax.set(xlim=(487, 953), ylim=(1854, 1507))
        ax.set_title(title, fontsize=18, weight="bold")
        ax.axis("off")
    axes[0].annotate("Nearby annotated\nmushrooms", xy=(746, 1702), xytext=(538, 1575),
                     color="white", fontsize=13, weight="bold",
                     bbox={"facecolor": SLIDE_COLORS[3], "edgecolor": "none", "pad": 6},
                     arrowprops={"arrowstyle": "->", "color": "white", "lw": 2})
    axes[1].annotate("One visible detection", xy=(770, 1707), xytext=(528, 1798),
                     color="white", fontsize=13, weight="bold",
                     bbox={"facecolor": SLIDE_COLORS[3], "edgecolor": "none", "pad": 6},
                     arrowprops={"arrowstyle": "->", "color": "white", "lw": 2})
    fig.supxlabel("Held-out photo 20261025_114413_eddie.jpg · original test montage overlays", fontsize=13)
    save_figure(fig, "detection_failure_example.png")


def yolo_standard_figure():
    # Published 80-class COCO model specifications at 640 px, independent of this project.
    # https://docs.ultralytics.com/models/yolo11/#performance-metrics
    variants = list(YOLO_REFERENCE_PARAMS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    fig.suptitle("Standard YOLO11 variants scale in size and compute", fontsize=23, weight="bold")
    colors = [SLIDE_COLORS[0], SLIDE_COLORS[1], SLIDE_COLORS[0]]
    slide_bars(axes[0], variants, list(YOLO_REFERENCE_PARAMS.values()), colors, 26, "{:.1f}M")
    slide_bars(axes[1], variants, [6.5, 21.6, 68.1], colors, 86, "{:.1f}B")
    axes[0].set_title("Parameters", fontsize=17, loc="left")
    axes[1].set_title("FLOPs per image", fontsize=17, loc="left")
    fig.supxlabel("Ultralytics standard COCO models at 640 px · reference specifications only", fontsize=14)
    save_figure(fig, "yolo_standard_architecture.png")


def yolo_variant_analysis():
    training = RESULTS / "yolo" / "training"
    fitness = "metrics/mAP50-95(B)"
    records = []
    histories = []
    for variant, reference_params in YOLO_REFERENCE_PARAMS.items():
        folder = training / variant.lower()
        config = yaml.safe_load((folder / "args.yaml").read_text())
        info = json.loads((folder / "run_info.json").read_text())
        history = pd.read_csv(folder / "results.csv")
        history.columns = history.columns.str.strip()
        for key in ("model", "data", "imgsz", "batch", "epochs", "patience", "seed"):
            if config[key] != info[key]:
                raise ValueError(f"{variant}: args.yaml and run_info.json disagree on {key}")
        if config["split"] != "val" or list(history["epoch"]) != list(range(1, len(history) + 1)):
            raise ValueError(f"{variant}: expected a contiguous validation history")
        # Ultralytics detection fitness is mAP@50–95. A rounded tie in the
        # CSV does not establish a unique checkpoint, so retain all tied epochs.
        peak = history.loc[history[fitness].eq(history[fitness].max())]
        best = peak.iloc[-1]
        final = history.iloc[-1]
        record = {
            "variant": variant,
            "run_provenance": "subsequent recovery run" if variant == "YOLO11n" else "original logged run",
            "run_timestamp": info["timestamp"], "run_commit": info["git_commit"],
            "gpu": info["gpu"], "ultralytics": info["ultralytics"], "torch": info["torch"],
            "standard_coco_parameters_m": reference_params,
            "fine_tuned_parameters": None, "epochs_logged": len(history),
            "elapsed_seconds": final["time"], "best_logged_epoch": int(best["epoch"]),
            "peak_fitness_epochs": ",".join(peak["epoch"].astype(str)),
            "val_precision_at_best": best["metrics/precision(B)"],
            "val_recall_at_best": best["metrics/recall(B)"],
            "val_map50_at_best": best["metrics/mAP50(B)"],
            "val_map50_95_at_best": best[fitness],
            "val_map50_peak": history["metrics/mAP50(B)"].max(),
            "val_map50_95_final": final[fitness],
            "observed_lr_pg0_max": history["lr/pg0"].max(),
            "observed_lr_pg0_final": final["lr/pg0"],
            "source": folder.relative_to(ROOT).as_posix(),
        }
        for key in ("model", "data", "split", "pretrained", "cls_remap", "imgsz", "batch", "epochs",
                    "patience", "seed", "deterministic", "amp", "optimizer", "lr0", "lrf", "cos_lr",
                    "warmup_epochs", "momentum", "weight_decay", "nbs", "hsv_h", "hsv_s", "hsv_v",
                    "translate", "scale", "fliplr", "mosaic", "close_mosaic", "mixup", "cutmix",
                    "copy_paste", "degrees", "shear", "perspective", "flipud"):
            record[key] = config[key]
        record["freeze"] = "null" if config["freeze"] is None else str(config["freeze"])
        for loss in ("box", "cls", "dfl"):
            for split in ("train", "val"):
                column = f"{split}/{loss}_loss"
                record[f"{split}_{loss}_loss_at_best"] = best[column]
                record[f"{split}_{loss}_loss_final"] = final[column]
        records.append(record)
        histories.append(history)

    summary = pd.DataFrame(records)
    summary.to_csv(OUTPUT / "yolo_variant_comparison.csv", index=False, float_format="%.6f")
    yolo_variant_figures(summary, histories)


def yolo_variant_figures(summary, histories):
    labels = ["YOLO11n (rerun)", "YOLO11s (selected)", "YOLO11m"]
    colors = [SLIDE_COLORS[0], SLIDE_COLORS[1], SLIDE_COLORS[2]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    fig.suptitle("YOLO11s leads validation mAP by a narrow margin", fontsize=23, weight="bold")
    slide_bars(axes[0], labels, 100 * summary["val_map50_95_at_best"], colors, 76, "{:.2f}%")
    slide_bars(axes[1], labels, summary["standard_coco_parameters_m"], colors, 26, "{:.1f}M")
    axes[0].set_title("Mushroom validation · peak mAP@50–95", fontsize=16, loc="left")
    axes[1].set_title("Published COCO model · parameter count", fontsize=16, loc="left")
    fig.supxlabel("mAP@50–95 averages AP across IoU thresholds from 0.50 to 0.95. "
                    "Parameter counts are for standard models.", fontsize=13)
    save_figure(fig, "yolo_variant_comparison.png")

    fig, (score_ax, *loss_axes) = plt.subplots(1, 4, figsize=(16, 5), layout="constrained",
                                              gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    fig.suptitle("YOLO validation peaks and late-training box loss", fontsize=22, weight="bold")
    for row, history, label, color, ax in zip(summary.itertuples(), histories, labels, colors, loss_axes, strict=True):
        epoch = history["epoch"]
        score_ax.plot(epoch, 100 * history["metrics/mAP50-95(B)"], color=color, label=label, linewidth=1.6)
        score_ax.scatter(row.best_logged_epoch, 100 * row.val_map50_95_at_best, color=color, s=36, zorder=5)
        ax.plot(epoch, history["train/box_loss"], color=color, linewidth=1.8, label="Train")
        ax.plot(epoch, history["val/box_loss"], color=color, linestyle="--", linewidth=1.8, label="Validation")
        ax.axvline(row.best_logged_epoch, color="#666666", linestyle=":", linewidth=1)
        ax.set(title=label, xlabel="Epoch", xlim=(40, 100), ylim=(.5, 1.65))
        ax.grid(axis="y", alpha=.2)
    score_ax.set(title="Validation mAP@50–95", xlabel="Epoch", ylabel="Score (%)", ylim=(0, 68))
    score_ax.legend(loc="lower right", frameon=False, fontsize=10)
    score_ax.grid(axis="y", alpha=.2)
    loss_axes[0].set_ylabel("Box regression loss")
    loss_axes[-1].legend(loc="upper right", frameon=False, fontsize=10)
    fig.supxlabel("Markers and vertical lines indicate each run’s peak validation mAP@50–95.", fontsize=13)
    save_figure(fig, "yolo_learning_curves.png")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dataset_analysis()
    cnn_analysis()
    cnn_test_analysis()
    yolo_analysis()
    comparison_table()
    cnn_architecture_figure()
    final_performance_figures()
    detection_example_figure()
    yolo_standard_figure()
    yolo_variant_analysis()
