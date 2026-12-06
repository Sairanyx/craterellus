"""Rebuild report tables and figures from tracked experimental artifacts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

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


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dataset_analysis()
