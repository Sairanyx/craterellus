"""
Craterellus demo app: find suppilovahvero in photos, videos and the live drone
with our own CNN and YOLO.

Run from the repo root: uv run app/gradio/app.py

Tabs:
  Photo    CNN heatmap, YOLO boxes or both side by side with the real labels next to the photo
  Video    a GoPro clip streamed with YOLO boxes next to the original
  Stream   opens the live Tello drone window (app/drone/fly.py)
  Results  CNN and YOLO runs with their final tests and the model comparison
"""

import os
os.environ["YOLO_OFFLINE"] = "1"                   # no online checks so the demo/gradio may run on the Tello Wi-Fi
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"   # same for Gradio
os.environ["KERAS_BACKEND"] = "torch"              # runs the CNN on PyTorch like YOLO: TensorFlow and PyTorch
                                                   # if different CUDA versions are used then it crashes in one process

import random
import subprocess
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from keras.models import load_model
from PIL import Image, ImageOps
from ultralytics import YOLO

sys.path.append("src/cnn")
from heatmap import THRESHOLD, cnn_heatmap

sys.path.append("src/yolo")
from boxes import CONF, draw_boxes


# Settings

CNN_RUNS = Path("results/cnn")                     # curves, confusion matrices and the tuning table
CNN_MODELS = Path("models/cnn")                    # one .keras file per run
TEST_RESULTS = CNN_RUNS / "run7_final_test"
YOLO_MODEL = Path("models/yolo/best.pt")
YOLO_RUNS = Path("results/yolo/training")         # the n s and m runs
YOLO_TEST = Path("results/yolo/test_eval")        # final test of YOLO11s
ANALYSIS = Path("results/analysis")               # comparison graphs
LOGO = Path("assets/name_mushroom.svg").read_text()
TEST_PHOTOS = Path("dataset/yolo/images/test")
LABELS = Path("dataset/labels")
TEST_VIDEOS = Path("dataset/clean/videos")
OUT_VIDEOS = Path("results/videos")                # video pieces while streaming (gitignored)
CHUNK_SECONDS = 2                                  # length of each streamed video piece
CROP_RUNS = ["run5_crops", "run6_bigger_model"]    # trained on crops so they need the sliding window
FINAL_CNN = "run6_bigger_model"
LABEL_COLOR = (255, 0, 200)                        # RGB magenta for the real mushrooms
LINE_CREAM = (232, 220, 200)                       # RGB, the line between the Compare halves


# Models

def cnn_models():
    """Names of all CNN runs in models/cnn, for the dropdowns."""
    return sorted(p.stem for p in CNN_MODELS.glob("run*.keras"))


cnn_loaded = {}                                    # models already loaded so each is loaded only once


def run_cnn(image, run_name):
    """Runs one CNN on a photo and returns the photo with a banner (and the heatmap for crop runs)."""
    if run_name not in cnn_loaded:
        cnn_loaded[run_name] = load_model(CNN_MODELS / f"{run_name}.keras", compile=False)   # only predicting
    model = cnn_loaded[run_name]

    if run_name in CROP_RUNS:                                     # runs 5 and 6: sliding window + heatmap
        out, score = cnn_heatmap(model, image)
        if score >= THRESHOLD:                                    # no %: the top of ~2400 window scores is almost always 100%
            return add_banner(out, "CNN: Mushroom found")
        return add_banner(out, "CNN: No mushroom")

    size = model.input_shape[1]                                   # runs 1 to 4: the whole photo shrunk
    small = cv2.resize(image, (size, size)).astype("float32")
    prob = float(model.predict(small[None], verbose=0)[0, 0])
    if prob >= 0.5:
        return add_banner(image, f"CNN: Mushroom {prob:.0%}")
    return add_banner(image, f"CNN: No mushroom {1 - prob:.0%}")


def run_yolo(image):
    """Runs YOLO on a photo and returns it with amber boxes and the number found."""
    bgr = image[:, :, ::-1].copy()                                # RGB to BGR for YOLO
    result = yolo(bgr, imgsz=960, conf=CONF, verbose=False)[0]
    out = draw_boxes(bgr, result)[:, :, ::-1]                     # back to RGB for Gradio
    n = len(result.boxes)
    if n == 1:
        word = "mushroom"
    else:
        word = "mushrooms"
    return add_banner(out, f"YOLO: {n} {word}")


# Photo tab

def load_photo(path):
    """Opens a photo as an RGB array, turned upright like the phone shows it as we took pictures with our phones."""
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def show_label_photo(path, show_labels):
    """The photo with the real mushrooms (labels), only when the box is ticked."""
    if path is None or not show_labels:
        return None
    out = load_photo(path)
    label = LABELS / (Path(path).stem + ".txt")
    if not label.exists():                                        # uploads and empty photos
        return add_banner(out, "Labels: no mushrooms")

    lines = label.read_text().splitlines()
    h, w = out.shape[:2]
    thick = max(3, w // 300)                                      # line width follows the photo size
    for line in lines:
        _, x, y, bw, bh = map(float, line.split())                # YOLO numbers 0 to 1
        x1, y1 = int((x - bw / 2) * w), int((y - bh / 2) * h)
        x2, y2 = int((x + bw / 2) * w), int((y + bh / 2) * h)
        cv2.rectangle(out, (x1, y1), (x2, y2), LABEL_COLOR, thick)
    word = "mushroom" if len(lines) == 1 else "mushrooms"
    return add_banner(out, f"Labels: {len(lines)} {word}")


def process_photo(path, mode, run_name):
    """Runs the chosen mode on the photo: CNN, YOLO or both side by side."""
    if path is None:
        return None
    image = load_photo(path)

    if mode == "CNN" and run_name:
        return run_cnn(image, run_name)

    if mode == "YOLO" and yolo is not None:
        return run_yolo(image)

    if mode == "Compare" and run_name and yolo is not None:       # CNN left, YOLO right
        line = np.full((image.shape[0], 40, 3), LINE_CREAM, "uint8")
        return np.hstack([run_cnn(image, run_name), line, run_yolo(image)])

    return image


def shuffle_photo():
    """A random test photo, never seen in training."""
    photos = list(TEST_PHOTOS.glob("*.jpg"))
    return str(random.choice(photos))


def add_banner(image, text):
    """Darkens a strip at the top of the image and writes the text centred in it."""
    out = image.copy()
    bar = out.shape[0] // 12                                      # banner height = 1/12 of the image
    out[:bar] = (out[:bar] * 0.3).astype("uint8")                 # darken that strip
    size = bar / 60                                               # text size follows the banner
    thick = max(2, bar // 40)
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
    x = (out.shape[1] - text_w) // 2                              # centred left-right
    y = (bar + text_h) // 2                                       # centred top-bottom
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (232, 220, 200), thick)
    return out


# Video tab

def pick_video():
    """A random GoPro forest clip."""
    videos = list(TEST_VIDEOS.rglob("*_gopro.mp4"))
    return str(random.choice(videos))


def start_chunk(path, fps):
    """Starts ffmpeg to turn the frames we send it into one small video piece."""
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "2560x720", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.PIPE)


def process_video(path):
    """Runs YOLO on every 2nd frame and streams original | YOLO side by side in 2 s pieces."""
    if path is None or yolo is None:
        return
    OUT_VIDEOS.mkdir(parents=True, exist_ok=True)

    for old in OUT_VIDEOS.glob("chunk_*.ts"):                     # remove the pieces from the last video
        old.unlink()

    fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS) / 2        # half the frames, so half the fps
    results = yolo.predict(source=path, stream=True, vid_stride=2, imgsz=960, conf=CONF, verbose=False)

    for i, r in enumerate(results):
        if i % int(fps * CHUNK_SECONDS) == 0:                     # every 2 s: start a new piece
            if i > 0:
                encoder.stdin.close(); encoder.wait(); yield str(piece)
            piece = OUT_VIDEOS / f"chunk_{i}.ts"
            encoder = start_chunk(piece, fps)
        original = add_banner(cv2.resize(r.orig_img, (1280, 720)), "Original")
        boxes = add_banner(cv2.resize(draw_boxes(r.orig_img, r), (1280, 720)), "YOLO")
        both = cv2.hconcat([original, boxes])
        cv2.line(both, (1280, 0), (1280, 720), (200, 220, 232), 6)   # cream line between (BGR)
        encoder.stdin.write(both.tobytes())

    encoder.stdin.close(); encoder.wait(); yield str(piece)       # the last piece


def play_test_video():
    """Streams a random GoPro test clip."""
    yield from process_video(pick_video())


# Stream tab

def launch_drone():
    """Opens the live drone window in its own process (it needs the Tello Wi-Fi)."""
    subprocess.Popen(["uv", "run", "app/drone/fly.py"])
    return "Drone window opened: fly with the PS5 controller, close the window to stop."


# Results tab

def results_table():
    """The tuning table with readable column names and 3 decimals."""
    table = pd.read_csv(CNN_RUNS / "tuning_table.csv")
    table = table.rename(columns={
        "what_changed": "what changed", "train_acc": "train acc", "val_acc": "val acc",
        "val_precision": "precision", "val_recall": "recall", "val_f1": "F1",
        "val_bal_acc": "balanced", "learnings": "what we learned",
    })
    for column in table.columns:
        if table[column].dtype == "float64":
            table[column] = table[column].map(lambda x: f"{x:.3f}")    # always 3 decimals: 1 → 1.000
    return table


def show_run(run_name):
    """Training curves and validation confusion matrix of one run."""
    folder = CNN_RUNS / run_name
    return str(folder / "curves.png"), str(folder / "confusion_matrix.png")


def show_yolo_run(name):
    """Training curves and validation confusion matrix of one YOLO model"""
    folder = YOLO_RUNS / name
    return str(folder / "results.png"), str(folder / "confusion_matrix.png")


# Load the models once at start

if YOLO_MODEL.exists():
    yolo = YOLO(YOLO_MODEL)
    print("YOLO loaded:", YOLO_MODEL)
else:
    yolo = None
    print("YOLO not loaded, showing clean photo")

# Warm-up: load the final CNN and run both models once so the first click in the demo is fast
if (CNN_MODELS / f"{FINAL_CNN}.keras").exists():
    cnn_loaded[FINAL_CNN] = load_model(CNN_MODELS / f"{FINAL_CNN}.keras", compile=False)
    cnn_loaded[FINAL_CNN].predict(np.zeros((1, 224, 224, 3)), verbose=0)
if yolo is not None:
    yolo(np.zeros((960, 960, 3), "uint8"), verbose=False)
print("Models warmed up")


# Layout

with gr.Blocks(title="Craterellus") as app:
    gr.HTML(LOGO, elem_id="logo")

    with gr.Tab("Photo"):
        with gr.Row():
            mode = gr.Radio(["CNN", "YOLO", "Compare"], value="CNN", label="Model")
            run_name = gr.Dropdown(cnn_models(), value=(cnn_models() or [None])[-1], label="CNN run")
            show_labels = gr.Checkbox(label="Show labels (real mushrooms)", value=False)
            shuffle = gr.Button("Shuffle test photo")
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    photo = gr.Image(label="Clean", height=580, type="filepath")    # the path lets us find its label file
                    labels = gr.Image(label="Labels", height=534)
            result = gr.Image(label="Result", height=534)
        inputs = [photo, mode, run_name]
        photo.change(show_label_photo, [photo, show_labels], labels).then(process_photo, inputs, result)   # labels first, then the slow model
        mode.change(process_photo, inputs, result)
        run_name.change(process_photo, inputs, result)
        show_labels.change(show_label_photo, [photo, show_labels], labels)     # no model run, so it is instant
        shuffle.click(shuffle_photo, None, photo)

    with gr.Tab("Video"):
        with gr.Row():
            pick = gr.Button("Load test video")
            upload = gr.Video(label="Or upload your own", height=260, width=400)
        result_video = gr.Video(label="Video", streaming=True, autoplay=True)
        pick.click(play_test_video, None, result_video)
        upload.upload(process_video, upload, result_video)

    with gr.Tab("Stream"):
        launch = gr.Button("Launch drone")
        status = gr.Markdown()
        launch.click(launch_drone, None, status)

    with gr.Tab("Results"):
        with gr.Tab("CNN"):
            gr.Dataframe(results_table(), label="All CNN runs", wrap=True)
            pick_run = gr.Dropdown(cnn_models(), value=(cnn_models() or [None])[-1], label="Show run")
            with gr.Row():
                curves = gr.Image(label="Training curves", height=420, elem_classes="plot")
                matrix = gr.Image(label="Confusion matrix (validation)", height=420, elem_classes="plot")
            pick_run.change(show_run, pick_run, [curves, matrix])
            app.load(show_run, pick_run, [curves, matrix])          # show the picked run as soon as the page opens

            gr.Markdown("### Final test: run 6 on unseen test data")
            gr.Markdown(                                            # numbers from src/cnn/run7_final_test.py
                "| | test crops | test photos |\n"
                "|---|---|---|\n"
                "| accuracy | 0.95 | 0.93 |\n"
                "| balanced accuracy | 0.93 | 0.96 |\n"
                "| precision | 0.98 | 1.00 |\n"
                "| recall | 0.87 | 0.92 |\n"
                "| F1 | 0.92 | 0.96 |\n"
                "| ROC AUC | 0.99 | 0.99 |"
            )
            with gr.Row():
                gr.Image(str(TEST_RESULTS / "confusion_matrix_crops.png"), label="Test crops",
                         height=420, elem_classes="plot")
                gr.Image(str(TEST_RESULTS / "confusion_matrix_photos.png"), label="Test photos (sliding window)",
                         height=420, elem_classes="plot")

        with gr.Tab("YOLO"):
            gr.Markdown(                                            # numbers from results/analysis/yolo_variant_comparison.csv
                "### All YOLO models (validation, best epoch)\n"
                "| model | epochs | minutes | precision | recall | mAP50 | mAP50-95 |\n"
                "|---|---|---|---|---|---|---|\n"
                "| yolo11n | 100 | 41 | 0.81 | 0.75 | 0.84 | 0.60 |\n"
                "| **yolo11s (chosen)** | 100 | 96 | 0.83 | 0.79 | 0.84 | 0.60 |\n"
                "| yolo11m | 100 | 257 | 0.86 | 0.72 | 0.85 | 0.60 |"
            )
            pick_yolo = gr.Dropdown(["yolo11n", "yolo11s", "yolo11m"], value="yolo11s", label="Show model")
            with gr.Row():
                yolo_curves = gr.Image(label="Training curves", height=420, elem_classes="plot")
                yolo_matrix = gr.Image(label="Confusion matrix (validation)", height=420, elem_classes="plot")
            pick_yolo.change(show_yolo_run, pick_yolo, [yolo_curves, yolo_matrix])
            app.load(show_yolo_run, pick_yolo, [yolo_curves, yolo_matrix])

            gr.Markdown("### Final test: YOLO11s on unseen test data")
            gr.Markdown(                                            # numbers from results/yolo/test_eval/test_metrics.json
                "| precision | recall | mAP50 | mAP50-95 |\n"
                "|---|---|---|---|\n"
                "| 0.74 | 0.65 | 0.72 | 0.49 |"
            )
            with gr.Row():
                gr.Image(str(YOLO_TEST / "BoxPR_curve.png"), label="Precision and recall",
                         height=420, elem_classes="plot")
                gr.Image(str(YOLO_TEST / "confusion_matrix.png"), label="Confusion matrix (test)",
                         height=420, elem_classes="plot")

        with gr.Tab("Analysis"):
            for name, caption in [
                ("dataset_composition", "Photos per class and split"),
                ("cnn_learning_curves", "CNN learning curves"),
                ("cnn_validation_metrics", "CNN validation scores per run"),
                ("cnn_architecture_comparison", "CNN models compared"),
                ("yolo_variant_comparison", "YOLO n s and m compared"),
                ("yolo_learning_curves", "YOLO learning curves"),
                ("yolo_standard_architecture", "YOLO model sizes"),
                ("yolo_detection_performance", "YOLO test scores"),
                ("cnn_vs_yolo", "CNN and YOLO compared"),
            ]:
                gr.Image(str(ANALYSIS / f"{name}.png"), label=caption)     # one full graph per row


# Theme: jade and brown like the logo

JADE_BG = "#111c18"        # page background
JADE_BLOCK = "#16241e"     # boxes
JADE_BORDER = "#23372b"    # box edges
TEXT = "#c1c497"           # text
BROWN = "#5b4636"          # buttons and labels
BROWN_HOVER = "#6e5c44"
CREAM = "#e8dcc8"          # text on brown boxes

theme = gr.themes.Soft(
    primary_hue="amber",
    font=gr.themes.GoogleFont("Space Grotesk"),
    font_mono=gr.themes.GoogleFont("Space Grotesk"),        # tables and code in the same font
).set(
    table_even_background_fill_dark=JADE_BLOCK,             # table rows in jade instead of blue
    table_odd_background_fill_dark=JADE_BG,
    table_border_color_dark=JADE_BORDER,
    body_background_fill_dark=JADE_BG,
    background_fill_primary_dark=JADE_BG,
    background_fill_secondary_dark=JADE_BLOCK,
    block_background_fill_dark=JADE_BLOCK,
    block_border_color_dark=JADE_BORDER,
    input_background_fill_dark=JADE_BG,
    body_text_color_dark=TEXT,
    button_primary_background_fill_dark=BROWN,
    button_primary_background_fill_hover_dark=BROWN_HOVER,
    button_primary_text_color_dark=CREAM,
    button_secondary_background_fill_dark=BROWN,
    button_secondary_background_fill_hover_dark=BROWN_HOVER,
    button_secondary_text_color_dark=CREAM,
    block_label_background_fill_dark=BROWN,
    block_label_text_color_dark=CREAM,
    block_title_background_fill_dark=BROWN,
    block_title_text_color_dark=CREAM,
    checkbox_label_background_fill_selected_dark=BROWN,
    checkbox_label_text_color_selected_dark=CREAM,
)

css = """
#logo svg { height: 90px; width: auto; }
.plot img { padding-top: 44px; }
"""

app.launch(theme=theme, css=css, favicon_path="assets/logo.png",
           server_port=7870)                # own port so the browser never shows another Gradio app's icon
