"""
Cuts the 224 x 224 crops from the split photos for CNN run 5
Mushroom crops are a square around each labelled mushroom
The empty crops are random squares with no mushrooms nearby and are 2 per mushroom crop
Each split only uses its own photos
"""

import random
from pathlib import Path

from PIL import Image
from tqdm import tqdm


SEED = 0
SIZE = 224                # the saved crop size
ZOOM = 2.5                # crop side is 2.5 x the longest box side
MIN_SIDE = 128            # smallest crop side in original pixels
EMPTY_PER_MUSHROOM = 2
LABELS = Path("dataset/labels")
PHOTOS = Path("dataset/cnn")
OUT = Path("dataset/cnn_crops")

random.seed(SEED)


def read_mushrooms(photo, image):
    """Returns [x y size] in pixels for every labelled mushroom"""
    label = LABELS / (photo.stem + ".txt")
    mushrooms = []

    if label.exists():
        for line in label.read_text().splitlines():
            _, x, y, w, h = line.split()                   # YOLO numbers from 0 to 1
            x = float(x) * image.width
            y = float(y) * image.height
            size = max(float(w) * image.width, float(h) * image.height)
            mushrooms.append([x, y, size])
    return mushrooms


def save_crop(image, x, y, side, path):
    """Cuts a square around x y and keeps it inside the photo and saves it at 224 x 224"""
    side = min(side, image.width, image.height)
    x = min(max(x, side / 2), image.width - side / 2)      # slide the square back inside the photo
    y = min(max(y, side / 2), image.height - side / 2)
    crop = image.crop((x - side / 2, y - side / 2, x + side / 2, y + side / 2))
    crop.resize((SIZE, SIZE)).save(path)


def mushroom_near(mushrooms, x, y, side):
    """True if any part of a mushroom could be inside the square around x y"""
    for mx, my, size in mushrooms:
        if abs(mx - x) < side + size and abs(my - y) < side + size:
            return True
    return False


for split in ["train", "val", "test"]:
    (OUT / split / "Target_Present").mkdir(parents=True, exist_ok=True)
    (OUT / split / "Target_Absent").mkdir(parents=True, exist_ok=True)

    photos = sorted((PHOTOS / split).glob("*/*.jpg"))
    all_mushrooms = {}
    sides = []

    # 1. Mushroom crops

    for photo in tqdm(photos, desc=f"{split} mushrooms"):
        image = Image.open(photo)
        all_mushrooms[photo] = read_mushrooms(photo, image)
        for i, (x, y, size) in enumerate(all_mushrooms[photo]):
            side = max(size * ZOOM, MIN_SIDE)              # zoom out around the mushroom but never below MIN_SIDE
            save_crop(image, x, y, side, OUT / split / "Target_Present" / f"{photo.stem}_{i}.jpg")
            sides.append(side)

    # 2. Empty crops

    n = 0
    bar = tqdm(total=EMPTY_PER_MUSHROOM * len(sides), desc=f"{split} empty")
    while n < EMPTY_PER_MUSHROOM * len(sides):
        photo = random.choice(photos)
        image = Image.open(photo)
        side = min(random.choice(sides), image.width, image.height)   # same sizes as the mushroom crops so size gives nothing away
        x = random.uniform(side / 2, image.width - side / 2)          # a random spot where the square fits
        y = random.uniform(side / 2, image.height - side / 2)
        if mushroom_near(all_mushrooms[photo], x, y, side):
            continue                                       # too close to a mushroom so try another spot
        save_crop(image, x, y, side, OUT / split / "Target_Absent" / f"{photo.stem}_empty{n}.jpg")
        n += 1
        bar.update(1)
    bar.close()

    print(f"{split}: {len(sides)} mushroom crops, {n} empty crops")