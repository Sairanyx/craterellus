"""
Sliding-window CNN on whole photos for the Gradio app.
Same resizing and threshold as run 7. Adds a smaller window and smaller steps for the demo
so small mushrooms and mushrooms between windows are found too.
"""

import numpy as np
from PIL import Image

WINDOWS = [250, 400, 650, 1000]  # window sides in original pixels (250 added for small mushrooms)
THRESHOLD = 0.99                 # photo decision, chosen on the val photos in run 7
TINT_THRESHOLD = 0.95            # lower, only for the amber marking in the demo
MIN_VOTES = 2                    # a spot needs at least 2 windows that agree
AMBER = np.array([255, 176, 0])


def cnn_heatmap(model, image):
    """Returns the photo with mushroom windows tinted amber, and the highest window score."""
    photo = Image.fromarray(image)
    original_size = photo.size
    scale = 3024 / min(photo.size)                   # same scale as our phone photos, so small uploads work too
    photo = photo.resize((round(photo.width * scale), round(photo.height * scale)))
    image = np.array(photo)
    crops = []
    places = []
    for side in WINDOWS:
        step = side // 3                     # a third of the window so fewer mushrooms fall between windows
        for y in range(0, photo.height - side + 1, step):
            for x in range(0, photo.width - side + 1, step):
                crop = photo.crop((x, y, x + side, y + side)).resize((224, 224))
                crops.append(np.array(crop))
                places.append([x, y, side])
    probs = model.predict(np.array(crops), verbose=0).ravel()

    votes = np.zeros(image.shape[:2], "uint8")       # how many windows call each pixel mushroom
    for (x, y, side), p in zip(places, probs):
        if p >= TINT_THRESHOLD:
            x1 = x + side // 4               # only the middle half of the window
            y1 = y + side // 4               # because the mushroom sits in the centre of the training crops
            votes[y1:y1 + side // 2, x1:x1 + side // 2] += 1

    out = image.copy()
    mask = votes >= MIN_VOTES
    out[mask] = (0.6 * image[mask] + 0.4 * AMBER).astype("uint8")
    out = np.array(Image.fromarray(out).resize(original_size))      # back to the uploaded size
    return out, probs.max()