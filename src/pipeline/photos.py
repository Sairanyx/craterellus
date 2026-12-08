"""
converts raw HEIC file into .jpeg and yeets them to the catalog with time and gps info from exif

for every photo in dataset/raw/photos_*:
* turn it upright and save it as .jpg
* name the file after the timestamp
* catagorize the photo into a /no_mushroom or /mushroom folder
* add the image info to the catalog.csv
* skips photos already done so you can spam the script safely
"""

from datetime import datetime, timezone

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from common import CLEAN, FINLAND, RAW, load_catalog, load_labels, save_catalog, unique_name

register_heif_opener() 

# maps the folders to the source in form of a dict
FOLDERS = {"photos_eddie": "eddie", "photos_benjamin": "benjamin", "photos_drone": "drone"}


def time_taken(path, exif):
    """"""
    if path.parent.name == "photos_drone":
        # adding timezone info to the drone photo timestamp
        utc = datetime.strptime(path.name[:15], "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        return utc.astimezone(FINLAND).replace(tzinfo=None)

    # extract timestamp for exif data
    text = exif.get_ifd(0x8769)[0x9003]
    return datetime.strptime(text, "%Y:%m:%d %H:%M:%S")


def gps(exif):
    """Takes latitude and longitude from the images. If none is found it just returns empty strings."""
    g = exif.get_ifd(0x8825)
    if 2 not in g:
        return "", ""
    lat = float(g[2][0]) + float(g[2][1]) / 60 + float(g[2][2]) / 3600   # format the coordinate data correctly
    lon = float(g[4][0]) + float(g[4][1]) / 60 + float(g[4][2]) / 3600
    return round(lat, 6), round(lon, 6)


def main():
    labels = load_labels("dataset/photo_labels.csv")
    catalog = load_catalog()
    done = {(row["source"], row["original_name"]) for row in catalog}
    used_names = {row["filename"] for row in catalog}

    for folder, source in FOLDERS.items():
        for path in sorted((RAW / folder).iterdir()):
            if path.suffix.lower() not in (".heic", ".jpg"):
                continue  # skips files that are not image files which is pretty much only .gitkeep :DD
            if (source, path.name) in done:
                continue  # already converted so also skip.

            label = labels[f"{folder}/{path.name}"]
            image = Image.open(path)
            exif = image.getexif()
            taken = time_taken(path, exif)
            lat, lon = gps(exif)

            # turns the photos the right way and saves them as .jpg with quality=95
            upright = ImageOps.exif_transpose(image)
            name = unique_name(f"{taken:%Y%m%d_%H%M%S}_{source}", ".jpg", used_names)
            label_folder = "mushroom" if label == "1" else "no_mushroom"
            out = CLEAN / "photos" / label_folder / name 
            upright.save(out, quality=95, exif=upright.getexif(), icc_profile=image.info.get("icc_profile"))

            used_names.add(name)
            catalog.append({   # saves the images as catalog entries
                "filename": name,
                "path": f"photos/{label_folder}/{name}",
                "original_name": path.name,
                "source": source,
                "type": "photo",
                "has_mushroom": label,
                "time": taken.isoformat(),
                "lat": lat,
                "lon": lon,
                "width": upright.width,
                "height": upright.height,
                "fps": "",
                "duration": "",
            })
            print(f"{folder}/{path.name} -> {out}")

    save_catalog(catalog)


if __name__ == "__main__":
    main()
