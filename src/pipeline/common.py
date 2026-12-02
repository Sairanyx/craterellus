"""
the file contains some shared helper code for the 3 other files
"""

import csv
from pathlib import Path
from zoneinfo import ZoneInfo

RAW = Path("dataset/raw")
CLEAN = Path("dataset/clean")
CATALOG = CLEAN / "catalog.csv"
FINLAND = ZoneInfo("Europe/Helsinki")

COLUMNS = ["filename", "path", "original_name", "source", "type", "has_mushroom",
           "time", "lat", "lon", "width", "height", "fps", "duration"]


def load_catalog():
    """loads the catalog"""
    if not CATALOG.exists():
        return []
    with open(CATALOG, newline="") as f:
        return list(csv.DictReader(f))


def save_catalog(rows):
    """saves the catalog and is sorted by time and filename"""
    rows.sort(key=lambda row: (row["time"], row["filename"]))
    with open(CATALOG, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def load_labels(path):
    """loads the labels from the label csv files"""
    with open(path, newline="") as f:
        return {row["raw_path"]: row["has_mushroom"] for row in csv.DictReader(f)}


def unique_name(base, extension, used_names):
    """creates unique names for images or videos that are duplicates"""
    name = base + extension
    number = 2
    while name in used_names:
        name = f"{base}_{number}{extension}"
        number += 1
    return name
