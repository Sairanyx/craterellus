import json
import shutil
import subprocess
from datetime import datetime

from common import CLEAN, FINLAND, RAW, load_catalog, load_labels, save_catalog, unique_name


# the gopro's clock was apparently not set correctly, but it did include the GPS track inside each video.
# so the timestamp can be extracted from the satellite gps data instead.
GOPRO = {
    "mushroom_01.MP4": ("2026-10-25T11:03:28", 60.481393, 22.210098),
    "mushroom_02.MP4": ("2026-10-25T11:04:10", 60.481385, 22.210017),
    "no_mushroom_01.MP4": ("2026-10-25T11:06:54", 60.48126, 22.210116),
    "no_mushroom_02.MP4": ("2026-10-25T11:24:35", 60.482383, 22.211117),
}

FOLDERS = {
    "videos_mushrooms": ("gopro", "1"),
    "videos_no_mushrooms": ("gopro", "0"),
    "videos_drone": ("drone", None),
}


# uses ffprobe program to extract metadata from the videos using the subprocess module.
# returns the metada and info of a given video.
def video_info(path):
    command = ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    info = json.loads(subprocess.run(command, capture_output=True, text=True).stdout)

    # the mp4-files have several tracks like video, audio and gps for example, and this section
    # only extracts the video because the other tracks are not needed for training.
    for stream in info["streams"]:
        if stream["codec_type"] == "video":
            video = stream
            break

    # ffprobe returns the video frame rate as like an obscure fraction(???) for some reason
    # so we break it down into separate frames and seconds components.
    frames, seconds = video["r_frame_rate"].split("/") 
    return {
        "width": video["width"],
        "height": video["height"],
        "fps": round(int(frames) / int(seconds), 2),
        "duration": round(float(info["format"]["duration"]), 2),
        "created": info["format"]["tags"]["creation_time"],  
    }


def main():
    labels = load_labels("dataset/video_labels.csv")
    catalog = load_catalog()
    done = {(row["source"], row["original_name"]) for row in catalog}
    used_names = {row["filename"] for row in catalog}

    # the main loop goes through each file in each folder in alphabetical order.
    for folder, (source, folder_label) in FOLDERS.items():
        for path in sorted((RAW / folder).iterdir()):
            if path.suffix.lower() != ".mp4": # not a video so skip.
                continue        
            if (source, path.name) in done: # already done so skip.
                continue  

            label = folder_label or labels[f"{folder}/{path.name}"]
            info = video_info(path)
            if source == "gopro":
                time_text, lat, lon = GOPRO[path.name]
                taken = datetime.fromisoformat(time_text)
            else:
                utc = datetime.fromisoformat(info["created"])
                taken = utc.astimezone(FINLAND).replace(tzinfo=None)
                lat, lon = "", ""

            name = unique_name(f"{taken:%Y%m%d_%H%M%S}_{source}", ".mp4", used_names)
            label_folder = "mushroom" if label == "1" else "no_mushroom"
            out = CLEAN / "videos" / label_folder / name # this is some weird-ass pathlib operator overloading syntax.
            shutil.copy2(path, out)

            used_names.add(name)
            catalog.append({
                "filename": name,
                "path": f"videos/{label_folder}/{name}",
                "original_name": path.name,
                "source": source,
                "type": "video",
                "has_mushroom": label,
                "time": taken.isoformat(),
                "lat": lat,
                "lon": lon,
                "width": info["width"],
                "height": info["height"],
                "fps": info["fps"],
                "duration": info["duration"],
            })
            print(f"{folder}/{path.name} -> {out}")

    save_catalog(catalog)
    print(f"Done, the catalog has {len(catalog)} rows")


if __name__ == "__main__":
    main()
