"""Create a real non-food rejection class using human-boxed Open Images photos.

Downloads to D:/workspace only. Saves the original Flickr author/license records.
Images are not included in the installer; only the trained model is deployed.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import random
import urllib.request

from PIL import Image, ImageOps

root = Path(__file__).resolve().parents[2] / "installer-work/public-data"
root.mkdir(parents=True, exist_ok=True)


def cached(name, url):
    path = root / name
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    return path


classes = dict(csv.reader(cached("oi-classes.csv", "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv").open(encoding="utf-8")))
names = {"Mobile phone", "Book", "Computer keyboard", "Computer mouse", "Remote control", "Shoe", "Scissors", "Pen", "Human hand", "Laptop", "Toy"}
desired = {mid for mid, name in classes.items() if name in names}
print("Non-food source classes:", [classes[mid] for mid in sorted(desired)], flush=True)
boxes = cached("oi-validation-boxes.csv", "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv")
grouped = {}
with boxes.open(encoding="utf-8") as file:
    for row in csv.DictReader(file):
        if row["LabelName"] in desired and row["IsDepiction"] == "0" and row["IsGroupOf"] == "0":
            width = float(row["XMax"]) - float(row["XMin"])
            height = float(row["YMax"]) - float(row["YMin"])
            if min(width, height) > 0.15:
                grouped.setdefault(row["LabelName"], []).append(row)
selected, seen = [], set()
for label, rows in sorted(grouped.items()):
    random.Random(42).shuffle(rows)
    added = 0
    for row in rows:
        if row["ImageID"] not in seen:
            selected.append(row)
            seen.add(row["ImageID"])
            added += 1
        if added >= 35:
            break
metadata = cached("oi-validation-images.csv", "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv")
with metadata.open(encoding="utf-8") as file:
    records = {row["ImageID"]: row for row in csv.DictReader(file) if row["ImageID"] in seen}
destination = root / "indian_produce_dataset/unknown_non_food"
destination.mkdir(parents=True, exist_ok=True)


def download(row):
    identity = row["ImageID"]
    path = destination / (identity + ".jpg")
    if path.exists():
        return
    # The official CVDF Open Images downloader uses this public S3 bucket.
    url = "https://open-images-dataset.s3.amazonaws.com/validation/" + identity + ".jpg"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
            with Image.open(io.BytesIO(content)) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                width, height = image.size
                image = image.crop((int(float(row["XMin"]) * width), int(float(row["YMin"]) * height),
                                    int(float(row["XMax"]) * width), int(float(row["YMax"]) * height)))
                image.thumbnail((512, 512), Image.Resampling.LANCZOS)
                image.save(path, "JPEG", quality=92)
            return
        except Exception:
            if attempt == 2:
                raise


with ThreadPoolExecutor(max_workers=8) as executor:
    list(executor.map(download, selected))
(root / "nonfood_provenance.json").write_text(json.dumps({"boxes": selected, "image_metadata": records}, indent=2), encoding="utf-8")
print("Non-food images:", len(selected), flush=True)
