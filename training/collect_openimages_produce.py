"""Collect human-boxed produce object crops from the Open Images validation set."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import urllib.request

from PIL import Image, ImageOps

from prepare_expanded_dataset import Store, audit, USER_AGENT


CLASS_MAP = {
    "Apple": "apple",
    "Banana": "banana",
    "Cabbage": "cabbage",
    "Carrot": "carrot",
    "Common fig": "fig",
    "Grape": "grapes",
    "Lemon (plant)": "lemon_lime",
    "Mango": "mango",
    "Orange (fruit)": "orange",
    "Peach": "peach",
    "Pear": "pear",
    "Pineapple": "pineapple",
    "Pomegranate": "pomegranate",
    "Potato": "potato",
    "Pumpkin": "pumpkin",
    "Radish": "radish",
    "Tomato": "tomato",
}
LICENSES = {
    "http://creativecommons.org/licenses/by/2.0/",
    "https://creativecommons.org/licenses/by/2.0/",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True,
                        help="Directory containing the previous Open Images source CSV files")
    parser.add_argument("--limit-per-class", type=int, default=60)
    args = parser.parse_args()
    class_file = args.source_cache / "oi-classes.csv"
    boxes_file = args.source_cache / "oi-validation-boxes.csv"
    images_file = args.source_cache / "oi-validation-images.csv"
    for path in (class_file, boxes_file, images_file):
        if not path.is_file():
            raise FileNotFoundError(path)

    classes = dict(csv.reader(class_file.open(encoding="utf-8")))
    ids = {mid: CLASS_MAP[name] for mid, name in classes.items() if name in CLASS_MAP}
    grouped = {label: [] for label in CLASS_MAP.values()}
    with boxes_file.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            label = ids.get(row["LabelName"])
            if not label or row["IsDepiction"] != "0" or row["IsGroupOf"] != "0":
                continue
            width = float(row["XMax"]) - float(row["XMin"])
            height = float(row["YMax"]) - float(row["YMin"])
            if min(width, height) < 0.12:
                continue
            grouped[label].append(row)

    metadata = {}
    with images_file.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["License"] in LICENSES:
                metadata[row["ImageID"]] = row

    selected = []
    for label, rows in sorted(grouped.items()):
        random.Random("openimages:" + label).shuffle(rows)
        seen, added = set(), 0
        for row in rows:
            image_id = row["ImageID"]
            if image_id not in metadata or image_id in seen:
                continue
            selected.append((label, row, metadata[image_id]))
            seen.add(image_id)
            added += 1
            if added >= args.limit_per_class:
                break
        print(f"{label}: {added} licensed boxed images selected", flush=True)

    store = Store(args.work)

    def download(task):
        label, box, row = task
        image_id = row["ImageID"]
        entry = f"{image_id}:{box['XMin']},{box['YMin']},{box['XMax']},{box['YMax']}"
        if ("OpenImagesProduce", entry) in store.keys:
            return
        url = f"https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = response.read(30_000_001)
            if len(payload) > 30_000_000:
                return
            with Image.open(io.BytesIO(payload)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                width, height = image.size
                x0 = max(0, min(width - 1, int(float(box["XMin"]) * width)))
                y0 = max(0, min(height - 1, int(float(box["YMin"]) * height)))
                x1 = max(x0 + 1, min(width, int(float(box["XMax"]) * width)))
                y1 = max(y0 + 1, min(height, int(float(box["YMax"]) * height)))
                crop = image.crop((x0, y0, x1, y1))
                output = io.BytesIO()
                crop.save(output, format="JPEG", quality=94)
                crop_payload = output.getvalue()
            store.save(crop_payload, {
                "source": "OpenImagesProduce",
                "entry": entry,
                "label": label,
                "source_url": row["OriginalLandingURL"],
                "download_url": row["OriginalURL"],
                "license": "CC-BY-2.0",
                "license_url": row["License"],
                "author": row["Author"],
                "photographer": row["AuthorProfileURL"],
                "source_image_id": image_id,
                "source_image_sha1": row["OriginalMD5"],
                "box_xyxy_normalized": [float(box[k]) for k in ("XMin", "YMin", "XMax", "YMax")],
                "label_status": "dataset_label",
                "capture_group": "OpenImages:" + image_id,
                "group": "OpenImages:" + image_id,
                "transforms": "Human-annotated Open Images box crop; EXIF transpose; RGB; resized to <=512px.",
            })
        except Exception as error:
            print("Open Images crop failed", label, image_id, type(error).__name__, str(error), flush=True)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(download, selected))
    audit(args.work)


if __name__ == "__main__":
    main()
