"""Import exact produce classes from Mendeley Data's CC BY 4.0 VegNet archive.

Only class folders with a defensible match to the target catalogue are mapped.
Every imported image remains pending individual visual review.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import urllib.request
import zipfile

from prepare_expanded_dataset import Store, audit, USER_AGENT
from prepare_public_dataset import RemoteZip


DATASET_ID = "68zgy243yb"
VERSION = 2
PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
ARCHIVE_URL = "https://data.mendeley.com/public-files/datasets/68zgy243yb/files/970dab46-fbde-4fb2-9ca8-18dcb1d92dc5/file_downloaded"

# Folder spellings are taken from the archive listing, with the trailing image
# count removed. Ambiguous classes (for example, flat bean vs French bean) are
# deliberately left unmapped.
FOLDER_LABELS = {
    "ash gourd": "ash_gourd",
    "beetroot": "beetroot",
    "bitter melon": "karela",
    "bottle gourd": "bottle_gourd",
    "capsicum": "bell_pepper",
    "carrots": "carrot",
    "cauliflower": "cauliflower",
    "chili": "green_chili",
    "eggplant": "eggplant",
    "elephant foot yam": "elephant_foot_yam",
    "garlic": "garlic",
    "ginger": "ginger",
    "green papaya": "papaya",
    "green spinach": "spinach",
    "lime": "lemon_lime",
    "okra": "bhindi",
    "onion": "red_onion",
    "pointed gourd": "parwal",
    "potato": "potato",
    "pumpkin": "pumpkin",
    "radish": "radish",
    "red amaranth": "amaranth_leaves",
    "smooth luffa": "sponge_gourd",
    "snake gourd": "snake_gourd",
    "tomato": "tomato",
    "yardlong bean": "yardlong_beans",
    # This folder is a tuber class, but its contents must be visually checked
    # because "Arum lobe" may contain leaves as well as edible corms.
    "arum lobe": "taro_root",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--limit-per-class", type=int, default=150)
    parser.add_argument("--workers", type=int, default=3,
                        help="Concurrent archive range requests; keep modest for the public host")
    parser.add_argument("--labels", nargs="*", choices=sorted(set(FOLDER_LABELS.values())))
    args = parser.parse_args()
    if args.limit_per_class < 1 or args.workers < 1:
        parser.error("--limit-per-class and --workers must be positive")

    work = args.work.resolve()
    metadata_dir = work / "source-metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = metadata_dir / f"{DATASET_ID}-v{VERSION}.json"
    if metadata_path.exists():
        dataset = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        request = urllib.request.Request(API, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            dataset = json.load(response)
        metadata_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    if dataset.get("version") != VERSION or dataset.get("data_licence", {}).get("short_name") != "CC BY 4.0":
        raise ValueError("Unexpected dataset version or license; expected Mendeley V2, CC BY 4.0")
    rows = dataset.get("files", [])
    if len(rows) != 1 or rows[0].get("filename") != "VegNet_Vegiteble_Dataset.zip":
        raise ValueError("Unexpected VegNet archive layout")
    archive_details = rows[0]["content_details"]
    if (int(archive_details["size"]) != 2_978_936_504
            or archive_details["sha256_hash"].lower() != "4d3b556fed6775f7c20d47c98df0525562cd9669d85da5c3c3b897ecde466012"):
        raise ValueError("VegNet public archive metadata changed; inspect it before importing")

    remote = RemoteZip(ARCHIVE_URL)
    with zipfile.ZipFile(remote) as archive:
        images = [entry for entry in archive.infolist()
                  if not entry.is_dir() and Path(entry.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}]
    by_label = defaultdict(list)
    for entry in images:
        parts = entry.filename.replace("\\", "/").split("/")
        if len(parts) < 3:
            continue
        folder = parts[-2].rsplit("-", 1)[0].strip().casefold()
        label = FOLDER_LABELS.get(folder)
        if label and (not args.labels or label in args.labels):
            by_label[label].append(entry)
    if not by_label:
        raise ValueError("No target class folders matched; refusing an empty import")

    store = Store(work)
    selected = []
    for label, choices in sorted(by_label.items()):
        random.Random(42).shuffle(choices)
        chosen = choices[:args.limit_per_class]
        print(f"{label}: selected {len(chosen)} of {len(choices)} archive images", flush=True)
        selected.extend((label, entry) for entry in chosen if ("VegNet", entry.filename) not in store.keys)

    contributors = "; ".join(
        " ".join(part.strip() for part in (row.get("first_name", ""), row.get("last_name", "")) if part.strip())
        for row in dataset.get("contributors", []))

    def import_image(task):
        label, entry = task
        try:
            payload = remote.entry(entry)
            parts = entry.filename.replace("\\", "/").split("/")
            folder = parts[-2].rsplit("-", 1)[0].strip()
            store.save(payload, {
                "source": "VegNet",
                "entry": entry.filename,
                "label": label,
                "source_class": folder,
                "source_filename": entry.filename,
                "source_url": PAGE,
                "download_url": ARCHIVE_URL,
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "author": contributors,
                "label_status": "needs_visual_review",
            })
            return 1
        except Exception as error:
            print(f"VegNet image failed {label} {entry.filename}: {error}", flush=True)
            return 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = sum(pool.map(import_image, selected))
    print(f"Imported {completed} new VegNet candidates from {len(selected)} selected archive entries", flush=True)
    audit(work)


if __name__ == "__main__":
    main()
