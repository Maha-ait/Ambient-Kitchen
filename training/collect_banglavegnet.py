"""Import exact-class BanglaVegNet market photos into the expanded dataset.

BanglaVegNet is published on Mendeley Data under CC BY 4.0. Its API exposes
individual files, sometimes with a low-resolution duplicate for the same
filename. This collector keeps the smallest usable copy per source filename, maps only
explicit catalogue matches, and retains the source author, license and hashes.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

from PIL import Image, UnidentifiedImageError

from prepare_expanded_dataset import Store, audit, USER_AGENT


DATASET_ID = "rtx9ngb68j"
VERSION = 2
PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
LICENSES = {"CC BY 4.0", "CC-BY-4.0"}

# Do not guess from generic categories such as beans, chili or gooseberry.
CLASS_MAP = {
    "ash gourd": "ash_gourd",
    "beetroot": "beetroot",
    "bitter melon": "karela",
    "bottle gourd": "bottle_gourd",
    "cabbage": "cabbage",
    "capsicum": "bell_pepper",
    "carrots": "carrot",
    "cauliflower": "cauliflower",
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
    "raddish": "radish",
    "snake gourd": "snake_gourd",
    "taro": "taro_root",
    "tomato": "tomato",
    "yardlong bean": "yardlong_beans",
    "red amaranth": "amaranth_leaves",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=300,
                        help="Maximum selected source filenames per class")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    request = urllib.request.Request(API, headers={"User-Agent": USER_AGENT,
                                                     "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        dataset = json.load(response)
    license_name = dataset.get("data_licence", {}).get("short_name", "")
    if license_name not in LICENSES or dataset.get("version") != VERSION:
        raise ValueError(f"Unexpected dataset version/license: {dataset.get('version')}, {license_name}")
    authors = "; ".join(
        " ".join(part for part in (row.get("first_name", "").strip(),
                                   row.get("last_name", "").strip()) if part)
        for row in dataset.get("contributors", [])
    )

    # Files include 224px copies and multi-megabyte copies of the same named
    # capture in separate folders. The 224px copies retain enough pixels for the
    # 224px classifier input and make this large public collection practical.
    # Keep one usable copy per source filename, preferring the smallest copy at
    # or above 8 KB; Store rejects images whose actual dimensions are too small.
    selected = {}
    for item in dataset.get("files", []):
        match = re.match(r"^(.*?)_\d+\.(?:jpe?g|png)$", item.get("filename", ""), re.I)
        if not match:
            continue
        source_class = match.group(1).strip().casefold()
        label = CLASS_MAP.get(source_class)
        if not label or int(item.get("size", 0)) < 3_000:
            continue
        previous = selected.get((label, item["filename"]))
        if previous is None or int(item.get("size", 0)) < int(previous.get("size", 0)):
            selected[(label, item["filename"])] = item

    by_label = {}
    for (label, _), item in selected.items():
        by_label.setdefault(label, []).append(item)
    tasks = []
    store = Store(args.work)
    imported_filenames = {r.get("source_filename") for r in store.records
                           if r.get("source") == "BanglaVegNet"}
    for label, rows in sorted(by_label.items()):
        rows.sort(key=lambda row: row["filename"].casefold())
        kept = rows[:args.limit]
        tasks.extend((label, row) for row in kept
                     if ("BanglaVegNet", row["id"]) not in store.keys
                     and row["filename"] not in imported_filenames)
        print(f"{label}: {len(kept)} source captures", flush=True)

    def download(task):
        label, item = task
        info = item.get("content_details", {})
        url = info.get("download_url")
        if not url or info.get("content_type", "").split(";")[0] not in {
                "image/jpeg", "image/png"}:
            return
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        payload = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = response.read(20_000_001)
                break
            except urllib.error.HTTPError as error:
                if error.code not in {429, 503} or attempt == 2:
                    print(f"Download failed {item['filename']} ({label}): HTTP {error.code}", flush=True)
                    return
                time.sleep(5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt == 2:
                    print(f"Download failed {item['filename']} ({label}): {error}", flush=True)
                    return
                time.sleep(2 ** attempt)
        if payload is None:
            return
        if len(payload) > 20_000_000:
            return
        try:
            with Image.open(io.BytesIO(payload)) as image:
                image.verify()
        except (UnidentifiedImageError, OSError) as error:
            print(f"Skipping invalid image {item['filename']} ({label}): {error}", flush=True)
            return
        store.save(payload, {
            "source": "BanglaVegNet",
            "entry": item["id"],
            "label": label,
            "source_url": PAGE,
            "download_url": url,
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "author": authors,
            "source_filename": item["filename"],
            "source_sha256": info.get("sha256_hash", ""),
            "label_status": "dataset_label",
            "group": f"BanglaVegNet:{label}",
        })

    with ThreadPoolExecutor(max_workers=6) as executor:
        for _ in executor.map(download, tasks):
            pass
    audit(args.work)


if __name__ == "__main__":
    main()
