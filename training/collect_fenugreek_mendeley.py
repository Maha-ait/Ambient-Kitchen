"""Collect a deduplicated sample from Mendeley's CC BY 4.0 fenugreek dataset."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import urllib.request

from prepare_expanded_dataset import Store, USER_AGENT, audit


DATASET_ID = "hk7mydst66"
VERSION = 2
PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--limit-per-folder", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.limit_per_folder < 1 or args.workers < 1:
        parser.error("limits and worker count must be positive")

    work = args.work.resolve()
    cache = work / "source-metadata"
    cache.mkdir(parents=True, exist_ok=True)
    metadata_path = cache / f"{DATASET_ID}-v{VERSION}.json"
    if metadata_path.exists():
        dataset = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        request = urllib.request.Request(API, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            dataset = json.load(response)
        metadata_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    if dataset.get("version") != VERSION or dataset.get("data_licence", {}).get("short_name") != "CC BY 4.0":
        raise ValueError("Unexpected dataset version or license")

    # Deduplicate identical files within each published folder and select a
    # reproducible sample from both quality folders.
    by_folder = {}
    for row in dataset.get("files", []):
        details = row.get("content_details", {})
        if not details.get("sha256_hash") or not details.get("download_url"):
            continue
        folder = row.get("folder_id")
        by_folder.setdefault(folder, {})[details["sha256_hash"].lower()] = row
    if len(by_folder) != 2:
        raise ValueError(f"Expected two published fenugreek folders, got {len(by_folder)}")

    contributors = "; ".join(
        " ".join(part.strip() for part in (row.get("first_name", ""), row.get("last_name", "")) if part.strip())
        for row in dataset.get("contributors", []))
    store = Store(work)
    selected = []
    for folder, unique in sorted(by_folder.items()):
        rows = list(unique.values())
        random.Random("fenugreek:" + folder).shuffle(rows)
        chosen = rows[:args.limit_per_folder]
        print(f"Folder {folder}: {len(unique)} unique images; selected {len(chosen)}", flush=True)
        selected.extend((folder, row) for row in chosen)

    def download(task):
        folder, row = task
        details = row["content_details"]
        entry = f"{folder}/{row['filename']}/{row['id']}"
        if ("MendeleyFenugreek", entry) in store.keys:
            return 0
        request = urllib.request.Request(details["download_url"], headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read(8_000_001)
        if len(payload) > 8_000_000:
            raise ValueError("Image exceeds the expected size limit")
        if hashlib.sha256(payload).hexdigest() != details["sha256_hash"].lower():
            raise ValueError("Downloaded image SHA-256 does not match Mendeley metadata")
        store.save(payload, {
            "source": "MendeleyFenugreek",
            "entry": entry,
            "label": "fenugreek_leaves",
            "folder_id": folder,
            "source_filename": row["filename"],
            "source_url": PAGE,
            "download_url": details["download_url"],
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "author": contributors,
            "label_status": "needs_visual_review",
        })
        return 1

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in pool.map(download, selected):
            completed += future
    print(f"Imported {completed} new fenugreek review candidates", flush=True)
    audit(work)


if __name__ == "__main__":
    main()
