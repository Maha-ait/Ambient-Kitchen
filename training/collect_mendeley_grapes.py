"""Collect a small, reviewable grape subset from a licensed Mendeley archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import random
import urllib.request
import zipfile

from prepare_expanded_dataset import Store, USER_AGENT, audit
from prepare_public_dataset import RemoteZip


DATASET_ID = "d7t99ykjkx"
VERSION = 1
PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
ARCHIVE_SIZE = 298_855_403
ARCHIVE_SHA256 = "142c8249c2048e525540fa0e54e8934a99276c22544645034133230940b552df"
ARCHIVE_URL = "https://data.mendeley.com/public-files/datasets/d7t99ykjkx/files/947d98f3-1b90-4c67-9d81-d5502a0d932a/file_downloaded"
VARIANTS = {"grapes_black", "grapes_green", "grapes_red"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--limit-per-variant", type=int, default=35)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.limit_per_variant, args.workers) < 1:
        parser.error("limits must be positive")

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
        raise ValueError("Unexpected Mendeley dataset version or license")
    files = dataset.get("files", [])
    if len(files) != 1 or files[0].get("filename") != "Dataset_main.zip":
        raise ValueError("Unexpected fruit archive layout")
    details = files[0].get("content_details", {})
    if int(details.get("size", 0)) != ARCHIVE_SIZE or details.get("sha256_hash", "").lower() != ARCHIVE_SHA256:
        raise ValueError("Fruit archive metadata changed; inspect before importing")

    remote = RemoteZip(ARCHIVE_URL)
    with zipfile.ZipFile(remote) as archive:
        entries = [info for info in archive.infolist()
                   if not info.is_dir() and PurePosixPath(info.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}
                   and len(PurePosixPath(info.filename).parts) >= 3
                   and PurePosixPath(info.filename).parts[-2].casefold() in VARIANTS]
    by_variant = {variant: [] for variant in sorted(VARIANTS)}
    for info in entries:
        by_variant[PurePosixPath(info.filename).parts[-2].casefold()].append(info)
    if any(len(items) < args.limit_per_variant for items in by_variant.values()):
        raise ValueError(f"Unexpected grape variant counts: { {key: len(value) for key, value in by_variant.items()} }")

    rng = random.Random(42)
    selected = []
    for variant, items in by_variant.items():
        rng.shuffle(items)
        selected.extend((variant, info) for info in items[:args.limit_per_variant])
    store = Store(work)
    authors = "; ".join(
        " ".join(part.strip() for part in (row.get("first_name", ""), row.get("last_name", "")) if part.strip())
        for row in dataset.get("contributors", []))
    print(f"Selected {len(selected)} grape images from {len(by_variant)} class folders", flush=True)

    def import_image(task):
        variant, info = task
        if ("MendeleyFruitVarieties", info.filename) in store.keys:
            return 0
        try:
            store.save(remote.entry(info), {
                "source": "MendeleyFruitVarieties",
                "entry": info.filename,
                "label": "grapes",
                "source_condition": variant,
                "source_url": PAGE,
                "download_url": ARCHIVE_URL,
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "author": authors,
                "label_status": "needs_visual_review",
            })
            return 1
        except Exception as error:
            print(f"Grape image failed {info.filename}: {error}", flush=True)
            return 0

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = sum(pool.map(import_image, selected))
    print(f"Imported {completed} new grape review candidates", flush=True)
    audit(work)


if __name__ == "__main__":
    main()
