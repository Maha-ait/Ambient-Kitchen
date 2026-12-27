"""Collect grouped raw taro-corm photos from a licensed Indian dataset."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import random
import urllib.request
import zipfile

from prepare_expanded_dataset import Store, USER_AGENT, audit
from prepare_public_dataset import RemoteZip


DATASET_ID = "b2mvj3kjfx"
VERSION = 2
PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
ARCHIVE_SIZE = 10_505_022_067
ARCHIVE_SHA256 = "5117f7b8ddce1086204a74c1e5724b1994f62d629f0091f9dd7fbac8bfc5ae33"
ARCHIVE_URL = "https://data.mendeley.com/public-files/datasets/b2mvj3kjfx/files/60ef24cd-86c7-48db-b385-59dbf7f03611/file_downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--capture-groups", type=int, default=40)
    parser.add_argument("--images-per-group", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.capture_groups, args.images_per_group, args.workers) < 1:
        parser.error("capture group, image, and worker limits must be positive")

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
    if len(files) != 1 or files[0].get("filename") != "Nature's Best vs. Bruised A Veggie Evaluation.zip":
        raise ValueError("Unexpected Nature's Best archive layout")
    details = files[0].get("content_details", {})
    if int(details.get("size", 0)) != ARCHIVE_SIZE or details.get("sha256_hash", "").lower() != ARCHIVE_SHA256:
        raise ValueError("Nature's Best archive metadata changed; inspect before importing")

    remote = RemoteZip(ARCHIVE_URL)
    with zipfile.ZipFile(remote) as archive:
        entries = [info for info in archive.infolist()
                   if not info.is_dir() and PurePosixPath(info.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}]
    groups = defaultdict(list)
    for info in entries:
        parts = PurePosixPath(info.filename).parts
        # Accept only files under the published Taro root class. This excludes
        # leaves and stems from unrelated arum/taro folders.
        try:
            class_index = next(i for i, part in enumerate(parts) if part.strip().casefold() == "taro root")
        except StopIteration:
            continue
        if class_index + 2 >= len(parts):
            continue
        relative_group = "/".join(parts[class_index + 1:-1])
        if relative_group:
            groups[relative_group].append(info)
    if len(groups) < args.capture_groups:
        raise ValueError(f"Only {len(groups)} independent taro-root groups found")

    rng = random.Random(42)
    group_names = sorted(groups)
    rng.shuffle(group_names)
    chosen_groups = group_names[:args.capture_groups]
    selected = []
    for group_name in chosen_groups:
        images = sorted(groups[group_name], key=lambda info: info.filename)
        rng.shuffle(images)
        selected.extend((group_name, info) for info in images[:args.images_per_group])
    print(f"Selected {len(selected)} raw images from {len(chosen_groups)} taro-root capture groups", flush=True)

    authors = "; ".join(
        " ".join(part.strip() for part in (row.get("first_name", ""), row.get("last_name", "")) if part.strip())
        for row in dataset.get("contributors", []))
    store = Store(work)

    def import_image(task):
        group_name, info = task
        if ("NaturesBestTaro", info.filename) in store.keys:
            return 0
        try:
            payload = remote.entry(info)
            store.save(payload, {
                "source": "NaturesBestTaro",
                "entry": info.filename,
                "label": "taro_root",
                "source_condition": "/".join(PurePosixPath(info.filename).parts[-3:-1]),
                "capture_group": "NaturesBestTaro:" + group_name,
                "source_url": PAGE,
                "download_url": ARCHIVE_URL,
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "author": authors,
                "label_status": "needs_visual_review",
            })
            return 1
        except Exception as error:
            print(f"Taro image failed {info.filename}: {error}", flush=True)
            return 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = sum(pool.map(import_image, selected))
    print(f"Imported {completed} new taro-root review candidates", flush=True)
    audit(work)


if __name__ == "__main__":
    main()
