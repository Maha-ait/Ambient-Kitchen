"""Import a reproducible, visually-reviewable subset of raw jujube photos.

The Mendeley archive is validated before images are read; augmented copies are
deliberately excluded to avoid synthetic duplicates and split leakage.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import random
import zipfile

from prepare_expanded_dataset import Store, audit


PAGE = "https://data.mendeley.com/datasets/3mtdhrwgfr/5"
DOWNLOAD = "https://data.mendeley.com/public-files/datasets/3mtdhrwgfr/files/92526eca-a2bb-438c-924f-0072c5aff720/file_downloaded"
EXPECTED_SHA256 = "d29832839109e730434b89557d33a6efda710babbe61c8e4ba5cddf72259e2dd"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--limit-per-condition", type=int, default=100)
    args = parser.parse_args()
    if args.limit_per_condition < 1:
        parser.error("--limit-per-condition must be positive")

    archive_path = args.archive.resolve()
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError("Raw JujubeBruiseNet archive hash mismatch")

    store = Store(args.work.resolve())
    imported = 0
    with zipfile.ZipFile(archive_path) as archive:
        groups = {"bruised": [], "healthy": []}
        for info in archive.infolist():
            if info.is_dir() or PurePosixPath(info.filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            parts = PurePosixPath(info.filename).parts
            if len(parts) == 3 and parts[0] == "jujube-raw" and parts[1] in groups:
                groups[parts[1]].append(info)
        if any(len(entries) != 732 for entries in groups.values()):
            raise ValueError(f"Unexpected raw archive class counts: { {key: len(value) for key, value in groups.items()} }")

        for condition, entries in groups.items():
            random.Random(42).shuffle(entries)
            selected = entries[:args.limit_per_condition]
            completed = 0
            for info in selected:
                entry = info.filename
                if ("JujubeBruiseNet", entry) in store.keys:
                    continue
                payload = archive.read(info)
                store.save(payload, {
                    "source": "JujubeBruiseNet",
                    "entry": entry,
                    "label": "indian_jujube",
                    "source_condition": condition,
                    "source_url": PAGE,
                    "download_url": DOWNLOAD,
                    "license": "CC-BY-4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "author": "Md Arham Tabib; Sumyia Sabrin Liza; Md Mizanur Rahman",
                    "label_status": "needs_visual_review",
                })
                completed += 1
            imported += completed
            print(f"{condition}: {completed} new review candidates from {len(selected)} selected of {len(entries)} raw images", flush=True)

    print(f"Imported {imported} new raw jujube candidates", flush=True)
    audit(args.work.resolve())


if __name__ == "__main__":
    main()
