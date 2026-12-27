"""Download the licensed Indian Fruits-40 7z archive and import exact labels."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.request

import py7zr

from prepare_expanded_dataset import Store, audit, USER_AGENT


DATASET_ID = "bg3js4z2xt"
PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/1"
CLASS_MAP = {
    "apple": "apple",
    "orange": "orange",
    "mango": "mango",
    "pomegranate": "pomegranate",
    "tomato": "tomato",
}


def safe_extract(archive_path: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    root = output.resolve()
    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        names = archive.getnames()
        for name in names:
            normalized = name.replace("\\", "/")
            path = PurePosixPath(normalized)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive member: {name!r}")
            target = (root / Path(*path.parts)).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Archive member escapes extraction directory: {name!r}")
        archive.extractall(path=root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--limit-per-class", type=int, default=400)
    args = parser.parse_args()
    if args.limit_per_class < 1:
        parser.error("--limit-per-class must be positive")

    request = urllib.request.Request(
        f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        dataset = json.load(response)
    if dataset.get("data_licence", {}).get("short_name") != "CC BY 4.0":
        raise ValueError("Unexpected Indian Fruits-40 license")
    file_rows = dataset.get("files", [])
    if len(file_rows) != 1 or not file_rows[0].get("filename", "").lower().endswith(".7z"):
        raise ValueError("Unexpected Indian Fruits-40 archive layout")
    file_row = file_rows[0]
    details = file_row["content_details"]
    work = args.work.resolve()
    archives = work / "source-archives"
    archives.mkdir(parents=True, exist_ok=True)
    archive_path = archives / "Indian-Fruits-40.7z"
    digest_expected = details["sha256_hash"].lower()
    if not archive_path.exists() or hashlib.sha256(archive_path.read_bytes()).hexdigest() != digest_expected:
        temporary = archive_path.with_suffix(".part")
        expected_size = int(details["size"])
        offset = temporary.stat().st_size if temporary.exists() else 0
        if offset >= expected_size:
            offset = 0
        request_headers = {"User-Agent": USER_AGENT}
        if offset:
            request_headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(details["download_url"], headers=request_headers)
        digest = hashlib.sha256()
        if offset:
            with temporary.open("rb") as existing:
                for block in iter(lambda: existing.read(1 << 20), b""):
                    digest.update(block)
        with urllib.request.urlopen(request, timeout=90) as response:
            if offset and response.status == 206:
                mode = "ab"
                received = offset
            else:
                mode = "wb"
                received = 0
                digest = hashlib.sha256()
            with temporary.open(mode) as output:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    received += len(block)
                    if received // (8 << 20) != (received - len(block)) // (8 << 20):
                        print(f"Downloaded {received / (1 << 20):.0f} MiB", flush=True)
        if received != expected_size or digest.hexdigest() != digest_expected:
            raise ValueError("Indian Fruits-40 archive size/hash does not match the public metadata")
        temporary.replace(archive_path)

    extracted = work / "source-staging" / "indian-fruits-40"
    sentinel = extracted / ".collection-complete"
    if not sentinel.exists():
        safe_extract(archive_path, extracted)
        sentinel.write_text("verified archive extracted\n", encoding="utf-8")

    candidates = {label: [] for label in CLASS_MAP.values()}
    for path in extracted.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        labels = {CLASS_MAP.get(part.strip().casefold()) for part in path.relative_to(extracted).parts[:-1]}
        labels.discard(None)
        if len(labels) == 1:
            candidates[next(iter(labels))].append(path)
    for paths in candidates.values():
        paths.sort(key=lambda path: hashlib.sha256(
            path.relative_to(extracted).as_posix().encode("utf-8")).digest())
    for label, paths in sorted(candidates.items()):
        print(f"{label}: {len(paths)} images available", flush=True)

    store = Store(work)
    tasks = []
    for label, paths in sorted(candidates.items()):
        for path in paths[:args.limit_per_class]:
            relative = path.relative_to(extracted).as_posix()
            if ("IndianFruits40", relative) not in store.keys:
                tasks.append((label, path, relative))

    contributors = "; ".join(
        " ".join(part for part in (row.get("first_name", "").strip(),
                                   row.get("last_name", "").strip()) if part)
        for row in dataset.get("contributors", []))

    def import_image(task):
        label, path, relative = task
        store.save(path.read_bytes(), {
            "source": "IndianFruits40",
            "entry": relative,
            "label": label,
            "source_url": PAGE,
            "download_url": details["download_url"],
            "license": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "author": contributors,
            "source_filename": relative,
            "label_status": "dataset_label",
            "group": f"IndianFruits40:{label}",
        })

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(import_image, tasks))
    audit(work)


if __name__ == "__main__":
    main()
