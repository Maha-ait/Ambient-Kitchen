"""Collect exact classes from the licensed Mendeley Fruits and Vegetables set.

Only selected class folders are imported. The source is CC BY 4.0, but each
candidate remains pending visual review because folder labels alone cannot rule
out mislabeled or unsuitable frames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import urllib.request

from prepare_expanded_dataset import Store, audit, USER_AGENT

DATASET_ID = "73kpfrbcck"
VERSION = 2
PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
CLASS_MAP = {
    "bitter melon": "karela",
    "fig": "fig",
    "kundru": "ivy_gourd",
    "pepper green": "bell_pepper",
    "pepper red": "bell_pepper",
    "sapodilla": "sapodilla",
    "sponge gourd": "sponge_gourd",
    "tomato green": "tomato",
    "tomato red": "tomato",
    "watermelon": "watermelon",
    "orange": "orange",
    "pomegranate": "pomegranate",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--limit-per-class", type=int, default=300)
    args = parser.parse_args()
    if args.limit_per_class < 1:
        parser.error("--limit-per-class must be positive")

    req = urllib.request.Request(API, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as response:
        dataset = json.load(response)
    if dataset.get("version") != VERSION or dataset.get("data_licence", {}).get("short_name") != "CC BY 4.0":
        raise ValueError("Unexpected dataset version or license; expected Mendeley V2, CC BY 4.0")
    files = dataset.get("files", [])
    if len(files) != 1:
        raise ValueError(f"Unexpected dataset layout: expected one archive, got {len(files)}")
    row = files[0]
    details = row["content_details"]
    if not row.get("filename", "").lower().endswith(".rar"):
        raise ValueError("Expected the published RAR archive")
    digest_expected = details["sha256_hash"].lower()
    work = args.work.resolve()
    archives = work / "source-archives"
    archives.mkdir(parents=True, exist_ok=True)
    archive_path = archives / "Fruits-and-Vegetables-Mendeley-V2.rar"
    if not archive_path.exists() or hashlib.sha256(archive_path.read_bytes()).hexdigest() != digest_expected:
        partial = archive_path.with_suffix(".part")
        expected_size = int(details["size"])
        offset = partial.stat().st_size if partial.exists() else 0
        if offset:
            # Verify both ends of an existing partial against the remote object
            # before resuming it. This protects against a truncated/duplicated
            # range from an earlier interrupted attempt.
            try:
                def remote_range(start, end):
                    check = urllib.request.Request(details["download_url"], headers={
                        "User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"})
                    with urllib.request.urlopen(check, timeout=45) as response:
                        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                            raise ValueError("Server did not verify the partial archive range")
                        return response.read(end - start + 1)

                sample = min(4096, offset)
                with partial.open("rb") as existing:
                    first = existing.read(sample)
                    existing.seek(offset - sample)
                    last = existing.read(sample)
                if first != remote_range(0, sample - 1) or last != remote_range(offset - sample, offset - 1):
                    raise ValueError("Partial archive does not match the source")
            except Exception:
                partial.unlink(missing_ok=True)
                offset = 0
        import time
        for attempt in range(16):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= expected_size:
                break
            headers = {"User-Agent": USER_AGENT}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(details["download_url"], headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    append = bool(offset and response.status == 206)
                    content_range = response.headers.get("Content-Range", "")
                    if append and not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError(f"Invalid resume range response: {content_range!r}")
                    if offset and not append:
                        # Range unsupported; safely restart from the response's
                        # beginning rather than duplicating bytes.
                        offset = 0
                        partial.unlink(missing_ok=True)
                    mode = "ab" if append else "wb"
                    with partial.open(mode) as output:
                        while block := response.read(1 << 20):
                            output.write(block)
                            output.flush()
                            if partial.stat().st_size // (8 << 20) != (partial.stat().st_size - len(block)) // (8 << 20):
                                print(f"Downloaded {partial.stat().st_size / (1 << 20):.0f} MiB", flush=True)
                current_size = partial.stat().st_size
                if current_size > expected_size:
                    raise ValueError("Download exceeded the published archive size")
                if current_size == expected_size:
                    break
                print(f"Connection ended at {current_size / (1 << 20):.0f} MiB; resuming", flush=True)
            except (OSError, TimeoutError, urllib.error.URLError):
                if attempt == 15:
                    raise
                time.sleep(min(2 ** attempt, 16))
        if partial.stat().st_size != expected_size or hashlib.sha256(partial.read_bytes()).hexdigest() != digest_expected:
            raise ValueError("Mendeley archive size or SHA-256 did not match published metadata")
        partial.replace(archive_path)

    extracted = work / "source-staging" / "fruits-and-vegetables-v2"
    sentinel = extracted / ".collection-complete"
    if not sentinel.exists():
        extracted.mkdir(parents=True, exist_ok=True)
        listing = subprocess.run(["tar", "-tf", str(archive_path)], check=True,
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
        names = listing.stdout.splitlines()
        root = extracted.resolve()
        for name in names:
            path = PurePosixPath(name.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive member: {name!r}")
            if not (root / Path(*path.parts)).resolve().is_relative_to(root):
                raise ValueError(f"Archive member escapes extraction directory: {name!r}")
        subprocess.run(["tar", "-xf", str(archive_path), "-C", str(extracted)], check=True,
                       env={**os.environ, "TEMP": str(work / "temp"), "TMP": str(work / "temp")})
        sentinel.write_text("verified archive extracted\n", encoding="utf-8")

    candidates = {label: [] for label in set(CLASS_MAP.values())}
    for path in extracted.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        mapped = {CLASS_MAP.get(part.strip().casefold()) for part in path.relative_to(extracted).parts[:-1]}
        mapped.discard(None)
        if len(mapped) == 1:
            candidates[next(iter(mapped))].append(path)
    for paths in candidates.values():
        paths.sort(key=lambda p: hashlib.sha256(p.relative_to(extracted).as_posix().encode()).digest())
    for label, paths in sorted(candidates.items()):
        print(label, len(paths), "source images", flush=True)

    contributors = "; ".join(
        " ".join(x.strip() for x in (person.get("first_name", ""), person.get("last_name", "")) if x.strip())
        for person in dataset.get("contributors", []))
    store = Store(work)
    for label, paths in sorted(candidates.items()):
        imported = 0
        for path in paths:
            if imported >= args.limit_per_class:
                break
            relative = path.relative_to(extracted).as_posix()
            if ("MendeleyFruitsVegetables", relative) in store.keys:
                imported += 1
                continue
            store.save(path.read_bytes(), {
                "source": "MendeleyFruitsVegetables", "entry": relative, "label": label,
                "source_url": PAGE, "download_url": details["download_url"],
                "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "author": contributors, "source_filename": relative,
                "label_status": "needs_visual_review", "group": f"MendeleyFruitsVegetables:{label}",
            })
            imported += 1
        print(label, imported, "selected", flush=True)
    audit(work)


if __name__ == "__main__":
    main()
