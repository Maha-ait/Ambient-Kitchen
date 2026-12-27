"""Import selected classes from the CC BY 4.0 Mendeley Vegetable Recognition set.

Folder IDs were mapped using a saved contact sheet of one example from each
published folder. Imported images stay pending per-image visual review.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.request

from prepare_expanded_dataset import Store, audit, USER_AGENT

DATASET_ID = "chv7dmvtfm"
VERSION = 1
PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}"
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
FOLDER_LABELS = {
    "ginger": {"8010f82f-d656-4d6d-ab48-36b09ffcaa94", "1663cb7f-e255-4741-9a56-75fcd224da2a"},
    "garlic": {"43cabbf2-bcd5-452d-8202-dfddd04f048c", "afcaff38-7215-4c7c-8aa4-276b62b5eef8"},
    "red_onion": {"0b612768-bc45-4bb5-859b-a0043319e72a", "9db2fa48-e489-4112-9a0d-306bf6fef81a"},
    "potato": {"20c49e87-5089-47b8-a448-81784455e5fe", "9c95876d-d56a-4033-a5c9-f2af18540bae"},
    "carrot": {"fc88321b-3c8b-4c83-8be8-8f55d9d12f3d", "4799dba5-babc-4b88-bbac-08b153a59141"},
    "eggplant": {"58269bae-1712-45b0-a4cf-6b9a260b9ef6", "97c846e7-9d19-4c2d-b392-5bab89841423"},
    "green_chili": {"739eef21-3aef-4072-8b74-51b8969da1ff", "d44f3444-2e72-4e24-8a14-2909fbe04a7b"},
    "tomato": {"7f1102de-c5b5-4af5-909e-8356cd6421d4", "b01e20c2-e2c5-43ce-9abd-6bd35427e4cf"},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--limit-per-class", type=int, default=200)
    parser.add_argument("--labels", nargs="*", default=["ginger"])
    args = parser.parse_args()
    if args.limit_per_class < 1 or set(args.labels) - FOLDER_LABELS.keys():
        parser.error("Use a positive limit and exact supported labels")

    work = args.work.resolve()
    cache = work / "source-metadata"
    cache.mkdir(parents=True, exist_ok=True)
    metadata_path = cache / f"{DATASET_ID}-v{VERSION}.json"
    if metadata_path.exists():
        dataset = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        request = urllib.request.Request(API, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=90) as response:
            dataset = json.load(response)
        metadata_path.write_text(json.dumps(dataset), encoding="utf-8")
    if dataset.get("version") != VERSION or dataset.get("data_licence", {}).get("short_name") != "CC BY 4.0":
        raise ValueError("Unexpected Mendeley dataset version or license")
    authors = "; ".join(
        " ".join(part.strip() for part in (row.get("first_name", ""), row.get("last_name", "")) if part.strip())
        for row in dataset.get("contributors", []))
    store = Store(work)
    for label in args.labels:
        folder_ids = FOLDER_LABELS[label]
        rows_by_folder = {folder_id: [] for folder_id in folder_ids}
        for row in dataset["files"]:
            if row.get("folder_id") in folder_ids:
                rows_by_folder[row["folder_id"]].append(row)
        for folder_rows in rows_by_folder.values():
            folder_rows.sort(key=lambda row: int(Path(row["filename"]).stem))
        per_folder = max(1, args.limit_per_class // len(folder_ids))
        selected = [row for folder_id in sorted(folder_ids)
                    for row in rows_by_folder[folder_id][:per_folder]][:args.limit_per_class]
        total_available = sum(map(len, rows_by_folder.values()))
        print(label, total_available, "source images; selecting", len(selected), flush=True)

        def download(row):
            entry = f"{row['folder_id']}/{row['filename']}/{row['id']}"
            if ("MendeleyVegetableRecognition", entry) in store.keys:
                return 0
            try:
                request = urllib.request.Request(row["content_details"]["download_url"],
                                                 headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(request, timeout=60) as response:
                    payload = response.read(8_000_001)
                if len(payload) > 8_000_000:
                    return 0
                store.save(payload, {
                    "source": "MendeleyVegetableRecognition", "entry": entry, "label": label,
                    "folder_id": row["folder_id"], "source_url": PAGE,
                    "download_url": row["content_details"]["download_url"], "source_filename": row["filename"],
                    "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "author": authors, "label_status": "needs_visual_review",
                    "group": f"MendeleyVegetableRecognition:{label}:{row['folder_id']}",
                })
                return 1
            except Exception as error:
                print("Image download failed", label, row["id"], str(error), flush=True)
                return 0

        with ThreadPoolExecutor(max_workers=8) as pool:
            completed = sum(pool.map(download, selected))
        print(label, completed, "new candidates downloaded", flush=True)
    audit(work)


if __name__ == "__main__":
    main()
