"""Import exact Malabar spinach leaf rows from the licensed DIMPSAR mirror."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.request

from prepare_expanded_dataset import Store, audit


DATASET = "Project-AgML/DIMPSAR_medicinal_leaf_classification"
DATASET_PAGE = "https://data.mendeley.com/datasets/748f8jkphb/3"
MIRROR = "https://huggingface.co/datasets/Project-AgML/DIMPSAR_medicinal_leaf_classification"
AUTHORS = "Pushpa B R; Shobha Rani"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    work = args.work.resolve()
    rows_path = work / "source-metadata" / "dimpsar-malabar-rows.json"
    manifest = json.loads(rows_path.read_text(encoding="utf-8"))
    if manifest.get("dataset") != DATASET or manifest.get("source_doi") != "10.17632/748f8jkphb.3":
        raise ValueError("Unexpected DIMPSAR row manifest")
    if manifest.get("license") != "CC-BY-4.0":
        raise ValueError("DIMPSAR license is not CC BY 4.0")
    rows = manifest.get("malabar_spinach", [])
    if len(rows) != 79:
        raise ValueError(f"Expected 79 Malabar_Spinach rows, found {len(rows)}")

    store = Store(work)
    print(f"Importing {len(rows)} exact Malabar_Spinach leaf photos from {DATASET}", flush=True)

    def import_row(row):
        idx = int(row["idx"])
        entry = f"train-row-{idx}"
        if ("DIMPSARMedicinalLeaves", entry) in store.keys:
            return 0
        try:
            request = urllib.request.Request(row["src"], headers={"User-Agent": "IndianProduceDatasetBuilder/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 200:
                    raise ValueError(f"unexpected HTTP status {response.status}")
                payload = response.read(15 * 1024 * 1024 + 1)
            if len(payload) > 15 * 1024 * 1024:
                raise ValueError("image exceeds 15 MiB safety limit")
            store.save(payload, {
                "source": "DIMPSARMedicinalLeaves",
                "entry": entry,
                "label": "malabar_spinach",
                "source_class": "Malabar_Spinach",
                "source_row": idx,
                "source_url": DATASET_PAGE,
                "download_url": MIRROR,
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "author": AUTHORS,
                "label_status": "needs_visual_review",
            })
            return 1
        except Exception as error:
            print(f"DIMPSAR row {idx} failed: {error}", flush=True)
            return 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = sum(pool.map(import_row, rows))
    print(f"Imported {completed} new Malabar spinach review candidates", flush=True)
    audit(work)


if __name__ == "__main__":
    main()
