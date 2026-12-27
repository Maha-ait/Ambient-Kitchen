"""Create contact sheets and full-hash indexes for candidate source review."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", default=["AMCD", "iNaturalist", "WikimediaCommons"])
    args = parser.parse_args()
    records_path = args.work / "provenance.jsonl"
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    review_path = args.work / "review.json"
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    destination = args.work / "review-by-source"
    destination.mkdir(parents=True, exist_ok=True)
    index = {}
    selected = [row for row in records if row.get("source") in set(args.sources)
                and row.get("label_status") == "needs_visual_review"
                and row["original_sha256"] not in review]
    keys = sorted({(row["source"], row["label"],
                   row.get("folder_id", "") if row["source"] == "MendeleyVegetableRecognition" else "")
                   for row in selected})
    for source, label, folder_id in keys:
        rows = sorted((row for row in selected if row["source"] == source and row["label"] == label
                       and (source != "MendeleyVegetableRecognition" or row.get("folder_id", "") == folder_id)),
                      key=lambda row: (row.get("source_filename", row.get("entry", "")),
                                       row["original_sha256"]))
        safe = f"{source}-{label}" + (f"-{folder_id}" if folder_id else "")
        safe = safe.replace("/", "_")
        sheet = Image.new("RGB", (1000, ((len(rows) + 7) // 8) * 128 + 32), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((5, 5), f"{source} / {label} / {len(rows)} candidates", fill="black")
        hashes = []
        for offset, row in enumerate(rows):
            x, y = (offset % 8) * 125, 32 + (offset // 8) * 128
            with Image.open(args.work / row["file"]) as image:
                thumb = ImageOps.contain(image.convert("RGB"), (122, 100))
                sheet.paste(thumb, (x, y))
            draw.text((x, y + 101), f"{offset} {row['original_sha256'][:10]}", fill="black")
            hashes.append(row["original_sha256"])
        sheet.save(destination / f"{safe}.jpg", quality=90)
        index[safe] = [{"index": i, "original_sha256": digest,
                        "entry": rows[i].get("source_filename", rows[i].get("entry", ""))}
                       for i, digest in enumerate(hashes)]
    (destination / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"Created {len(index)} source contact sheets in {destination}", flush=True)


if __name__ == "__main__":
    main()
