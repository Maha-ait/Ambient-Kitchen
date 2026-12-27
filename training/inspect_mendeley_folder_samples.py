"""Make a labeled visual key for an unauthenticated Mendeley dataset's folder IDs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import urllib.request

from PIL import Image, ImageDraw, ImageOps

from prepare_expanded_dataset import USER_AGENT


def main():
    dataset_id, version, output = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    output.mkdir(parents=True, exist_ok=True)
    cache = output / f"{dataset_id}-v{version}-metadata.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
    else:
        request = urllib.request.Request(f"https://data.mendeley.com/public-api/datasets/{dataset_id}",
                                         headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=90) as response:
            data = json.load(response)
        if data.get("version") != version or data.get("data_licence", {}).get("short_name") != "CC BY 4.0":
            raise ValueError("Unexpected version or license")
        cache.write_text(json.dumps(data), encoding="utf-8")
    groups = {}
    for row in data["files"]:
        groups.setdefault(row["folder_id"], []).append(row)
    tasks = []
    for folder, rows in groups.items():
        rows.sort(key=lambda row: int(Path(row["filename"]).stem) if Path(row["filename"]).stem.isdigit() else row["filename"])
        chosen = rows[len(rows) // 2]
        tasks.append((folder, len(rows), chosen))

    def download(task):
        folder, count, row = task
        path = output / f"{folder}.jpg"
        if not path.exists():
            request = urllib.request.Request(row["content_details"]["download_url"],
                                             headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read(8_000_001))
        return folder, count, row, path

    with ThreadPoolExecutor(max_workers=4) as pool:
        sampled = sorted(pool.map(download, tasks))
    sheet = Image.new("RGB", (1000, ((len(sampled) + 3) // 4) * 230), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (folder, count, row, path) in enumerate(sampled):
        x, y = (i % 4) * 250, (i // 4) * 230
        with Image.open(path) as image:
            thumb = ImageOps.contain(image.convert("RGB"), (240, 195))
            sheet.paste(thumb, (x, y))
        draw.text((x + 3, y + 198), f"{folder} | {count} files | {row['filename']}", fill="black")
    sheet.save(output / "folder-samples.jpg", quality=90)
    print(json.dumps({"folders": [{"folder_id": f, "files": n, "sample_filename": r["filename"]}
                                for f, n, r, _ in sampled]}, indent=2))


if __name__ == "__main__":
    main()
