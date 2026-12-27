"""Resumable public produce collector. Outputs, cache and provenance stay in --work.

Mendeley class folders supply dataset labels. Commons search results are candidates,
NOT verified examples: review the contact sheets and write review.json before use.
Never infers an edible fruit label from a photograph of that plant's leaves.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import io
import json
from pathlib import Path
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from PIL import Image, ImageDraw, ImageOps

from prepare_public_dataset import RemoteZip
from produce_catalog import load_catalog, TARGET_LABELS

SOURCES = {
    "BanglaVeg": {
        "url": "https://data.mendeley.com/public-files/datasets/b9rvg4f2st/files/815e9f04-3d17-4eaa-9998-c81aeabfd78f/file_downloaded",
        "page": "https://data.mendeley.com/datasets/b9rvg4f2st/4", "license": "CC-BY-4.0",
        "author": "Md Jobayer Ahmed; Ratu Saha; Arpon Kishore Dutta; Mayen Uddin Mojumdar",
        # Generic 'Bean' is not reliably French beans and is deliberately unmapped.
        "map": {"Potato": "potato", "Onion": "red_onion", "Green Chili": "green_chili",
                "Garlic": "garlic", "Radish": "radish", "Ladies Finger": "bhindi",
                "Pointed Gourd": "parwal", "Bitter Melon": "karela", "Brinjal": "eggplant", "Tomato": "tomato"},
    },
    "FruitNet": {
        "url": "https://data.mendeley.com/public-files/datasets/b6fftwbr2v/files/532e56bf-d855-4afd-86fd-2c8c425eb32c/file_downloaded",
        "page": "https://data.mendeley.com/datasets/b6fftwbr2v/2", "license": "CC-BY-4.0",
        "author": "Kailas Patil; Vishal Meshram",
        "map": {"Apple": "apple", "Banana": "banana", "Guava": "guava", "Lime": "lemon_lime",
                "Orange": "orange", "Pomegranate": "pomegranate"},
    },
    "AMCD": {
        "url": "https://data.mendeley.com/public-files/datasets/7rv9wg3ksd/files/f302a107-57f0-41f1-addf-a68fc7f9faa5/file_downloaded",
        "page": "https://data.mendeley.com/datasets/7rv9wg3ksd/2", "license": "CC-BY-4.0",
        "author": "Ahsan Karim; MD TANJUM AN TASHRIF; Mahir Shahariar Hossain; Md Kowsar Ahmed; MD Tufayel Haque Raha; Umme Sara",
        # Mustard is SEED, Taro leaves are LEAVES, neither maps to mustard greens/taro root.
        "map": {"Apple": "apple", "Banana": "banana", "Custard Apple": "custard_apple", "Grapes": "grapes",
                "Jackfruit": "jackfruit", "Jamun": "java_plum", "Lychee": "lychee", "Mango": "mango",
                "Muskmelon": "muskmelon", "Pear": "pear", "Pineapple": "pineapple", "Pomegranate": "pomegranate",
                "Pomelo": "pomelo", "Sapodilla": "sapodilla", "Sweet Orange": "orange", "Tangerine": "orange",
                "Watermelon": "watermelon", "Beetroot": "beetroot", "Bitter Gourd": "karela",
                "Bottle Gourd": "bottle_gourd", "Cabbage": "cabbage", "Capsicum": "bell_pepper",
                "Carrot": "carrot", "Cauliflower": "cauliflower", "Eggplant": "eggplant",
                "Green chili": "green_chili", "Pointed Gourd": "parwal", "Potato": "potato",
                "Pumpkin": "pumpkin", "Radish": "radish", "Red Amaranth": "amaranth_leaves",
                "Sponge Gourd": "sponge_gourd", "Tomato": "tomato", "Turnip": "turnip",
                "Wax Gourd": "ash_gourd", "Yardlong beans": "yardlong_beans"},
    },
}

# Search terms constrain edible parts, but search does not establish ground truth.
COMMONS_QUERIES = {
    "ridge_gourd": ['"Luffa acutangula" fruit', '"ridge gourd"'],
    "ivy_gourd": ['"Coccinia grandis" fruit', '"ivy gourd"'],
    "apple_gourd": ['"tinda"', '"Praecitrullus fistulosus" fruit'],
    "snake_gourd": ['"snake gourd" fruit', '"Trichosanthes cucumerina" fruit'],
    "sweet_potato": ['"sweet potato" tubers'],
    "taro_root": ['"taro" corms', '"Colocasia esculenta" corm'],
    "elephant_foot_yam": ['"elephant foot yam" tuber', '"Amorphophallus paeoniifolius" corm'],
    "green_peas": ['"green peas" pods'],
    "drumstick": ['"Moringa oleifera" pods', '"drumstick" vegetable'],
    "french_beans": ['"green beans" pods'],
    "cluster_beans": ['"cluster beans"', '"Cyamopsis tetragonoloba" pods'],
    "spinach": ['"Spinacia oleracea" leaves', '"spinach" bunch'],
    "fenugreek_leaves": ['"fenugreek" leaves', '"methi" leaves'],
    "mustard_greens": ['"mustard greens"', '"Brassica juncea" leaves'],
    "bathua": ['"Chenopodium album" leaves', '"bathua"'],
    "malabar_spinach": ['"Basella alba" leaves', '"Malabar spinach"'],
    "papaya": ['"papaya" fruit'],
    "indian_gooseberry": ['"Phyllanthus emblica" fruit', '"amla" fruit'],
    "indian_jujube": ['"Ziziphus mauritiana" fruit', '"Indian jujube"'],
    "mulberry": ['"mulberry" fruit'],
    "phalsa": ['"Grewia asiatica" fruit', '"phalsa" fruit', '"falsa" fruit'],
    "sweet_lime": ['"mosambi"', '"Citrus limetta" fruit', '"sweet lime" fruit'],
    "plum": ['"plum" fruit'],
    "peach": ['"peach" fruit'],
    "fig": ['"figs" fruit'],
    "ice_apple": ['"ice apple"', '"nungu"', '"Borassus flabellifer" fruit'],
    "bael": ['"Aegle marmelos" fruit', '"bael" fruit'],
    "wood_apple": ['"Limonia acidissima" fruit', '"wood apple" fruit'],
    "kokum": ['"Garcinia indica" fruit', '"kokum" fruit'],
    "star_fruit": ['"carambola" fruit', '"star fruit"'],
    "ginger": ['"ginger" rhizome'],
}
USER_AGENT = "IndianProduceDatasetBuilder/1.0 (offline scanner research; Python urllib)"


def read_records(work):
    path = work / "provenance.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Store:
    def __init__(self, work):
        self.work = work
        self.records = read_records(work)
        self.keys = {(r["source"], r["entry"]) for r in self.records}
        skipped = work / "skipped.jsonl"
        if skipped.exists():
            self.keys.update((r["source"], r["entry"]) for r in
                             (json.loads(line) for line in skipped.read_text(encoding="utf-8").splitlines()))
        self.hashes = {r["original_sha256"]: r["label"] for r in self.records}
        self.lock = threading.Lock()

    def save(self, payload, record):
        digest = hashlib.sha256(payload).hexdigest()
        with Image.open(io.BytesIO(payload)) as im:
            if min(im.size) < 96:
                return
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            output = io.BytesIO()
            im.save(output, "JPEG", quality=92)
        with self.lock:
            key = record["source"], record["entry"]
            if key in self.keys:
                return
            if digest in self.hashes:
                event = {"source": key[0], "entry": key[1], "sha256": digest,
                         "label": record["label"], "existing_label": self.hashes[digest]}
                filename = "skipped.jsonl" if self.hashes[digest] == record["label"] else "conflicts.jsonl"
                with (self.work / filename).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event) + "\n")
                self.keys.add(key)
                if filename == "conflicts.jsonl":
                    raise ValueError("Identical photo has contradictory labels; resolve conflicts.jsonl before training")
                return
            record.update(original_sha256=digest, sha256=hashlib.sha256(output.getvalue()).hexdigest())
            record.setdefault("transforms", "EXIF transpose; RGB conversion; maximum 512px; JPEG quality 92")
            dest = self.work / "images" / record["label"] / (digest + ".jpg")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(output.getvalue())
            record["file"] = dest.relative_to(self.work).as_posix()
            with (self.work / "provenance.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=True) + "\n")
                stream.flush()
            self.records.append(record)
            self.hashes[digest] = record["label"]
            self.keys.add((record["source"], record["entry"]))
            if len(self.records) % 50 == 0:
                print("Stored", len(self.records), "images", flush=True)


def collect_archives(store, limit):
    for name, source in SOURCES.items():
        remote = RemoteZip(source["url"])
        with zipfile.ZipFile(remote) as archive:
            entries = archive.infolist()
        mapping = {k.casefold(): v for k, v in source["map"].items()}
        groups = {}
        for entry in entries:
            parts = entry.filename.split("/")
            if Path(parts[-1]).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            parent = parts[-2].split("_")[0].casefold()
            label = mapping.get(parent)
            if label:
                groups.setdefault(label, []).append(entry)
        tasks = []
        for label, choices in sorted(groups.items()):
            random.Random(42).shuffle(choices)
            for entry in choices[:limit]:
                if (name, entry.filename) not in store.keys:
                    tasks.append((label, entry))
        print(name, "download tasks:", len(tasks), flush=True)

        def download(task):
            label, entry = task
            try:
                store.save(remote.entry(entry), {
                    "source": name, "entry": entry.filename, "label": label,
                    "source_url": source["page"], "download_url": source["url"],
                    "license": source["license"], "author": source["author"],
                    "label_status": "needs_visual_review" if name == "AMCD" else "dataset_label",
                    "group": name + ":" + label,
                })
            except Exception as error:
                print("Download failed", name, entry.filename, str(error), flush=True)
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(download, tasks))


def api_json(params):
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)


def import_nonfood(store, root):
    provenance = json.loads((root / "nonfood_provenance.json").read_text(encoding="utf-8"))
    for path in sorted((root / "indian_produce_dataset/unknown_non_food").glob("*.jpg")):
        if ("OpenImages", path.stem) in store.keys:
            continue
        row = provenance["image_metadata"][path.stem]
        if row["License"] not in {"http://creativecommons.org/licenses/by/2.0/", "https://creativecommons.org/licenses/by/2.0/"}:
            raise ValueError("Unexpected non-food image license")
        store.save(path.read_bytes(), {"source": "OpenImages", "entry": path.stem,
            "label": "unknown_non_food", "source_url": row["OriginalLandingURL"],
            "download_url": row["OriginalURL"], "author": row["Author"], "license": "CC-BY-2.0",
            "license_url": row["License"], "label_status": "dataset_label",
            "capture_group": "OpenImages:" + row["AuthorProfileURL"],
            "group": "OpenImages:" + path.stem,
            "transforms": "Previously cropped to the human-annotated non-food box; RGB JPEG resized to <=512px."})


def plain(value):
    return html.unescape(re.sub("<[^>]+>", " ", value)).strip()


def collect_commons(store, limit):
    cache = store.work / "commons-metadata"
    cache.mkdir(exist_ok=True)
    last_image_request = 0.
    for label, queries in COMMONS_QUERIES.items():
        found = {}
        for query in queries:
            dest = cache / (hashlib.sha256(query.encode()).hexdigest() + ".json")
            try:
                if dest.exists():
                    data = json.loads(dest.read_text(encoding="utf-8"))
                else:
                    data = api_json({"action": "query", "format": "json", "generator": "search",
                        "gsrsearch": query + " filetype:bitmap", "gsrnamespace": 6, "gsrlimit": limit,
                        "prop": "imageinfo", "iiprop": "url|extmetadata|sha1", "iiurlwidth": 512})
                    if "error" in data:
                        raise ValueError(data["error"])
                    dest.write_text(json.dumps(data, indent=2), encoding="utf-8")
                    time.sleep(1.3)  # Stay below Commons' one-request-per-second guidance.
                for page in data.get("query", {}).get("pages", {}).values():
                    found[page["title"]] = page
            except Exception as error:
                print("Commons metadata failed", label, str(error), flush=True)
        downloaded = 0
        for title, page in sorted(found.items()):
            if ("WikimediaCommons", title) in store.keys:
                downloaded += 1
                continue
            if downloaded >= limit:
                break
            info = page.get("imageinfo", [{}])[0]
            metadata = info.get("extmetadata", {})
            value = lambda key: plain(metadata.get(key, {}).get("value", ""))
            license_name = value("LicenseShortName")
            if not (license_name.startswith(("CC BY", "CC0")) or license_name in {"Public domain", "PD"}):
                continue
            url = info.get("thumburl", info.get("url", ""))
            if not url.startswith("https://upload.wikimedia.org/"):
                continue
            try:
                # Commons metadata is already spaced at 1.3 seconds. Keep the
                # image host at the same pace so bulk review collection does
                # not hammer upload.wikimedia.org and trigger HTTP 429.
                wait = 1.3 - (time.monotonic() - last_image_request)
                if wait > 0:
                    time.sleep(wait)
                last_image_request = time.monotonic()
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=45) as response:
                    payload = response.read(15_000_001)
                if len(payload) > 15_000_000:
                    continue
                store.save(payload, {
                    "source": "WikimediaCommons", "entry": title, "label": label,
                    "source_url": info.get("descriptionurl", ""), "download_url": url,
                    "license": license_name, "license_url": value("LicenseUrl"),
                    "author": value("Artist"), "description": value("ImageDescription"),
                    "label_status": "needs_visual_review",
                    # Same photographer's images stay together during splitting.
                    "group": "Commons:" + value("Artist"),
                })
                downloaded += 1
            except urllib.error.HTTPError as error:
                print("Commons image failed", error.code, title, flush=True)
                if error.code in {429, 503}:
                    print("Server busy: stopping Commons downloads; rerun later.", flush=True)
                    return
            except Exception as error:
                print("Commons image failed", title, str(error), flush=True)
        print("Commons", label, downloaded, "candidate images (review required)", flush=True)


def audit(work):
    records = read_records(work)
    review_path = work / "review.json"
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    counts = Counter(r["label"] for r in records)
    verified = Counter(r["label"] for r in records if review.get(r["original_sha256"]) == "accept")
    eligible = Counter(r["label"] for r in records
                       if review.get(r["original_sha256"]) != "reject"
                       and (r["label_status"] == "dataset_label" or review.get(r["original_sha256"]) == "accept"))
    report = {"target_class_count": len(TARGET_LABELS), "images": len(records),
              "produce_images": sum(r["label"] in TARGET_LABELS for r in records),
              "rejection_images": sum(r["label"] == "unknown_non_food" for r in records),
              "classes_with_candidate_images": sum(counts[label] > 0 for label in TARGET_LABELS),
              "classes_meeting_30_image_gate_before_grouping": sum(eligible[label] >= 30 for label in TARGET_LABELS),
              "classes": [{**row, "downloaded": counts[row["label"]], "reviewed_accepted": verified[row["label"]],
                            "training_eligible": eligible[row["label"]]}
                          for row in load_catalog()],
              "note": "Downloaded images are candidate data, not evidence of a trained or production-validated model."}
    (work / "coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Expanded produce data coverage", "", "No expanded model has been trained by this collector.", "",
             f"Target classes: {len(TARGET_LABELS)}. Produce candidates: {report['produce_images']}. Non-food examples: {report['rejection_images']}.", "",
             f"Classes meeting the provisional 30-image count gate: {report['classes_meeting_30_image_gate_before_grouping']}/{len(TARGET_LABELS)}. Grouping and held-out checks are still required.", "",
             "Dataset folder labels are provisional; questionable sources and search results require visual review.", "",
             "| Class | Downloaded | Visually accepted | Eligible before grouping |", "|---|---:|---:|---:|"]
    lines += [f'| {r["label"]} | {r["downloaded"]} | {r["reviewed_accepted"]} | {r["training_eligible"]} |' for r in report["classes"]]
    (work / "COVERAGE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sheets = work / "review-sheets"
    sheets.mkdir(exist_ok=True)
    for label in sorted(TARGET_LABELS):
        rows = [r for r in records if r["label"] == label]
        if not rows:
            continue
        for start in range(0, len(rows), 60):
            part = rows[start:start + 60]
            sheet = Image.new("RGB", (1000, ((len(part) + 7) // 8) * 125 + 30), "white")
            draw = ImageDraw.Draw(sheet)
            draw.text((5, 5), label + " / " + str(start), fill="black")
            for offset, row in enumerate(part):
                x, y = (offset % 8) * 125, 30 + (offset // 8) * 125
                with Image.open(work / row["file"]) as image:
                    thumb = ImageOps.contain(image, (122, 100))
                    sheet.paste(thumb, (x, y))
                draw.text((x, y + 101), str(start + offset) + " " + row["original_sha256"][:10], fill="black")
            sheet.save(sheets / f"{label}-{start:04d}.jpg", quality=90)
    print("Coverage:", len(counts.keys() & TARGET_LABELS), "/", len(TARGET_LABELS), "classes;", len(records), "images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--archives", action="store_true")
    parser.add_argument("--commons", action="store_true")
    parser.add_argument("--import-nonfood", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be 1..100")
    store = Store(args.work)
    if args.archives:
        collect_archives(store, args.limit)
    if args.commons:
        collect_commons(store, args.limit)
    if args.import_nonfood:
        import_nonfood(store, args.import_nonfood)
    audit(args.work)


if __name__ == "__main__":
    main()
