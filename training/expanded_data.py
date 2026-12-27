"""Verified inputs and leakage-aware splits shared by local and Colab training."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

from PIL import Image, ImageOps

from produce_catalog import TARGET_LABELS

REJECTION_LABEL = "unknown_non_food"


def load_pinned_splits(work: Path, manifest_path: Path, output: Path):
    """Reuse exact label order/splits on resume; detect changed or escaped image files."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels, splits = manifest["labels"], manifest["splits"]
    if (len(labels) != len(set(labels)) or REJECTION_LABEL not in labels
            or not set(labels) <= TARGET_LABELS | {REJECTION_LABEL}):
        raise ValueError("Pinned manifest has invalid labels")
    seen, groups = set(), {}
    for name in ("train", "validation", "test"):
        counts = Counter()
        for row in splits[name]:
            path = (work / row["file"]).resolve()
            if not path.is_relative_to(work.resolve()):
                raise ValueError("Pinned image path escapes the dataset directory")
            if row["label"] not in labels:
                raise ValueError("Pinned split contains an unexpected label")
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != row["sha256"]:
                raise ValueError(f"Pinned image changed: {path}")
            if actual in seen:
                raise ValueError("Duplicate image in pinned splits")
            seen.add(actual)
            group = row["split_group"]
            if group in groups and groups[group] != name:
                raise ValueError("Capture group crosses pinned splits")
            groups[group] = name
            counts[row["label"]] += 1
            row["absolute_file"] = str(path)
        if any(counts[label] < 3 for label in labels):
            raise ValueError(f"Pinned {name} split has too few independent examples")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "split_manifest.json"
    if destination.resolve() != manifest_path.resolve():
        destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return labels, splits


def difference_hash(image):
    # Canonical across rotations and mirrors: pre-augmented copies must not leak
    # into a held-out split just because their orientation changed.
    gray = ImageOps.grayscale(image)
    values = []
    for flip in (False, True):
        view = ImageOps.mirror(gray) if flip else gray
        for rotation in (None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270):
            oriented = view.transpose(rotation) if rotation is not None else view
            pixels = list(oriented.resize((9, 8)).tobytes())
            values.append(sum(int(pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
                              for y in range(8) for x in range(8)))
    return min(values)


def verified_records(work: Path):
    conflicts = work / "conflicts.jsonl"
    if conflicts.exists() and conflicts.read_text(encoding="utf-8").strip():
        raise ValueError("Resolve contradictory image labels in conflicts.jsonl before training")
    review_path = work / "review.json"
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    records = [json.loads(line) for line in (work / "provenance.jsonl").read_text(encoding="utf-8").splitlines()]
    accepted = []
    seen = {}
    for record in records:
        digest = record["original_sha256"]
        # A dataset folder label is traceable but not a visual review of every photo.
        # Commons search results require explicit acceptance. Rejection overrides both.
        status = review.get(digest)
        if status == "reject" or (record["label_status"] == "needs_visual_review" and status != "accept"):
            continue
        path = (work / record["file"]).resolve()
        if not path.is_relative_to(work.resolve()):
            raise ValueError("Image path escapes dataset directory")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != record["sha256"]:
            raise ValueError(f"Image changed after collection: {path}")
        if actual in seen:
            if seen[actual] != record["label"]:
                raise ValueError(f"Contradictory labels for image {actual}")
            continue
        seen[actual] = record["label"]
        with Image.open(path) as image:
            perceptual = difference_hash(image)
        prepared = {**record, "absolute_file": str(path), "dhash": perceptual}
        if record["source"] in {"BanglaVeg", "FruitNet"}:
            capture = re.search(r"(20\d{6})[_-]?(\d{4})\d{2}", Path(record["entry"]).name)
            if capture:
                # Keep adjacent phone-camera frames from the same minute together.
                prepared["capture_group"] = record["source"] + ":" + ":".join(capture.groups())
        accepted.append(prepared)
    return accepted


def build_splits(records, output: Path, minimum_images=30, required_labels=None):
    """60/20/20 train/validation/test, grouped by photographer/capture/near duplicates.

    Dataset-only web images have unknown capture identity; dHash reduces near-copy
    leakage but does not prove independent subjects. Reports retain that limitation.
    Test is reserved until final evaluation and is not used by early stopping.
    """
    labels = sorted(TARGET_LABELS | {REJECTION_LABEL} if required_labels is None else set(required_labels))
    approved_labels = TARGET_LABELS | {REJECTION_LABEL}
    if not labels or not set(labels) <= approved_labels:
        raise ValueError("Requested split labels contain an unapproved or empty class set")
    if REJECTION_LABEL not in labels:
        raise ValueError("Training splits must include the unknown_non_food rejection class")
    by_label = defaultdict(list)
    for record in records:
        if record["label"] not in labels:
            if required_labels is not None and record["label"] in approved_labels:
                continue
            raise ValueError(f"Unapproved class: {record['label']}")
        by_label[record["label"]].append(record)
    shortages = {label: len(by_label[label]) for label in labels if len(by_label[label]) < minimum_images}
    if shortages:
        raise ValueError(f"Full-catalogue training blocked: need {minimum_images} verified images/class; shortages={shortages}")

    # Union near-identical views and known capture/photographer groups globally,
    # even across different classes. A connected component belongs to one split.
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(j)] = find(i)

    groups, hashes = {}, []
    for i, record in enumerate(records):
        group = record.get("capture_group")
        if record["source"] == "WikimediaCommons":
            group = record["group"]
        if group:
            if group in groups:
                union(i, groups[group])
            else:
                groups[group] = i
        # Conservative screen: <=4 changed bits in the 64-bit difference hash.
        for j, previous in enumerate(hashes):
            if (previous ^ record["dhash"]).bit_count() <= 4:
                union(i, j)
        hashes.append(record["dhash"])
    components = defaultdict(list)
    for i, record in enumerate(records):
        components[find(i)].append(record)
    choices = list(components.values())
    random.Random(42).shuffle(choices)
    choices.sort(key=len, reverse=True)
    counts = {name: Counter() for name in ("train", "validation", "test")}
    ratios = {"train": .60, "validation": .20, "test": .20}
    splits = {name: [] for name in counts}
    for group in choices:
        histogram = Counter(row["label"] for row in group)
        # Greedy class-stratified assignment minimizes relative target deficit.
        def score(name):
            return sum(n * (counts[name][label] / max(1, len(by_label[label]) * ratios[name]))
                       for label, n in histogram.items())
        name = min(counts, key=score)
        component_id = hashlib.sha256("\n".join(sorted(r["original_sha256"] for r in group)).encode()).hexdigest()
        splits[name].extend({**row, "split_group": component_id} for row in group)
        counts[name].update(histogram)
    missing = {name: [label for label in labels if counts[name][label] < 3] for name in counts}
    if any(missing.values()):
        raise ValueError(f"Need more independent images/groups (>=3/class in each split): {missing}")
    output.mkdir(parents=True, exist_ok=True)
    report = {"labels": labels, "counts": {name: dict(counts[name]) for name in counts}, "splits": splits,
              "limitation": "Public dataset capture identities are partly unknown. Near-duplicate grouping does not replace an independent in-store test."}
    (output / "split_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return labels, splits
