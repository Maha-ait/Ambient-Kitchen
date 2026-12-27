"""Package the public candidate data and verified training code, never an installer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from efficientnet_lite0_trainable import BASE_SHA256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.backbone.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected backbone file")
    code = Path(__file__).resolve().parent
    files = ["produce_catalog.csv", "produce_catalog.py", "prepare_public_dataset.py",
             "prepare_expanded_dataset.py", "prepare_inaturalist_candidates.py", "expanded_data.py",
             "efficientnet_lite0_trainable.py", "export_produce_model.py", "train_expanded_produce.py",
             "verify_expanded_training.py", "test_expanded_data.py", "requirements-expanded.txt",
             "EXPANDED_TRAINING.md", "EXPANDED_DATA_SOURCES.md"]
    records = [json.loads(line) for line in (args.work / "provenance.jsonl").read_text(encoding="utf-8").splitlines()]
    coverage = json.loads((args.work / "coverage.json").read_text(encoding="utf-8"))
    readme = (
        "INDIAN PRODUCE: 71-CLASS TRAINING PREPARATION PACKAGE\n\n"
        "THIS IS NOT AN INSTALLER OR A COMPLETED TRAINED MODEL.\n"
        "The phone installer still contains its previous seven-class model.\n\n"
        f"Target produce classes: {coverage['target_class_count']}\n"
        f"Candidate images: {len(records)} (including non-food rejection examples)\n"
        "Search/observation photos and the AMCD source need visual review.\n"
        "Read data/COVERAGE.md for the actual counts and training/EXPANDED_TRAINING.md for the workflow.\n"
        "No class names have been added to the Android model without training.\n\n"
        "Extract to D: on Windows. TensorFlow and a Python environment are not bundled.\n"
        "The official, unchanged EfficientNet-Lite0 backbone is included for reproducible training.\n"
        "All source-image licenses and attribution are retained in data/provenance.jsonl.\n"
    )
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("START HERE.txt", readme)
        for name in files:
            archive.write(code / name, "training/" + name)
        for path in sorted((code / "vendor").iterdir()):
            if path.is_file():
                archive.write(path, "training/vendor/" + path.name)
        archive.write(args.backbone, "backbone/efficientnet_lite0.tflite")
        archive.write(code / "vendor/LICENSE", "backbone/LICENSE")
        for name in ["coverage.json", "COVERAGE.md", "provenance.jsonl", "review.json",
                     "training-implementation-verification.json", "source-review-notes.json"]:
            path = args.work / name
            if path.is_file():
                archive.write(path, "data/" + name)
        for row in records:
            path = (args.work / row["file"]).resolve()
            if not path.is_relative_to(args.work.resolve()):
                raise ValueError("Image escapes dataset folder")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Image changed since provenance was recorded")
            archive.write(path, "data/" + row["file"].replace("\\", "/"))
        for path in sorted((args.work / "review-sheets").glob("*.jpg")):
            archive.write(path, "data/review-sheets/" + path.name)
    with zipfile.ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Training package CRC check failed")
        if any(name.lower().endswith((".keystore", ".apk", ".exe")) for name in archive.namelist()):
            raise ValueError("Unexpected installer or private key in training package")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix(".sha256").write_text(digest + "  " + args.output.name + "\n", encoding="ascii")
    print(json.dumps({"package": str(args.output), "bytes": args.output.stat().st_size,
                      "sha256": digest, "status": "training_preparation_only"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
