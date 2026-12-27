"""Repackage the already-built application with verified, trained model assets.

The caller zipaligns and signs the resulting unsigned APK using Android tools.
Never includes training images or private signing keys.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--base-apk", type=Path, required=True)
parser.add_argument("--assets", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
names = {"custom_indian_produce.tflite", "produce_labels.txt", "produce_manifest.json"}
manifest = json.loads((args.assets / "produce_manifest.json").read_text(encoding="utf-8"))
model = (args.assets / "custom_indian_produce.tflite").read_bytes()
labels, allowed = manifest["labels"], manifest["allowed_labels"]
if (manifest["version"] != 1 or model[4:8] != b"TFL3"
        or hashlib.sha256(model).hexdigest() != manifest["model_sha256"]
        or manifest["input_mean"] != 127.5 or manifest["input_std"] != 127.5):
    raise ValueError("Invalid model checksum or preprocessing contract")
if (len(labels) < 2 or len(labels) != len(set(labels))
        or any(not re.fullmatch(r"[a-z][a-z0-9_]*", label) for label in labels)
        or (args.assets / "produce_labels.txt").read_text(encoding="utf-8").splitlines() != labels):
    raise ValueError("Invalid or mismatched output label order")
if (not allowed or len(allowed) != len(set(allowed)) or not set(allowed) < set(labels)
        or "unknown_non_food" not in labels
        or set(allowed) & {"unknown_non_food", "unknown_produce", "background"}):
    raise ValueError("Invalid produce whitelist or missing non-food rejection class")
args.output.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(args.base_apk) as original, zipfile.ZipFile(args.output, "w") as target:
    for item in original.infolist():
        upper = item.filename.upper()
        if upper.startswith("META-INF/") and (upper.endswith((".RSA", ".DSA", ".EC", ".SF")) or upper == "META-INF/MANIFEST.MF"):
            continue
        if item.filename in {"assets/" + name for name in names}:
            continue
        if item.filename == "assets/PRODUCE_MODEL_README.txt":
            continue
        # Rewriting the archive drops unreachable bytes left by incremental builds.
        target.writestr(item, original.read(item.filename))
    for name in sorted(names):
        target.writestr("assets/" + name, (args.assets / name).read_bytes(), compress_type=zipfile.ZIP_STORED)
with zipfile.ZipFile(args.output) as artifact:
    assert artifact.testzip() is None
    assert all("assets/" + name in artifact.namelist() for name in names)
    assert not any("mobilenet_v2" in name or "imagenet_labels" in name for name in artifact.namelist())
print("APK assets verified:", ", ".join(manifest["allowed_labels"]))
