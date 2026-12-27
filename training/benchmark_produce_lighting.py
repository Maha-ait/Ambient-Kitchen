"""Validation-only comparison of saved classifiers under fixed synthetic lighting.

No test images are read. This diagnoses robustness; it cannot establish real-phone accuracy.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--weights", action="append", required=True, help="name=checkpoint path")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = args.output.parent / ".benchmark-cache"
    cache.mkdir(exist_ok=True)
    os.environ["TEMP"] = os.environ["TMP"] = str(cache)
    import numpy as np
    import tensorflow as tf
    from efficientnet_lite0_trainable import build_backbone
    from training_runtime import build_classifier
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    labels, rows = manifest["labels"], manifest["splits"]["validation"]
    index = {label: i for i, label in enumerate(labels)}
    rejection = index["unknown_non_food"]
    sample, counts = [], Counter()
    for row in sorted(rows, key=lambda r: r["sha256"]):
        if counts[row["label"]] < 8:
            sample.append(row)
            counts[row["label"]] += 1

    def dataset(selected):
        def load(path, label):
            pixels = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            pixels.set_shape([None, None, 3])
            return tf.image.resize(tf.cast(pixels, tf.float32), (224, 224)) / 255., label
        data = tf.data.Dataset.from_tensor_slices((
            [r["absolute_file"] for r in selected], [index[r["label"]] for r in selected]))
        options = tf.data.Options()
        options.threading.private_threadpool_size = 2
        return data.map(load, num_parallel_calls=2).batch(16).with_options(options).prefetch(1)

    xx, yy = tf.meshgrid(tf.linspace(-1., 1., 224), tf.linspace(-1., 1., 224))
    shadow = (1. - .45 * tf.sigmoid((xx + yy) * 8.))[None, ..., None]

    def transform(pixels, condition):
        if condition == "dim":
            pixels *= .55
        elif condition == "warm":
            pixels *= tf.constant([1.10, 1., .85])
        elif condition == "cool":
            pixels *= tf.constant([.85, 1., 1.10])
        elif condition == "shadow":
            pixels *= shadow
        return tf.clip_by_value(pixels, 0., 1.) * 2. - 1.

    model = build_classifier(build_backbone(args.backbone), len(labels))
    report = {"split": "validation", "stress_sample_per_class_maximum": 8,
              "limitation": "Synthetic lighting on public validation photos; no customer-camera measurements.",
              "models": {}}
    for specification in args.weights:
        name, path = specification.split("=", 1)
        model.load_weights(path)
        results = {}
        for condition in ("clean", "dim", "warm", "cool", "shadow"):
            confusion = np.zeros((len(labels), len(labels)), np.int64)
            losses, non_food_accepted = [], 0
            for images, truth in dataset(rows if condition == "clean" else sample):
                probabilities = model(transform(images, condition), training=False).numpy()
                actual = truth.numpy()
                predicted = probabilities.argmax(axis=1)
                np.add.at(confusion, (actual, predicted), 1)
                losses.extend(-np.log(np.maximum(probabilities[np.arange(len(actual)), actual], 1e-7)))
                non_food_accepted += int(np.sum((actual == rejection) & (predicted != rejection)
                    & (probabilities.max(axis=1) > .60)))
            support = confusion.sum(axis=1)
            results[condition] = {"count": int(support.sum()),
                "accuracy": float(np.trace(confusion) / support.sum()),
                "macro_recall": float(np.mean(confusion.diagonal() / support)),
                "mean_loss": float(np.mean(losses)), "non_food_false_accept_count": non_food_accepted,
                "non_food_count": int(support[rejection])}
            print(json.dumps({"model": name, "condition": condition, **results[condition]}), flush=True)
        report["models"][name] = {"checkpoint": path, "conditions": results,
            "mean_stress_macro_recall": float(np.mean([results[c]["macro_recall"]
                for c in ("dim", "warm", "cool", "shadow")]))}
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
