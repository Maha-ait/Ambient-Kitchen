"""Colab: upload this file and indian_produce_dataset/, then run:
!python train_indian_produce_colab.py --bootstrap

This is the original seven-class, frozen-head Model Maker workflow. For the
71-class expansion with convolution fine-tuning, use train_expanded_produce.py
and EXPANDED_TRAINING.md. A target catalogue is not a trained model.

The isolated Python 3.11 environment avoids Colab's changing Python/Keras versions.
Training downloads dependencies/backbone; the exported Android model works offline.
Folders use exact canonical names, e.g. bhindi/, karela/, red_onion/, tomato/.
Add background/ with varied non-food, empty-reticle and hand images for rejection.
Edit ALLOWED_PRODUCE when adding more produce classes. No dataset is fabricated.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import zipfile

ALLOWED_PRODUCE = frozenset({
    "bhindi", "guava", "karela", "parwal", "potato", "red_onion", "tomato",
})
REJECTION_CLASSES = frozenset({"background", "unknown_non_food"})
SEED = 42
MODEL_NAME = "custom_indian_produce.tflite"
LABELS_NAME = "produce_labels.txt"
MANIFEST_NAME = "produce_manifest.json"
REQUIREMENTS = (
    "mediapipe-model-maker==0.2.1.4", "mediapipe==0.10.14",
    "tensorflow==2.15.1", "tensorflow-text==2.15.0", "tensorflow-hub==0.15.0",
    "tf-models-official==2.15.0", "tensorflow-datasets==4.9.4",
    "tensorflow-metadata==1.15.0", "numpy==1.26.4",
    "opencv-python==4.11.0.86", "opencv-contrib-python==4.11.0.86",
    "jax==0.4.23", "jaxlib==0.4.23",
)


def bootstrap(args: argparse.Namespace) -> None:
    """Run the same script in a compatible Linux environment, without replacing Colab's kernel."""
    if sys.platform != "linux":
        raise SystemExit("Run --bootstrap in Google Colab/Linux, not Windows.")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "uv==0.8.22"])
    environment = Path("/content/.indian-produce-venv")
    python = environment / "bin/python"
    if not python.exists():
        subprocess.check_call([sys.executable, "-m", "uv", "venv", "--python", "3.11", str(environment)])
    subprocess.check_call([
        sys.executable, "-m", "uv", "pip", "install", "--python", str(python), *REQUIREMENTS,
    ])
    subprocess.check_call([
        str(python), str(Path(__file__).resolve()),
        "--dataset", str(args.dataset.resolve()), "--output", str(args.output.resolve()),
    ])


def split_files(root: Path) -> tuple[list[str], list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Seeded, stratified 80/20 split; reject exact duplicates before splitting to prevent leakage."""
    if not root.is_dir():
        raise ValueError(f"Dataset folder does not exist: {root}")
    labels = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    unexpected = set(labels) - ALLOWED_PRODUCE - REJECTION_CLASSES
    if unexpected:
        raise ValueError(f"Unapproved class folders: {sorted(unexpected)}. Edit ALLOWED_PRODUCE deliberately.")
    if len(set(labels) & ALLOWED_PRODUCE) < 2:
        raise ValueError("Provide at least two produce classes.")
    train, validation = [], []
    seen: dict[str, Path] = {}
    rng = random.Random(SEED)
    for index, label in enumerate(labels):
        files = sorted(p for p in (root / label).iterdir()
                       if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(files) < 5:
            raise ValueError(f"{label}: need at least 5 JPEG/PNG images; substantially more is recommended.")
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"Duplicate image: {path} and {seen[digest]}. Remove duplicates before splitting.")
            seen[digest] = path
        rng.shuffle(files)
        count = max(1, math.ceil(len(files) * 0.20))
        validation.extend((path, index) for path in files[:count])
        train.extend((path, index) for path in files[count:])
        print(f"{index}: {label}: train={len(files) - count}, validation={count}")
    rng.shuffle(train)
    rng.shuffle(validation)
    return labels, train, validation


def train_and_export(args: argparse.Namespace) -> None:
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Use --bootstrap to create the pinned Python 3.11 training environment.")
    if importlib.metadata.version("mediapipe-model-maker") != "0.2.1.4":
        raise SystemExit("Use --bootstrap; the export adapter is pinned to Model Maker 0.2.1.4.")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    from mediapipe_model_maker import image_classifier
    from mediapipe.tasks.python.metadata.metadata_writers import image_classifier as metadata_classifier
    from mediapipe.tasks.python.metadata.metadata_writers import metadata_writer

    tf.keras.utils.set_random_seed(SEED)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    labels, train_rows, validation_rows = split_files(args.dataset)
    allowed = [label for label in labels if label in ALLOWED_PRODUCE]
    print("Exact trained output order:", json.dumps(labels))
    print("Master produce whitelist:", json.dumps(allowed))
    if not set(labels) & REJECTION_CLASSES:
        print("No background class: whitelist enforcement cannot detect all non-food images.")
    args.output.mkdir(parents=True, exist_ok=True)

    def make_dataset(rows, training):
        paths = [str(path) for path, _ in rows]
        indices = [index for _, index in rows]

        def load(path, label):
            image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            image.set_shape([None, None, 3])
            image = tf.cast(image, tf.float32)  # Still raw RGB 0..255 for Model Maker.
            if training:
                image = tf.image.random_flip_left_right(image)
                image = tf.image.random_brightness(image, max_delta=0.05 * 255.0)
                image = tf.clip_by_value(image, 0.0, 255.0)
            return image, label

        data = tf.data.Dataset.from_tensor_slices((paths, tf.constant(indices, tf.int64)))
        data = data.map(load, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
        # No cache after random augmentation: every epoch gets new transforms.
        return image_classifier.Dataset(data, label_names=labels, size=len(rows))

    train_data = make_dataset(train_rows, True)
    validation_data = make_dataset(validation_rows, False)
    batch_size = min(16, len(train_rows))
    options = image_classifier.ImageClassifierOptions(
        supported_model=image_classifier.SupportedModels.EFFICIENTNET_LITE0,
        hparams=image_classifier.HParams(
            export_dir=str(args.output), epochs=10, batch_size=batch_size,
            learning_rate=0.01, do_fine_tuning=False, do_data_augmentation=False,
            shuffle=True, label_smoothing=0.0,
        ),
    )
    # do_fine_tuning=False freezes TF-Hub's feature extractor. Only the head trains.
    trained = image_classifier.ImageClassifier.create(train_data, validation_data, options)
    print("Validation metrics:", trained.evaluate(validation_data))

    # 0.2.1.4 has no public Keras-model accessor. This version-checked adapter is
    # needed to reconcile its [0,1] backbone with the requested Android [-1,1] API.
    core = trained._model
    if core.layers[0].trainable:
        raise RuntimeError("Backbone unexpectedly trainable; refusing export.")
    android_input = tf.keras.Input((224, 224, 3), dtype=tf.float32, name="normalized_rgb")
    backbone_input = tf.keras.layers.Rescaling(0.5, offset=0.5)(android_input)
    deployment = tf.keras.Model(android_input, core(backbone_input, training=False))
    converter = tf.lite.TFLiteConverter.from_keras_model(deployment)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    # Float16 weights, FLOAT32 I/O; no representative dataset is needed for FP16.
    converted = converter.convert()
    writer = metadata_classifier.MetadataWriter.create(
        converted, [127.5], [127.5], labels=metadata_writer.Labels().add(labels),
    )
    model_bytes, metadata_json = writer.populate()
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    assert input_info["dtype"] == np.float32 and output_info["dtype"] == np.float32
    assert list(input_info["shape"]) == [1, 224, 224, 3]
    assert list(output_info["shape"]) == [1, len(labels)]
    assert any(t["dtype"] == np.float16 for t in interpreter.get_tensor_details())
    with zipfile.ZipFile(io.BytesIO(model_bytes)) as archive:
        assert any(archive.read(name).decode("utf-8").splitlines() == labels
                   for name in archive.namelist() if name.endswith(".txt"))

    # Check the wrapped FP16 artifact against the actual trained model.
    path = validation_rows[0][0]
    pixels = tf.io.decode_image(tf.io.read_file(str(path)), channels=3, expand_animations=False)
    raw = tf.image.resize(tf.cast(pixels, tf.float32), [224, 224])[None, ...]
    expected = core(raw / 255.0, training=False).numpy()
    interpreter.set_tensor(input_info["index"], ((raw - 127.5) / 127.5).numpy())
    interpreter.invoke()
    actual = interpreter.get_tensor(output_info["index"])
    np.testing.assert_allclose(expected, actual, atol=0.03, rtol=0.03)

    (args.output / MODEL_NAME).write_bytes(model_bytes)
    (args.output / LABELS_NAME).write_text("\n".join(labels) + "\n", encoding="utf-8")
    (args.output / "class_map.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    (args.output / "allowed_labels.json").write_text(json.dumps(allowed, indent=2), encoding="utf-8")
    (args.output / "metadata.json").write_text(metadata_json, encoding="utf-8")
    manifest = {
        "version": 1, "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "input_mean": 127.5, "input_std": 127.5,
        "labels": labels, "allowed_labels": allowed,
    }
    (args.output / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with zipfile.ZipFile(args.output / "indian_produce_android_assets.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in (MODEL_NAME, LABELS_NAME, MANIFEST_NAME, "class_map.json", "allowed_labels.json"):
            archive.write(args.output / name, name)
    print("Android assets:", (args.output / "indian_produce_android_assets.zip").resolve())
    print("Benchmark the exported model on your handset; <30 ms is not guaranteed by backbone/FP16 alone.")


def self_test() -> None:
    """Fast stdlib-only check; does not pretend to train or validate a vision model."""
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for label in ("bhindi", "karela", "background"):
            (root / label).mkdir()
            for index in range(10):
                (root / label / f"{index}.jpg").write_bytes(f"{label}-{index}".encode())
        labels, train, validation = split_files(root)
        assert labels == ["background", "bhindi", "karela"]
        assert len(train) == 24 and len(validation) == 6
        assert not ({p for p, _ in train} & {p for p, _ in validation})
        assert (labels, train, validation) == split_files(root)
        (root / "bhindi" / "duplicate.jpg").write_bytes(b"bhindi-0")
        try:
            split_files(root)
        except ValueError as error:
            assert "Duplicate image" in str(error)
        else:
            raise AssertionError("Duplicate leakage was not rejected")
    print("Dataset split self-test passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("indian_produce_dataset"))
    parser.add_argument("--output", type=Path, default=Path("exported_produce"))
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()
    if arguments.self_test:
        self_test()
    elif arguments.bootstrap:
        bootstrap(arguments)
    else:
        train_and_export(arguments)
