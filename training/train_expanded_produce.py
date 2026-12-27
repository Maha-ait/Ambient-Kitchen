"""Train, resume, or recover EfficientNet-Lite0 produce classifiers.

Full-catalogue coverage is required by default; partial training is explicit.
Existing runs can pin their original label order and held-out splits. Windows
uses TensorFlow 2.16.2 with legacy Keras, rather than MediaPipe Model Maker.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if os.name == "nt":
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from expanded_data import verified_records, build_splits, load_pinned_splits
from efficientnet_lite0_trainable import build_backbone, verify_backbone
from export_produce_model import export_model
from produce_catalog import TARGET_LABELS
from training_runtime import epoch_log_state, build_classifier, augment_lighting, fit_stage


def weight_hash(weights):
    digest = hashlib.sha256()
    for weight in weights:
        digest.update(weight.numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume latest training state; fall back to best weights for legacy runs")
    parser.add_argument("--split-manifest", type=Path, help="Pin existing label order and held-out splits")
    parser.add_argument("--initial-weights", type=Path, help="Existing classifier weights; skip head training")
    parser.add_argument("--export-only", action="store_true", help="Recover/export a checkpoint without more training")
    parser.add_argument("--lighting-augmentation", action="store_true")
    parser.add_argument("--fine-learning-rate", type=float, default=1e-5)
    parser.add_argument("--evaluation-split", choices=("validation", "test"), default="test")
    parser.add_argument("--partial-catalogue", action="store_true",
                        help="Train only classes with enough verified images, plus unknown_non_food")
    parser.add_argument("--minimum-images", type=int, default=30,
                        help="Minimum verified images per class in partial-catalogue mode")
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--package-assets", action="store_true",
                        help="Also bundle the exported model and metadata in a ZIP")
    args = parser.parse_args()
    if args.fine_learning_rate <= 0:
        parser.error("Learning rate must be positive")
    if min(args.head_epochs, args.fine_epochs, args.batch_size, args.minimum_images) < 1:
        parser.error("Epochs and batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    run_lock = (args.output / ".run.lock").open("a+b")
    if run_lock.tell() == 0:
        run_lock.write(b"0")
        run_lock.flush()
    run_lock.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(run_lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(run_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("Another training/recovery process is already using this output directory")
    state_path = args.output / "status.json"
    checkpoint_state_path = args.output / "checkpoint-status.json"
    previous_state = {}
    resume_state_path = checkpoint_state_path if checkpoint_state_path.exists() else state_path
    if args.resume and resume_state_path.exists():
        try:
            previous_state = json.loads(resume_state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous_state = {}
    if (args.resume and previous_state.get("phase") == "training_complete_requires_retail_validation"
            and (args.output / "custom_indian_produce.tflite").exists()):
        print(json.dumps({"phase": "already_complete", "model": str(args.output / "custom_indian_produce.tflite")}))
        return

    def status(phase, **values):
        record = {"phase": phase, "timestamp_ms": int(time.time() * 1000), **values}
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(state_path)
        if phase in {"training_head", "fine_tuning_convolutions", "exporting_and_evaluating",
                     "training_complete_requires_retail_validation"}:
            checkpoint_temporary = checkpoint_state_path.with_suffix(".tmp")
            checkpoint_temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
            checkpoint_temporary.replace(checkpoint_state_path)
        print(json.dumps(record), flush=True)

    original_hook = sys.excepthook

    def failure_hook(kind, value, traceback):
        status("stopped_by_user" if issubclass(kind, KeyboardInterrupt) else "failed", error=str(value))
        original_hook(kind, value, traceback)

    sys.excepthook = failure_hook

    # Preserve the last training phase across a shutdown during the slower data preflight.
    if args.resume and previous_state.get("phase") in {
            "training_head", "fine_tuning_convolutions", "exporting_and_evaluating",
            "training_complete_requires_retail_validation"}:
        checkpoint_temporary = checkpoint_state_path.with_suffix(".tmp")
        checkpoint_temporary.write_text(json.dumps(previous_state, indent=2), encoding="utf-8")
        checkpoint_temporary.replace(checkpoint_state_path)

    status("checking_dataset")
    try:
        excluded_labels = []
        pinned = args.split_manifest
        if pinned is None and (args.resume or args.export_only):
            candidate = args.output / "split_manifest.json"
            pinned = candidate if candidate.exists() else None
        if pinned is not None:
            labels, splits = load_pinned_splits(args.work, pinned, args.output)
            excluded_labels = sorted(TARGET_LABELS - set(labels))
            if excluded_labels and not args.partial_catalogue:
                raise ValueError("Pinned model is partial; explicitly pass --partial-catalogue")
        else:
            records = verified_records(args.work)
        if pinned is None and args.partial_catalogue:
            available = Counter(row["label"] for row in records)
            labels = sorted(label for label in TARGET_LABELS
                            if available[label] >= args.minimum_images)
            if available["unknown_non_food"] >= args.minimum_images:
                labels.append("unknown_non_food")
                labels.sort()
            excluded_labels = sorted(TARGET_LABELS - set(labels))
            if "unknown_non_food" not in labels:
                raise ValueError("Partial training still requires enough verified unknown_non_food images")
            selected = set(labels)
            records = [row for row in records if row["label"] in selected]
            labels, splits = build_splits(records, args.output,
                                          minimum_images=args.minimum_images,
                                          required_labels=labels)
        elif pinned is None:
            labels, splits = build_splits(records, args.output)
    except ValueError as error:
        status("blocked_missing_verified_data", reason=str(error))
        raise SystemExit(str(error))
    if args.prepare_only:
        status("dataset_ready", labels=labels, excluded_labels=excluded_labels,
               counts={k: len(v) for k, v in splits.items()})
        return

    split_signature = hashlib.sha256(json.dumps({name: [(r["sha256"], r["label"], r["split_group"])
        for r in rows] for name, rows in splits.items()}, sort_keys=True).encode()).hexdigest()
    config_path = args.output / "run-config.json"
    contract = {"labels": labels, "split_signature": split_signature,
                "lighting_augmentation": args.lighting_augmentation,
                "batch_size": args.batch_size, "fine_learning_rate": args.fine_learning_rate,
                "backbone_sha256": hashlib.sha256(args.backbone.read_bytes()).hexdigest()}
    if args.resume and config_path.exists():
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if any(saved_config.get(key) != value for key, value in contract.items()):
            raise ValueError("Resume labels, splits or augmentation differ from the saved run")
    if not config_path.exists():
        config_path.write_text(json.dumps({**contract, "arguments": {k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()}}, indent=2), encoding="utf-8")

    # Keep framework-generated temporary files and caches with the chosen output.
    cache = args.output.resolve() / ".cache"
    cache.mkdir(exist_ok=True)
    os.environ["KERAS_HOME"] = str(cache / "keras")
    os.environ["TFHUB_CACHE_DIR"] = str(cache / "tfhub")
    os.environ["TEMP"] = os.environ["TMP"] = str(cache)

    import numpy as np
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    index = {label: i for i, label in enumerate(labels)}

    def dataset(rows, training=False):
        paths = [r["absolute_file"] for r in rows]
        indices = [index[r["label"]] for r in rows]
        data = tf.data.Dataset.from_tensor_slices((paths, indices))
        if training:
            data = data.shuffle(len(rows), seed=42, reshuffle_each_iteration=True)

        def load(path, label):
            rgb = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            rgb.set_shape([None, None, 3])
            rgb = tf.image.resize(tf.cast(rgb, tf.float32), [224, 224]) / 127.5 - 1.0
            if training:
                rgb = tf.image.random_flip_left_right(rgb)
                if args.lighting_augmentation:
                    rgb = augment_lighting(rgb)
                else:
                    rgb = tf.image.random_brightness(rgb, .1)  # +/-5% of RGB range.
                    rgb = tf.image.random_contrast(rgb, .9, 1.1)
                rgb = tf.clip_by_value(rgb, -1., 1.)
            return rgb, label

        options = tf.data.Options()
        options.threading.private_threadpool_size = 2
        return data.map(load, num_parallel_calls=2, deterministic=True).batch(args.batch_size).with_options(options).prefetch(1)

    train = dataset(splits["train"], True)
    validation = dataset(splits["validation"])
    evaluation = dataset(splits[args.evaluation_split])
    status("loading_pretrained_backbone")
    backbone = build_backbone(args.backbone)
    sample = next(iter(validation))[0][:1].numpy()
    parity = verify_backbone(backbone, args.backbone, sample)
    initial_hash = weight_hash(backbone.weights)
    backbone.trainable = False
    model = build_classifier(backbone, len(labels))
    counts = Counter(row["label"] for row in splits["train"])
    class_weight = {index[label]: len(splits["train"]) / (len(labels) * counts[label]) for label in labels}

    def fit(phase, epochs, learning_rate, initial_epoch=0):
        return fit_stage(model, train, validation, args.output, phase, epochs, learning_rate,
                         status, class_weight, initial_epoch, resume=args.resume)

    resume_phase = None
    resume_epoch = 0
    resume_to_export = False
    if args.resume:
        saved_phase = previous_state.get("phase")
        if saved_phase == "training_head" and (args.output / "training_head.weights.h5").exists():
            resume_phase = "training_head"
            resume_epoch, _, _ = epoch_log_state(args.output / "training_head.csv")
            resume_epoch = max(resume_epoch, int(previous_state.get("completed_epoch", 0)))
        elif saved_phase in {"fine_tuning_convolutions", "exporting_and_evaluating"}:
            fine_checkpoint = args.output / "fine_tuning_convolutions.weights.h5"
            head_checkpoint = args.output / "training_head.weights.h5"
            if fine_checkpoint.exists():
                backbone.trainable = True
                model.load_weights(fine_checkpoint)
                if saved_phase == "exporting_and_evaluating":
                    resume_to_export = True
                else:
                    resume_phase = "fine_tuning_convolutions"
                    resume_epoch, _, _ = epoch_log_state(args.output / "fine_tuning_convolutions.csv")
                    resume_epoch = max(resume_epoch, int(previous_state.get("completed_epoch", 0)))
            elif head_checkpoint.exists():
                model.load_weights(head_checkpoint)
                resume_phase = "after_head"

    if args.initial_weights is not None and resume_phase is None and not resume_to_export:
        model.load_weights(args.initial_weights)
        backbone.trainable = True
        resume_phase = "initialized_fine_tuning"
    if args.export_only:
        if args.initial_weights is not None:
            model.load_weights(args.initial_weights)
        elif resume_phase is None and not resume_to_export:
            raise ValueError("Export-only requires --initial-weights or a resumable checkpoint")
        resume_to_export = True
        resume_phase = None

    if resume_phase == "training_head":
        model.load_weights(args.output / "training_head.weights.h5")
        status("training_head", completed_epoch=resume_epoch, resumed=True)
        fit("training_head", args.head_epochs, 1e-3, initial_epoch=resume_epoch)
        if weight_hash(backbone.weights) != initial_hash:
            raise RuntimeError("Frozen backbone changed during head training")
        resume_phase = "after_head"
    if resume_phase == "fine_tuning_convolutions":
        status("fine_tuning_convolutions", completed_epoch=resume_epoch, resumed=True)
        fit("fine_tuning_convolutions", args.fine_epochs, args.fine_learning_rate, initial_epoch=resume_epoch)
    elif resume_phase == "initialized_fine_tuning":
        status("fine_tuning_convolutions", initialized_from=str(args.initial_weights))
        fit("fine_tuning_convolutions", args.fine_epochs, args.fine_learning_rate)
    elif not resume_to_export:
        if resume_phase != "after_head":
            status("training_head")
            fit("training_head", args.head_epochs, 1e-3)
        elif (args.output / "training_head.weights.h5").exists():
            model.load_weights(args.output / "training_head.weights.h5")
        if weight_hash(backbone.weights) != initial_hash:
            raise RuntimeError("Frozen backbone changed during head training")
        status("fine_tuning_convolutions")
        backbone.trainable = True  # All 49 convolution kernels AND biases are trainable.
        fit("fine_tuning_convolutions", args.fine_epochs, args.fine_learning_rate)
    final_hash = weight_hash(backbone.weights)
    if final_hash == initial_hash and not args.export_only:
        raise RuntimeError("No backbone weight changed; refusing to call this deep fine-tuning")
    status("exporting_and_evaluating")
    staging = args.output / ".pending_export"
    runtime, manifest = export_model(model, args.backbone, labels, staging,
                                     allow_partial=args.partial_catalogue)
    input_idx = runtime.get_input_details()[0]["index"]
    output_idx = runtime.get_output_details()[0]["index"]
    confusion = np.zeros((len(labels), len(labels)), np.int64)
    accepted = Counter()
    correct_accepted = Counter()
    export_delta = 0.
    timings = []
    evaluated_images = 0
    # Evaluate the EXPORTED FP16 file, not only the Keras model. Test data was
    # never used by early stopping or learning-rate selection.
    for images, truth in evaluation:
        expected = model(images, training=False).numpy()
        for i, pixels in enumerate(images.numpy()):
            runtime.set_tensor(input_idx, pixels[None, ...])
            started = time.perf_counter()
            runtime.invoke()
            timings.append((time.perf_counter() - started) * 1000)
            actual = runtime.get_tensor(output_idx)[0]
            evaluated_images += 1
            if evaluated_images % 128 == 0:
                status("exporting_and_evaluating", completed_images=evaluated_images,
                       total_images=len(splits[args.evaluation_split]), evaluation_split=args.evaluation_split)
            if not np.isfinite(actual).all() or abs(float(actual.sum()) - 1.) > .01:
                raise RuntimeError("Invalid exported probabilities")
            export_delta = max(export_delta, float(np.max(np.abs(actual - expected[i]))))
            predicted, target = int(np.argmax(actual)), int(truth[i])
            confusion[target, predicted] += 1
            if labels[predicted] in TARGET_LABELS and float(actual[predicted]) > .60:
                accepted[labels[target]] += 1
                correct_accepted[labels[target]] += int(predicted == target)
    if export_delta > .03:
        raise RuntimeError(f"FP16 export parity exceeded tolerance: {export_delta}")
    per_class = {}
    for i, label in enumerate(labels):
        tp = int(confusion[i, i])
        support, predicted = int(confusion[i].sum()), int(confusion[:, i].sum())
        per_class[label] = {"evaluation_count": support, "recall": tp / support,
                            "precision": tp / predicted if predicted else 0.,
                            "accepted": accepted[label], "accepted_correct": correct_accepted[label]}
    report = {"status": "experimental_public_data_model", "engine": "TensorFlow/Keras trainable fused EfficientNet-Lite0",
              "produce_class_count": len(set(labels) & TARGET_LABELS),
              "catalogue_class_count": len(TARGET_LABELS),
              "excluded_catalogue_classes": excluded_labels,
              "labels": labels,
              "model_sha256": manifest["model_sha256"], "backbone_before_sha256": initial_hash,
              "backbone_after_sha256": final_hash, "backbone_changed": final_hash != initial_hash,
              "evaluation_split": args.evaluation_split,
              "lighting_augmentation": args.lighting_augmentation,
              "initialized_from": str(args.initial_weights) if args.initial_weights else None,
              "source_checkpoint_sha256": hashlib.sha256(args.initial_weights.read_bytes()).hexdigest()
                  if args.initial_weights else None,
              # Logs describe the source run, not which epoch produced its best checkpoint.
              "source_directory_logged_epochs": {phase: epoch_log_state(args.initial_weights.parent / (phase + ".csv"))[0]
                  for phase in ("training_head", "fine_tuning_convolutions")} if args.initial_weights else {},
              "head_epochs_completed": epoch_log_state(args.output / "training_head.csv")[0],
              "fine_epochs_completed": epoch_log_state(args.output / "fine_tuning_convolutions.csv")[0],
              "pretrained_feature_max_abs_error": parity, "fp16_max_abs_error": export_delta,
              "evaluation_accuracy": float(np.trace(confusion) / confusion.sum()),
              "non_food_false_accept_rate_at_060": accepted["unknown_non_food"] /
                  max(1, int(confusion[labels.index("unknown_non_food")].sum())),
              "test_accuracy": float(np.trace(confusion) / confusion.sum()) if args.evaluation_split == "test" else None,
              "per_class": per_class,
              "confusion_matrix": confusion.tolist(), "host_inference_median_ms": float(np.median(timings)),
              "limitations": ["Public-data test is not independent retail validation.",
                              "No handset latency benchmark has been performed.",
                              "A whitelist and non-food class do not guarantee rejection of every unknown object."]}
    # Publish installable assets only after evaluation and numerical export checks.
    for name in ("custom_indian_produce.tflite", "produce_labels.txt", "produce_manifest.json",
                 "class_map.json", "allowed_labels.json"):
        shutil.copyfile(staging / name, args.output / name)
    (args.output / "training-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.package_assets:
        with zipfile.ZipFile(args.output / "indian_produce_android_assets.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for name in ("custom_indian_produce.tflite", "produce_labels.txt", "produce_manifest.json",
                         "class_map.json", "allowed_labels.json", "training-report.json"):
                archive.write(args.output / name, name)
    status("training_complete_requires_retail_validation", evaluation_split=args.evaluation_split,
           evaluation_accuracy=report["evaluation_accuracy"], model_sha256=manifest["model_sha256"])


if __name__ == "__main__":
    main()
