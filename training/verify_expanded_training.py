"""Real-image parity, gradient and FP16 export check. DOES NOT train a produce model."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if os.name == "nt":
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import tensorflow as tf
    from PIL import Image
    from efficientnet_lite0_trainable import build_backbone, verify_backbone
    from export_produce_model import export_model
    from produce_catalog import TARGET_LABELS

    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    paths = [next((args.work / "images" / label).glob("*.jpg")) for label in ("orange", "potato")]
    samples = np.stack([np.asarray(Image.open(path).convert("RGB").resize((224, 224)), np.float32) / 127.5 - 1. for path in paths])
    backbone = build_backbone(args.backbone)
    errors = [verify_backbone(backbone, args.backbone, sample[None, ...]) for sample in samples]
    labels = sorted(TARGET_LABELS | {"unknown_non_food"})
    inputs = tf.keras.Input((224, 224, 3))
    outputs = tf.keras.layers.Dense(len(labels), activation="softmax",
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42))(backbone(inputs))
    core = tf.keras.Model(inputs, outputs)
    before = [v.numpy().copy() for v in backbone.trainable_variables]
    started = time.monotonic()
    with tf.GradientTape() as tape:
        probabilities = core(samples, training=True)
        loss = tf.keras.losses.sparse_categorical_crossentropy([labels.index("orange"), labels.index("potato")], probabilities)
        loss = tf.reduce_mean(loss)
    gradients = tape.gradient(loss, core.trainable_variables)
    if any(g is None or not bool(tf.reduce_all(tf.math.is_finite(g))) for g in gradients):
        raise AssertionError("Disconnected or nonfinite training gradients")
    tf.keras.optimizers.Adam(1e-5).apply_gradients(zip(gradients, core.trainable_variables))
    changed = sum(bool(np.any(prior != after.numpy())) for prior, after in zip(before, backbone.trainable_variables))
    if changed != len(before):
        raise AssertionError("Some convolution variables did not update")
    step_seconds = time.monotonic() - started
    expected = core(samples, training=False).numpy()
    maximum_delta = 0.
    # Temporary output is on the requested work drive and is removed afterwards.
    # No randomly initialized smoke-test model can be mistaken for deployable assets.
    with tempfile.TemporaryDirectory(prefix="test-only-export-", dir=args.work) as temporary:
        if not Path(temporary).resolve().is_relative_to(args.work.resolve()):
            raise RuntimeError("Unexpected temporary output path")
        runtime, _ = export_model(core, args.backbone, labels, Path(temporary))
        for i, sample in enumerate(samples):
            runtime.set_tensor(runtime.get_input_details()[0]["index"], sample[None, ...])
            runtime.invoke()
            actual = runtime.get_tensor(runtime.get_output_details()[0]["index"])[0]
            maximum_delta = max(maximum_delta, float(np.max(np.abs(actual - expected[i]))))
        if maximum_delta > .03:
            raise AssertionError("FP16 export does not match Keras execution")
    report = {"status": "training_implementation_verified_not_a_trained_model",
              "tensorflow_version": tf.__version__, "real_image_classes_used_for_smoke_check": ["orange", "potato"],
              "pretrained_feature_max_abs_errors": errors, "backbone_variables_changed": changed,
              "backbone_variables_total": len(before), "two_image_gradient_step_seconds": step_seconds,
              "fp16_max_probability_error": maximum_delta,
              "note": "One gradient step verifies the implementation only. No expanded release model or APK was produced."}
    (args.work / "training-implementation-verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
