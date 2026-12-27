# Expanded Indian produce training

The requested catalogue contains **71 produce classes**, including **orange**,
**bael**, and **wood_apple** as distinct labels where appropriate. The current
Kotlin app bundles the 56-class expanded model described below. A catalogue
entry is not a trained class, and downloading images is not a completed run.

## Files and data

- `produce_catalog.csv`: canonical labels, English names, Indian aliases and
  edible parts. This is the master target catalogue, not an Android asset manifest.
- `prepare_expanded_dataset.py`: resumable Mendeley/Commons downloads with
  source URLs, hashes, licenses, author attribution and duplicate removal.
- `prepare_inaturalist_candidates.py`: licensed, research-grade observations,
  taxon IDs and organ filters. One photograph per observation is collected.
- `expanded_data.py`: verified inputs, capture/photographer grouping and
  rotation/mirror-invariant near-duplicate grouping before train/validation/test.
- `train_expanded_produce.py`: 10 frozen-head epochs, then up to 30 epochs
  fine-tuning all convolution weights at a lower learning rate. Early stopping,
  best-checkpoint restoration, class balancing and fresh augmentation are used.
- `verify_expanded_training.py`: real-image numerical, gradient and FP16 checks.
  Its report is an implementation check, not evidence of completed training.

In the original build workspace the downloaded data lives under
`installer-work/expanded/` on `D:`; use any dataset directory when running the
scripts elsewhere. `COVERAGE.md` shows downloaded, visually accepted and
provisionally training-eligible counts.
Dataset folder labels are traceable but are not proof of correctness or of
independent subjects. AMCD and search/observation candidates require review.

Review sheets use stable image hashes. In `review.json`, map a complete
`original_sha256` from `provenance.jsonl` to `"accept"` or `"reject"`. Rejection
overrides a dataset folder label. Unreviewed candidates cannot enter training.
For example:

```json
{
  "<complete 64-character image hash>": "accept"
}
```

Check the edible part and exact identity: methi **leaves**, moringa **pods**,
taro **corms**, amla rather than European gooseberry, and bael separately from
Limonia wood apple. Seed, flower and tree-foliage photographs cannot substitute
for the grocery item. Pre-augmented copies do not count as new independent items.

## Training and export

The full run requires every target class plus `unknown_non_food`. It refuses to
start below 30 eligible images/class and requires at least three examples of
each class in each grouped split. These are startup checks, not evidence of
adequate data or retail accuracy. More independent examples may be necessary.

Splits are approximately 60% train, 20% validation, 20% test, subject to group
sizes. Validation selects checkpoints; test is reserved for final evaluation.
Capture identity is partly missing from public sources. Grouping reduces leakage
but does not replace an independent shop test.

Dataset checks and training are driven from the command line. For example,
`python test_expanded_data.py` and `python verify_expanded_training.py` run the
checks, and the trainer is invoked as shown below. Missing or under-populated
classes produce a clear blocked status instead of a model that merely lists
untrained class names. No installer or Android database is changed by these
commands; update `app/src/main/assets/` and rebuild only after a completed run.

For another environment, use Python 3.12 and `requirements-expanded.txt`, or a
compatible Colab runtime. For Colab, GPU acceleration is recommended. The
vendored MediaPipe metadata schema is included under its Apache-2.0 license.

```text
python train_expanded_produce.py --work /content/dataset --backbone /content/efficientnet_lite0.tflite --output /content/expanded-output
```

The backbone must be Google's official FP32 EfficientNet-Lite0, SHA256
`7276a936443685daae8612fc3cb9370247cb1f4966286cd95e02c44e1183f0dd`.
Its original TF-Hub feature-vector export is TF1 format and rejects Keras
`trainable=True`. The new TensorFlow path reconstructs the exact deployed
convolutions with folded batch normalization. Its feature parity and actual
weight updates are tested. This is not an assertion that MediaPipe Model Maker
ran on Windows. The earlier Model Maker frozen-head Colab script is retained.

After successful training and export checks, outputs include FP16 weights,
FLOAT32 `[1,224,224,3]` input normalized using `(RGB-127.5)/127.5`, 72 softmax
outputs, embedded labels, an exact Android whitelist manifest, per-class test
metrics, a confusion matrix and `indian_produce_android_assets.zip`.

The Android classifier already reads the model label manifest dynamically; its
Room persistence and WebSocket outbox support the additional labels. The
installer should be rebuilt only with an actual completed model. Public-data
metrics and desktop timings do not establish shop accuracy or handset latency.

## Storage and attribution

Keep caches, temporary files, checkpoints and downloads outside version control
(they are large and include source images; see `.gitignore`). In the original
build workspace everything was kept on `D:`.

See `EXPANDED_DATA_SOURCES.md` and per-image provenance for licenses. Training
photos are RGB JPEG derivatives resized to at most 512 pixels. Source image
licenses remain attached to their derivatives; no synthetic photos are used.
