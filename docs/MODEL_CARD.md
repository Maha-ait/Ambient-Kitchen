# Model Card — Indian Produce Classifier

This card describes the TensorFlow Lite model bundled with Ambient Kitchen (app version 1.3, model built 24 October 2026). It is written for developers and reviewers who need to understand what the model can and cannot be trusted to do.

## Model summary

| Field | Value |
|---|---|
| Task | Single-item image classification of Indian produce, with a non-food rejection class |
| Engine | TensorFlow / Keras, trainable fused EfficientNet-Lite0 |
| Selected checkpoint | Classification head trained 10 epochs; backbone kept frozen |
| Parameters | ~4.7M total (EfficientNet-Lite0) |
| Input | `[1, 224, 224, 3]` FLOAT32 RGB, normalized `(RGB − 127.5) / 127.5` |
| Output | `[1, 57]` FLOAT32 softmax: 56 produce classes + `unknown_non_food` |
| Weight format | FP16 stored constants (input/output remain FLOAT32) |
| File | `app/src/main/assets/custom_indian_produce.tflite` (~6.9 MB) |
| Model SHA-256 | `b8be1f21b21ddd52c3f848dac51898baac25b0a1b45adcd6841e111ab22af509` |
| Manifest | `app/src/main/assets/produce_manifest.json` |
| Status | Experimental model trained on public data; not validated in retail |

### Classes

The output label order is fixed by `produce_manifest.json`:

`amaranth_leaves`, `apple`, `ash_gourd`, `banana`, `bathua`, `beetroot`, `bell_pepper`, `bhindi`, `bottle_gourd`, `cabbage`, `carrot`, `cauliflower`, `custard_apple`, `eggplant`, `elephant_foot_yam`, `fenugreek_leaves`, `fig`, `garlic`, `ginger`, `grapes`, `green_chili`, `guava`, `indian_jujube`, `ivy_gourd`, `jackfruit`, `java_plum`, `karela`, `lemon_lime`, `lychee`, `malabar_spinach`, `mango`, `mulberry`, `muskmelon`, `orange`, `papaya`, `parwal`, `peach`, `pear`, `pineapple`, `plum`, `pomegranate`, `pomelo`, `potato`, `pumpkin`, `radish`, `red_onion`, `sapodilla`, `snake_gourd`, `spinach`, `sponge_gourd`, `star_fruit`, `taro_root`, `tomato`, `turnip`, `unknown_non_food`, `watermelon`, `yardlong_beans`.

`unknown_non_food` is a trained rejection class and is never in the whitelist. Fifteen catalogue classes were excluded for insufficient data: `apple_gourd`, `bael`, `cluster_beans`, `drumstick`, `french_beans`, `green_peas`, `ice_apple`, `indian_gooseberry`, `kokum`, `mustard_greens`, `phalsa`, `ridge_gourd`, `sweet_lime`, `sweet_potato`, `wood_apple`.

## Intended use

- As a scanning aid in an offline Android app: one produce item placed inside the on-screen reticle, under reasonable lighting.
- As a starting point for an ingredient-inventory workflow (scan → saved list → recipe matching).

**Out of scope**

- Detecting or counting multiple items in one frame (there is no bounding-box detector).
- Grading freshness, weight, ripeness or quality.
- Replacing a cashier/POS barcode catalogue (barcodes are decoded, but product-name lookup is not included).
- Safety-critical, medical or regulated decisions.

## Training data

- **7,898 public photographs** from 15 attributed sources (datasets, Wikimedia Commons, iNaturalist, Open Images non-food crops).
- Fixed grouped splits: **4,721 train / 1,592 validation / 1,585 test**. Grouping by capture/photographer and near-duplicate detection is applied before splitting to reduce leakage.
- Images are RGB JPEG derivatives resized to at most 512 px; horizontal flips and brightness changes are used for augmentation during training.
- Photos are **not** redistributed in this repository or in the app. Per-image provenance (source URL, author, license, hashes, review status) is shipped with the distribution installer under `sources/`.
- Source attribution and licenses are listed in [`training/DATA_SOURCES.md`](../training/DATA_SOURCES.md) and [`training/EXPANDED_DATA_SOURCES.md`](../training/EXPANDED_DATA_SOURCES.md).

### Used images by source

| Source | Images | Recorded license |
|---|---:|---|
| AMCD | 2,158 | CC BY 4.0 |
| BanglaVeg | 991 | CC BY 4.0 |
| BanglaVegNet | 1,223 | CC BY 4.0 |
| DIMPSARMedicinalLeaves | 79 | CC BY 4.0 |
| FruitNet | 600 | CC BY 4.0 |
| JujubeBruiseNet | 200 | CC BY 4.0 |
| MendeleyFenugreek | 50 | CC BY 4.0 |
| MendeleyFruitVarieties | 104 | CC BY 4.0 |
| MendeleyFruitsVegetables | 100 | CC BY 4.0 |
| MendeleyVegetableRecognition | 100 | CC BY 4.0 |
| NaturesBestTaro | 117 | CC BY 4.0 |
| OpenImages | 246 | CC BY 2.0 |
| VegNet | 1,695 | CC BY 4.0 |
| WikimediaCommons | 7 | CC BY 2.0, CC BY-SA 3.0, public domain |
| iNaturalist | 228 | CC BY, CC BY-SA, CC0 |

## Evaluation

Evaluated once on the held-out public test split (1,585 photos) in FP16 export form.

| Metric | Result |
|---|---|
| Top-1 accuracy | **0.9672** (1,533 / 1,585) |
| Non-food false acceptance rate at confidence `> 0.60` | **0.00** (0 / 49 held-out non-food images accepted) |
| `unknown_non_food` recall | 1.00 (49 / 49) |
| FP16 vs. pre-export max absolute output difference | 0.0133 |
| Host CPU median inference time | 52.2 ms (desktop; not a handset measurement) |

### Per-class notes

Most produce classes have high recall. The lowest-recall classes on the public test split were:

| Class | Recall | Test images |
|---|---:|---:|
| `fig` | 0.545 | 11 |
| `custard_apple` | 0.714 | 14 |
| `snake_gourd` | 0.750 | 8 |
| `star_fruit` | 0.833 | 6 |
| `peach` | 0.833 | 6 |
| `plum` | 0.833 | 6 |
| `mulberry` | 0.833 | 6 |
| `ivy_gourd` | 0.833 | 6 |

Small test counts per class mean these estimates carry wide uncertainty. The full per-class precision/recall table and confusion matrix are recorded in the training report (not committed; summary available from the author on request).

### Runtime decision rule

The Android classifier applies a stricter gate than top-1 accuracy alone:

1. Run softmax; take the **global** argmax.
2. Accept only if the label is in the manifest whitelist **and** raw confidence is **strictly greater than 0.60**.
3. Otherwise return `UNKNOWN_PRODUCE` with confidence 0 and do not save an event.
4. Up to three highest-probability whitelisted labels are attached as `candidates` without renormalizing; blocked labels are excluded.

## Limitations

- **Not retail-validated.** The test split comes from public photo datasets. Accuracy on a specific shop's produce, lighting, backgrounds or phone cameras is unknown.
- **No handset benchmark.** Timing was measured on a desktop host; phone latency and thermal behaviour have not been measured.
- **Grouping is imperfect.** Capture identity is missing for part of the public data, so some related images may span splits.
- **Single-item assumption.** The classifier was trained on centered, single-item photos; multiple items in the reticle can confuse it.
- **Unknown objects are open-ended.** A non-food class and a threshold reduce false accepts but cannot guarantee rejection of every novel object.
- **Grape confusion.** Individual/few green grapes can be classified as lemon/lime (diagnosed at >90% confidence on a public-photo crop). Bunch/cluster views work better. See `training/DATA_SOURCES.md` and the training report.
- **Only 56 of 71 catalogue classes are supported.** Missing classes fail closed to `UNKNOWN_PRODUCE`; they are not silently mapped.
- **No freshness/grading, no multi-object detection, no product-name lookup for barcodes.**

## Ethical, privacy and licensing notes

- All inference is on-device; camera frames are not stored or uploaded.
- Public dataset authors do not endorse this application.
- The repository's MIT license applies to source code. The trained weights are a derivative of the attributed datasets listed above and should be redistributed with the same attribution and license notice; check each source license before commercial distribution.
- The backbone (TensorFlow EfficientNet-Lite0) and the vendored MediaPipe metadata schema are Apache-2.0.

## Reproduction pointers

- `training/expanded_data.py`, `training/prepare_expanded_dataset.py`, `training/prepare_inaturalist_candidates.py` — dataset assembly and grouping.
- `training/train_expanded_produce.py` — training, checkpoint selection and export.
- `training/verify_expanded_training.py`, `training/test_expanded_data.py`, `training/test_training_recovery.py` — validation and regression checks.
- `training/train_indian_produce_colab.py` — standalone Colab/Model Maker path (`--self-test` works without the dataset).
- `installer/package_apk.py` — injects the exported assets into the APK only after verifying hash, labels, whitelist and preprocessing contract.
