# Data and model attribution

## Current expanded model (24 October 2026)

The bundled model (introduced in app version 1.2 and shipped in version 1.3)
covers 56 produce classes and a blocked non-food class. It uses 7,898 public
photos in fixed grouped training/validation/test splits of 4,721/1,592/1,585.
The selected checkpoint trained its classification head for 10 epochs with the
official EfficientNet-Lite0 backbone frozen. Alternatives with full convolution
fine-tuning and lighting augmentation were retained but were not selected by
the validation lighting policy.

The distribution installer includes `sources/expanded_model_provenance.jsonl`
with one record for every used photo (source URL, source class, author, license,
original/image hashes and local relative path), plus
`sources/expanded_model_review.json`. Photos are not redistributed in this
repository or in the installer. Source dataset annotations were
used for some classes; this is not a claim that every image was manually reviewed.
The per-image records are authoritative for attribution and review status.

| Source | Used images | Recorded licenses |
|---|---:|---|
| AMCD | 2158 | CC-BY-4.0 |
| BanglaVeg | 991 | CC-BY-4.0 |
| BanglaVegNet | 1223 | CC-BY-4.0 |
| DIMPSARMedicinalLeaves | 79 | CC-BY-4.0 |
| FruitNet | 600 | CC-BY-4.0 |
| JujubeBruiseNet | 200 | CC-BY-4.0 |
| MendeleyFenugreek | 50 | CC-BY-4.0 |
| MendeleyFruitVarieties | 104 | CC-BY-4.0 |
| MendeleyFruitsVegetables | 100 | CC-BY-4.0 |
| MendeleyVegetableRecognition | 100 | CC-BY-4.0 |
| NaturesBestTaro | 117 | CC-BY-4.0 |
| OpenImages | 246 | CC-BY-2.0 |
| VegNet | 1695 | CC-BY-4.0 |
| WikimediaCommons | 7 | CC BY 2.0, CC BY-SA 3.0, Public domain |
| iNaturalist | 228 | cc-by, cc-by-sa, cc0 |

The official TensorFlow EfficientNet-Lite0 backbone is Apache-2.0. Training and
export use TensorFlow/Keras 2.16.2 with legacy Keras; Android uses the bundled
LiteRT runtime. FP16 compresses stored weights, with float32 RGB input/output
and mean/std 127.5. Android platform-tools include their original USB NOTICE.

Measured held-out accuracy (96.72% over 1,585 public photos) does not establish
shop accuracy, general unknown-object rejection or phone latency. See
`docs/MODEL_CARD.md` for the summary and the shipped `training-report.json` for
full metrics.

## Historical seven-class model attribution

The following notes describe the earlier model and remain here because the
installer also retains its original source provenance files. They do not
replace the expanded model's per-image records above.

This developer model uses real public photographs, not fabricated training data.
Images are resized to at most 512 pixels before splitting; training adds horizontal
flips and brightness changes. Images themselves are not redistributed in the installer.
Per-image source names, original hashes and Open Images author/license records are
retained under `installer-work/public-data/` in the development workspace.

## Produce photographs — CC BY 4.0

- **BanglaVeg / Vegetable Image Dataset for Classification Models: A Bangladeshi
  Perspective**, Md Jobayer Ahmed, Ratu Saha, Arpon Kishore Dutta and Mayen Uddin
  Mojumdar (2025), Mendeley Data V4, DOI: [10.17632/b9rvg4f2st.4](https://doi.org/10.17632/b9rvg4f2st.4).
  Classes used: Ladies Finger → bhindi, Bitter Melon → karela, Pointed Gourd →
  parwal, Potato → potato, Onion → red_onion, Tomato → tomato. A seeded subset
  is selected, resized and exact duplicate source files are removed. The onion
  mapping is checked visually against the downloaded red-onion photographs.
- **FruitNet: Indian Fruits Dataset with quality (Good, Bad & Mixed quality)**,
  Kailas Patil and Vishal Meshram (2021), Mendeley Data V2, DOI:
  [10.17632/b6fftwbr2v.2](https://doi.org/10.17632/b6fftwbr2v.2).
  A seeded subset of the Guava folders is used as guava, across recorded quality
  conditions. The classifier identifies the item; it does not grade freshness.

License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
The authors do not endorse this application. Additional retail photographs and
independent shop/device evaluations are required before production deployment.

## Non-food photographs — Open Images

The `unknown_non_food` class is formed from cropped human-annotated non-food
objects in the Open Images validation split, including books, phones, keyboards,
hands, scissors and toys. Per-image authors, original URLs and licenses are saved
in `nonfood_provenance.json`. Open Images annotations are CC BY 4.0; source
photographs are listed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
See the [official Open Images downloads and license information](https://storage.googleapis.com/openimages/web/download_v7.html)
and [dataset description](https://storage.googleapis.com/openimages/web/factsfigures_v7.html).
These examples do not cover all possible non-food objects or camera backgrounds.

## Frozen backbone and inference runtime

TensorFlow's official [EfficientNet-Lite0 FP32 model, version 2](https://www.kaggle.com/models/tensorflow/efficientnet/tfLite/lite0-fp32/2)
is used as the frozen feature extractor. Its ImageNet classification head is
replaced by the newly trained produce/rejection head. Apache License 2.0;
see the [TensorFlow EfficientNet-Lite source](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet/lite).

The Colab path uses MediaPipe Model Maker. The bundled 56-class model was
trained with TensorFlow/Keras using the same frozen EfficientNet-Lite0 backbone
(`training/train_expanded_produce.py`). `training-report.json` records the actual
trainer and evaluation. FP16 is used for stored floating-point constants;
input/output remain FLOAT32.

Android platform-tools are redistributed with their original `usb/NOTICE.txt`.
The Android application uses CameraX, Room, ZXing, Kotlin coroutines, LiteRT,
TensorFlow Lite Support API and OkHttp under their respective included licenses.
