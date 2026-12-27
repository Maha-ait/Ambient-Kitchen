A development model trained from attributed public produce/non-food images is supplied.
Supported produce: 56 classes, including orange. See produce_manifest.json for the exact whitelist.
unknown_non_food is a trained rejection class and is never whitelisted.
See training/DATA_SOURCES.md and the installer's training-report.json for limitations.
Selected checkpoint: EfficientNet-Lite0 classification head, epoch 10.
Held-out public-photo test: 96.72% top-1 accuracy on 1,585 images.
The lighting-adapted candidate did not beat the selected baseline under the fixed validation policy.
Fifteen requested produce classes remain excluded. Phone/store validation is still required.

The runtime expects custom_indian_produce.tflite and produce_manifest.json.
The manifest contains the exact output label order, produce whitelist and model SHA-256.
The import mechanism also validates the exported produce_labels.txt.
The generic MobileNet reference model is never used for custom produce recognition.
