# Ambient Kitchen — Offline Produce Scanner

An Android app that turns a phone into an offline checkout scanner for Indian produce and barcodes. Point the camera at an item, get a verified label on-device, keep a durable local history, and stream acknowledged scan events to a dashboard on your local network — with no internet connection at runtime.

Ambient Kitchen is the broader product vision (scan what you have → match recipes → decide what to cook). This repository contains the current **Kotlin/Android scanner**, which is the working foundation for that vision.

<p>
  <img alt="Kotlin" src="https://img.shields.io/badge/Kotlin-2.1-7F52FF?logo=kotlin&logoColor=white">
  <img alt="Android" src="https://img.shields.io/badge/Android-API%2026%2B-3DDC84?logo=android&logoColor=white">
  <img alt="Offline" src="https://img.shields.io/badge/runtime-offline-2E7D32">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
</p>

## Features

- **Produce recognition on-device** — a bundled 56-class TensorFlow Lite image classifier for Indian produce, built on an EfficientNet-Lite0 backbone and run with LiteRT. No model download and no network call.
- **Barcode scanning** — ZXing reads barcodes directly from the camera's Y plane, so barcode frames skip RGB conversion and model inference entirely.
- **Strict, fail-closed rejection** — a prediction is accepted only if the *global* top-1 label is whitelisted **and** its raw confidence is strictly above `0.60`. Blocked labels are never replaced by a runner-up.
- **Saved scans history** — every accepted scan is stored in a private Room/SQLite database and can be browsed in a paged history screen on the phone. Camera photos are never saved.
- **Durable LAN delivery** — accepted events are queued in the same database row as the scan and delivered to a local WebSocket dashboard with at-least-once semantics and explicit ACKs.
- **Bounded, allocation-conscious camera pipeline** — CameraX preview + analysis on a shared viewport, throttled to about 3 FPS, with reusable buffers and a reused interpreter/TensorImage.

## Repository layout

```text
.
├── app/                       Android application module
│   └── src/main/
│       ├── java/in/offline/retailscanner/
│       │   ├── data/          Room database, DAO and repository
│       │   ├── network/       Private-IP endpoint validation, WebSocket outbox
│       │   ├── ui/            MainActivity, SavedScansActivity, ReticleView
│       │   └── vision/        Analyzer, classifier, barcode decoder, buffers
│       ├── assets/            Bundled TFLite model, labels and manifest
│       └── res/               Layouts, strings and network security config
├── training/                  Dataset preparation, training, export and provenance
├── installer/                 Windows USB installer source and APK packaging helpers
├── docs/                      Model card, architecture notes and roadmap
├── gradle/                    Gradle wrapper
└── .github/workflows/         CI (unit tests + debug build)
```

## Getting started

### Requirements

- JDK 17
- Android SDK Platform 36 (build-tools and platform-tools)
- Android Studio (recommended) or the Gradle wrapper

### Build and test

```bash
# Debug APK → app/build/outputs/apk/debug/app-debug.apk
./gradlew :app:assembleDebug

# JVM unit tests
./gradlew :app:testDebugUnitTest

# Instrumented tests (requires a connected, authorized device or emulator)
./gradlew :app:connectedDebugAndroidTest
```

On Windows use `gradlew.bat`. If the SDK is not discovered automatically, create a `local.properties` file with `sdk.dir=<path to your Android SDK>` (do not commit it).

The debug APK can be installed directly on an Android 8.0+ phone with USB debugging enabled:

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Release builds are minified with R8 and are unsigned by default; configure your own release signing for distribution. Never commit signing keys.

## How scanning works

```text
CameraX preview + analysis (shared ViewPort, KEEP_ONLY_LATEST)
        │
        ▼  ~3 FPS gate (monotonic clock, first frame immediate)
ScannerAnalyzer (reticle crop from image.cropRect and rotation)
        │
        ├─► ZXing on the upright Y plane ──► BARCODE_DETECTED (confidence 100)
        │
        └─► reticle drawn into a fixed ARGB_8888 bitmap
                └─► LiteRT classifier ──► whitelist + > 0.60 gate ──► PRODUCE_DETECTED
        │
        ▼
Room: one atomic insert of scan + outbox payload
        │
        ▼
SocketOutbox: one pending row at a time → WebSocket → dashboard ACK
```

Key behaviours:

- **Preprocessing contract:** input is `[1, 224, 224, 3]` FLOAT32 RGB normalized as `(RGB − 127.5) / 127.5`. FP16 compresses stored weights only; the input and output tensors remain FLOAT32.
- **Manifest verification:** on load, the classifier checks the manifest version, model SHA-256, exact label order, whitelist entries and tensor shapes. If assets are missing or invalid, barcode scanning still works.
- **Barcode first:** a frame with a successful barcode read does not run produce inference.
- **No duplicates suppression:** repeatedly holding the same item in view can save it again on each accepted frame (about every 333 ms). Deduplicate downstream by `event_id` if needed.
- **Persistence:** Room stores item type, primary label, confidence, timestamp, payload JSON and delivery status. History pages backwards in 100-row pages using a timestamp/ID cursor.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for module-level details.

## Model

| | |
|---|---|
| Task | Single-item produce classification (not object detection) |
| Backbone | EfficientNet-Lite0, frozen convolution towers, trained classification head (10 epochs) |
| Output | 57 classes: 56 produce classes + `unknown_non_food` (never whitelisted) |
| Input / output | FLOAT32 `[1,224,224,3]` / FLOAT32 `[1,57]`, weights stored in FP16 |
| Bundled size | ~6.9 MB (`app/src/main/assets/custom_indian_produce.tflite`) |
| Training data | 7,898 public photos, grouped splits 4,721 / 1,592 / 1,585 |
| Held-out top-1 accuracy | **96.72%** (1,533 / 1,585 public test photos) |
| Non-food false accepts at `> 0.60` | **0 / 49** on the held-out public non-food set |
| Host CPU median inference | ~52 ms (desktop; not a phone benchmark) |

The full evaluation, per-class notes, data sources and limitations are in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). Important caveats:

- Public-photo accuracy is **not** shop or handset validation. Phone latency has not been benchmarked.
- A whitelist and a non-food class raise the bar but cannot guarantee rejection of every unseen non-food object.
- Individual green grapes can be confused with lemon/lime; showing a bunch works better. See the model card for details.
- Model weights were derived from attributed public datasets (mostly CC BY 4.0). The repository's MIT license covers the source code; the model and datasets retain their own attribution terms documented under [`training/`](training/).

## Training and exporting the model

The `training/` directory contains the pipeline used to build and validate the bundled model, including data collection/preparation, grouped splitting, training, FP16 export, provenance records and tests.

```bash
# Structural self-test of the Colab Model Maker script (no training)
python training/train_indian_produce_colab.py --self-test

# Main expanded-model trainer (TensorFlow/Keras, official EfficientNet-Lite0 backbone)
python training/train_expanded_produce.py --help
```

Some scripts were written for the original Windows build workspace and use local paths/caches (for example `installer-work/`); adapt the paths for your environment. Dataset images are not included in this repository. See [`training/EXPANDED_TRAINING.md`](training/EXPANDED_TRAINING.md), [`training/EXPANDED_DATA_SOURCES.md`](training/EXPANDED_DATA_SOURCES.md), [`training/DATA_SOURCES.md`](training/DATA_SOURCES.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Windows USB installer

The ready-to-use Windows installer and signed APKs are distributed separately and are **not** committed here (no signing keys, keystores or binaries live in this repository). `installer/` contains the supporting source:

- `InstallScanner.cs` — WinForms single-file installer that verifies its embedded payload, extracts the APK and ADB tools, and installs over USB.
- `INSTALL.txt` — end-user installation instructions.
- `package_apk.py` / `test_package_apk.py` — verifies model hash, label order and whitelist, then injects model assets into a built APK; packaging regression tests.
- `check_saved_scans.py` — executes the real Room history query against the exported SQLite schema.

The installer build script from the original workstation is not included because it depends on local signing tools and paths; adapt `package_apk.py` and `InstallScanner.cs` if you need to produce your own installer.

## LAN dashboard protocol

Set **Dashboard address** in the app to a reachable numeric private IPv4 endpoint, for example `ws://192.168.1.10:8765`. Only private IPv4/loopback addresses are accepted; DNS and HTTP proxies are not used. Phone and dashboard must share a LAN or hotspot.

Produce event:

```json
{
  "type": "PRODUCE_DETECTED",
  "timestamp": 1728834000000,
  "event_id": "ec5072e6-2c20-4300-a1d2-128380bd1de7",
  "candidates": [
    { "label": "bhindi", "confidence": 92 },
    { "label": "karela", "confidence": 5 },
    { "label": "tomato", "confidence": 3 }
  ]
}
```

Barcode events use `BARCODE_DETECTED` with `barcode`, `format`, `timestamp` and `event_id`.

- The dashboard must commit/deduplicate by `event_id`, then reply `{"type":"ACK","event_id":"..."}`.
- A successful WebSocket send only queues bytes; the row stays pending until the matching ACK arrives.
- Delivery is **at least once**: lost ACKs replay the same `event_id`, so the receiver must be idempotent.
- The outbox sends one row at a time, waits five seconds for an ACK, reconnects with exponential backoff (1–30 s, jittered) and sends 15-second pings.
- No permanent background camera or socket is promised; pending rows resume at the next app launch.

## Privacy and security

- Scanning, classification and persistence run entirely on-device. No analytics, ads or cloud services.
- Camera images are processed in memory only; photos are never written to disk.
- Scan history lives in the app's private Room database. The dashboard connection is the only optional network feature, and it only accepts private numeric endpoints (`ws://` cleartext on LAN, or `wss://` with platform certificate verification).
- No API keys, signing keys or user accounts are used by the app.

## Limitations and roadmap

**Current limitations**

- The classifier is a single-item classifier; multiple items or heavy occlusion in the reticle reduce accuracy.
- Lighting, background, distance and unseen non-food items can produce wrong predictions. Confidence thresholds are a mitigation, not a guarantee.
- The model has not been evaluated on shop-specific produce or measured on a target handset.
- The UI is English-only and targeting Android 8.0+.

**Roadmap (broader Ambient Kitchen vision)**

- **Now:** offline scan + save (barcode and produce, local history).
- **Next:** ingredient list, recipe matching with coverage scores, missing-ingredient lists, time-of-day ranking.
- **Later:** recipe import from social/web links with duplicate detection, optional Drive sync, dashboard tooling.

## License

Source code in this repository is released under the [MIT License](LICENSE). Bundled model weights and third-party components remain subject to their own licenses and attribution requirements; see [`training/DATA_SOURCES.md`](training/DATA_SOURCES.md), [`training/vendor/LICENSE`](training/vendor/LICENSE) and the notices in `installer/INSTALL.txt`.

---

Built by [Maha Lakshmi N](https://github.com/Maha-ait).
