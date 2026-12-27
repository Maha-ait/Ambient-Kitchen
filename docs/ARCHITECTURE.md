# Architecture

This document explains how the Kotlin scanner is put together and where to look when changing it.

## Module map

| Path | Responsibility |
|---|---|
| `app/src/main/java/in/offline/retailscanner/ScannerApplication.kt` | Application object; owns the Room database, OkHttp client, `SocketOutbox`, `ScanRepository` and `applicationScope`. |
| `.../ScannerConfig.kt` | Compile-time constants (FPS cap, confidence threshold). |
| `.../ui/MainActivity.kt` | Camera permission, CameraX binding, reticle overlay, dashboard-address dialog, Saved scans navigation, analyzer lifecycle. |
| `.../ui/SavedScansActivity.kt` | Paged history list (100 rows per page) with a details disclosure, loading/empty/retry states and delivery-status display. |
| `.../ui/ReticleView.kt` | Draws the scan reticle overlay. |
| `.../vision/ScannerAnalyzer.kt` | `ImageAnalysis.Analyzer`: frame gate → barcode → produce → persist → wake outbox. |
| `.../vision/BarcodeDecoder.kt` | ZXing decoding from a reusable upright Y-plane buffer using row/pixel strides. |
| `.../vision/ProduceClassifier.kt` | Loads manifest + LiteRT interpreter, validates assets, crops the reticle, normalizes RGB and applies the whitelist/threshold filter. |
| `.../vision/FrameBuffers.kt` | Reusable YUV/ARGB buffers and YUV→ARGB conversion. |
| `.../vision/FrameRateGate.kt` | Monotonic-nanosecond frame throttle (first frame immediate, then ≥333,333,333 ns apart). |
| `.../vision/ReticleGeometry.kt` | Maps the reticle between view and image coordinates. |
| `.../data/ScanDatabase.kt` | Room entities/DAO. Schema version 1 is exported to `app/schemas/`. |
| `.../data/ScanRepository.kt` | Creates scan IDs, builds event JSON and performs the atomic insert in `applicationScope`. |
| `.../network/LocalEndpoint.kt` | Validates dashboard addresses (numeric private IPv4 / loopback only). |
| `.../network/SocketOutbox.kt` | Single-row WebSocket sender with ACK waiting, backoff, jitter and pings. |

## Frame path

1. `MainActivity` binds a `Preview` and an `ImageAnalysis` use case to the same `PreviewView` viewport (`STRATEGY_KEEP_ONLY_LATEST`).
2. `ScannerAnalyzer.analyze(image)` runs on the analyzer executor:
   - `FrameRateGate` drops frames that arrive faster than the allowed interval.
   - `BarcodeDecoder` tries to read from the Y plane. On success, the barcode event is persisted and the frame returns without RGB conversion or AI inference.
   - Otherwise `FrameBuffers` converts YUV to a fixed ARGB_8888 bitmap and `ProduceClassifier` copies the reticle region into a fixed 224×224 model bitmap (handling rotation), extracts R/G/B from ARGB ints, normalizes with precomputed `(value − 127.5) / 127.5` values and runs the interpreter.
   - An accepted produce result is persisted; the analyzer awaits the Room insert before closing the image so in-flight work stays bounded.
3. `imager.close()` is always called in `finally`.

### Allocation-conscious details

- The interpreter, input array, output map, pixel buffers, candidate buffer and result object are allocated once per analyzer.
- `NormalizeOp(127.5f, 127.5f)` is evaluated once on a `TensorImage` containing all 256 channel values; those exact values are reused for every pixel.
- JNI/runtime internals, CameraX, ZXing and JSON creation can still allocate; the app does not claim zero allocations end-to-end.

## Persistence and delivery

- One `ScannedItem` row holds the scan fields and the complete outbox JSON (`payload_json`, including `event_id`), so a scan is never stored without its outbound event.
- `SocketOutbox` observes pending rows (`delivered_at IS NULL`) and sends them in order, one at a time.
- The row is marked delivered only when the peer replies with a matching `{"type":"ACK","event_id":"..."}`. Lost ACKs cause replay with the same `event_id`, so delivery is at least once.
- Reconnects use exponential backoff with jitter (1–30 s) and 15-second pings. Pending rows survive process restarts and resume on next launch.
- The database is private to the app. Uninstalling removes it; no export/backup is implemented.

## Configuration

- `ScannerConfig` holds the default dashboard endpoint, the confidence threshold (`0.60f`) and the reticle size fraction used by the UI.
- Dashboard address is entered by the user and validated by `LocalEndpoint`. Only numeric private IPv4 and loopback endpoints are accepted.
- Model assets (`custom_indian_produce.tflite`, `produce_manifest.json`, `produce_labels.txt`) are read from `assets/` at startup. Removing them disables produce classification but keeps barcode scanning functional.

## Testing

- `app/src/test/.../ScannerLogicTest.kt` — throttle, reticle geometry and endpoint validation.
- `app/src/test/.../WhitelistFilterTest.kt` — strict top-1 filtering, threshold boundary, invalid outputs, label map validation.
- `app/src/androidTest/.../OfflinePipelineTest.kt` — Room/outbox persistence, RGB order/normalization, missing-model failure and fixture-based orange/non-food regression (requires a connected device).
- `installer/check_saved_scans.py` — runs the history query against the exported Room schema using SQLite.
- `installer/test_package_apk.py` — packaging regression for asset validation.

## Extending the scanner

- **New produce class:** add data, retrain/export via `training/`, copy the three assets, rebuild. The Android code reads labels dynamically from the manifest; no class list is hard-coded.
- **New event type:** extend `ScanRepository`, document the JSON payload and add an ACK test.
- **Recipe matching / inventory (roadmap):** the suggestion is to add a new layer above Room (ingredient list derived from accepted scans) instead of changing the camera pipeline. Keep the existing atomic insert + outbox guarantees intact.
