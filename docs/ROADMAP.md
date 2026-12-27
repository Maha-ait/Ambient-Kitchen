# Roadmap

Ambient Kitchen is an offline-first kitchen assistant: scan what you have, match recipes that fit, and decide what to cook. This repository currently contains the scanner foundation.

## Shipped (scanner v1.3)

- [x] Offline barcode scanning (ZXing) with 100% confidence events.
- [x] Offline produce classification: 56 produce classes + non-food rejection, strict whitelist and `> 0.60` threshold.
- [x] Saved scans history on-device (Room, 100-row cursor pagination, details view).
- [x] Durable LAN WebSocket outbox with ACK, replay and backoff.
- [x] Windows USB installer and standalone deployment pipeline (distributed separately).
- [x] Reproducible training/export pipeline and model card.

## Next: ingredient list and recipe matching

- [ ] Local ingredient list built from accepted scans (and manual add/remove).
- [ ] Bundled starter recipe library with ingredient coverage scoring and ranked results.
- [ ] Missing-ingredient list ("what to pick up next").
- [ ] Time-of-day ranking (breakfast / lunch / dinner windows) that activates after enough session signal, with safe general fallback.

## Later

- [ ] Recipe import from shared links (Instagram, YouTube, web) with title/ingredient extraction, duplicate detection and a manual paste fallback.
- [ ] Optional user-owned cloud backup (e.g. app-private Drive folder) for history and lists, keeping the newest scan local.
- [ ] Dashboard / companion tooling.
- [ ] Release signing, store-ready packaging and phone benchmarks for the classifier.

## Engineering follow-ups

- [ ] Add camera-frame-level instrumentation tests on a reference handset and publish measured latency.
- [ ] Evaluate the classifier on shop-collected, phone-captured produce photos.
- [ ] Address low-recall classes (`fig`, `custard_apple`, `snake_gourd`) and individual-grape confusion with targeted data.
- [ ] Localization for the UI.
