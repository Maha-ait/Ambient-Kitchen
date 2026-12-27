"""Checks meaningful dataset failure cases without training or installing an APK."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageOps
from expanded_data import build_splits, difference_hash, verified_records


class ExpandedDataTests(unittest.TestCase):
    def test_rotation_and_mirror_do_not_make_a_new_subject(self):
        rng = random.Random(42)
        image = Image.frombytes("RGB", (32, 48), rng.randbytes(32 * 48 * 3))
        expected = difference_hash(image)
        self.assertEqual(expected, difference_hash(ImageOps.mirror(image)))
        self.assertEqual(expected, difference_hash(image.transpose(Image.Transpose.ROTATE_90)))

    def test_missing_class_blocks_full_training(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Full-catalogue training blocked"):
                build_splits([], Path(folder))

    def test_connected_groups_never_cross_splits(self):
        rng = random.Random(42)
        records = []
        for label in ("tomato", "karela", "unknown_non_food"):
            for i in range(60):
                records.append({"label": label, "dhash": rng.getrandbits(64), "source": "test_fixture",
                                "original_sha256": hashlib.sha256(f"{label}:{i}".encode()).hexdigest(),
                                "capture_group": f"photographer_{i // 2}"})
        with tempfile.TemporaryDirectory() as folder, patch("expanded_data.TARGET_LABELS", frozenset({"tomato", "karela"})):
            labels, splits = build_splits(records, Path(folder))
            self.assertEqual(len(labels), 3)
            groups = {name: {row["capture_group"] for row in rows} for name, rows in splits.items()}
            self.assertFalse(groups["train"] & groups["validation"])
            self.assertFalse(groups["train"] & groups["test"])
            self.assertFalse(groups["validation"] & groups["test"])
            self.assertEqual(sum(map(len, splits.values())), len(records))
            for rows in splits.values():
                self.assertGreaterEqual(min(Counter(r["label"] for r in rows).values()), 3)

    def test_unreviewed_search_images_are_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "sample.jpg"
            Image.new("RGB", (100, 100), "red").save(image)
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            row = {"label": "tomato", "label_status": "needs_visual_review", "source": "test_fixture",
                   "original_sha256": digest, "sha256": digest, "file": "sample.jpg"}
            (root / "provenance.jsonl").write_text(json.dumps(row) + "\n")
            self.assertEqual(verified_records(root), [])
            (root / "review.json").write_text(json.dumps({digest: "accept"}))
            self.assertEqual(len(verified_records(root)), 1)
            image.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "changed after collection"):
                verified_records(root)


if __name__ == "__main__":
    unittest.main()
