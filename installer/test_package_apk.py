"""Packaging regression: expanded labels work and invalid assets fail closed."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


class PackageApkCheck(unittest.TestCase):
    def test_expanded_model_and_invalid_assets(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TEMP"]) as temporary:
            root = Path(temporary)
            model = b"\0\0\0\0TFL3test-only-model"
            labels = [f"produce_{i}" for i in range(56)] + ["unknown_non_food"]
            manifest = {"version": 1, "model_sha256": hashlib.sha256(model).hexdigest(),
                        "input_mean": 127.5, "input_std": 127.5,
                        "labels": labels, "allowed_labels": labels[:-1]}
            assets = root / "assets"
            assets.mkdir()
            (assets / "custom_indian_produce.tflite").write_bytes(model)
            (assets / "produce_labels.txt").write_text("\n".join(labels) + "\n")
            base = root / "base.apk"
            output = root / "output.apk"
            with zipfile.ZipFile(base, "w") as archive:
                archive.writestr("classes.dex", b"unchanged-program")
                archive.writestr("assets/custom_indian_produce.tflite", b"obsolete")
                archive.writestr("assets/PRODUCE_MODEL_README.txt", b"obsolete")
                archive.writestr("META-INF/CERT.RSA", b"obsolete-signature")

            def package(value):
                (assets / "produce_manifest.json").write_text(json.dumps(value))
                output.unlink(missing_ok=True)
                return subprocess.run([sys.executable, "-B", "-O",
                    str(Path(__file__).with_name("package_apk.py")), "--base-apk", str(base),
                    "--assets", str(assets), "--output", str(output)], capture_output=True, text=True)

            result = package(manifest)
            self.assertEqual(result.returncode, 0, result.stderr)
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.read("classes.dex"), b"unchanged-program")
                self.assertEqual(archive.read("assets/custom_indian_produce.tflite"), model)
                self.assertNotIn("META-INF/CERT.RSA", archive.namelist())
                self.assertNotIn("assets/PRODUCE_MODEL_README.txt", archive.namelist())
            for invalid in [{**manifest, "model_sha256": "0" * 64},
                            {**manifest, "allowed_labels": labels},
                            {**manifest, "allowed_labels": labels[:-1] + [labels[0]]},
                            {**manifest, "labels": list(reversed(labels))}]:
                self.assertNotEqual(package(invalid).returncode, 0)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
