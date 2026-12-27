"""Small real interruption/resume check; never touches production checkpoints."""
import csv
import os
from pathlib import Path
import tempfile
import unittest

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TEMP"] = os.environ["TMP"] = r"D:\kitchen_v1\installer-work\expanded\temp"

import numpy as np
import tensorflow as tf
from training_runtime import augment_lighting, fit_stage

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)


class TrainingRecoveryCheck(unittest.TestCase):
    def test_real_interruption_resume_and_return_value(self):
        inputs = np.arange(1024, dtype=np.float32).reshape(256, 4) / 1024.
        labels = np.arange(256, dtype=np.int32) % 3
        data = tf.data.Dataset.from_tensor_slices((inputs, labels)).batch(4)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        data = data.with_options(options)

        def model():
            return tf.keras.Sequential([tf.keras.Input((4,)),
                tf.keras.layers.Dense(3, activation="softmax", name="probe_head")])

        progress = []

        def interrupted(*args, **kwargs):
            progress.append(kwargs)
            if kwargs.get("completed_epoch") == 1 and "metrics" in kwargs:
                raise InterruptedError("intentional interruption after checkpoint")

        with tempfile.TemporaryDirectory(prefix="resume-check-", dir=os.environ["TEMP"]) as directory:
            output = Path(directory)
            with self.assertRaises(InterruptedError):
                fit_stage(model(), data, data, output, "probe", 2, .001, interrupted)
            restored = model()
            history = fit_stage(restored, data, data, output, "probe", 2, .001,
                lambda *a, **k: None, initial_epoch=1, resume=True)
            self.assertEqual(history.epoch, [1])
            self.assertEqual(int(restored.optimizer.iterations.numpy()), 128)
            self.assertTrue(any(r.get("completed_batches") == 64 and r["completed_epoch"] == 0
                                for r in progress))
            with (output / "probe.csv").open(newline="") as stream:
                self.assertEqual([int(r["epoch"]) for r in csv.DictReader(stream)], [0, 1])

    def test_lighting_range_and_finite_values(self):
        image = tf.reshape(tf.linspace(-1., 1., 224 * 224 * 3), (224, 224, 3))
        changed = False
        for _ in range(8):
            result = augment_lighting(image).numpy()
            self.assertEqual(result.shape, (224, 224, 3))
            self.assertTrue(np.isfinite(result).all())
            self.assertGreaterEqual(float(result.min()), -1.)
            self.assertLessEqual(float(result.max()), 1.)
            changed |= bool(np.any(result != image.numpy()))
        self.assertTrue(changed)


if __name__ == "__main__":
    unittest.main()
