"""Shared training stages and conservative lighting augmentation."""
from __future__ import annotations

import csv
from pathlib import Path


def epoch_log_state(path: Path):
    if not path.exists():
        return 0, None, None
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    completed = max((int(r["epoch"]) + 1 for r in rows if r.get("epoch", "").isdigit()), default=0)
    losses = [float(r["val_loss"]) for r in rows if r.get("val_loss")]
    rates = [float(r["lr"]) for r in rows if r.get("lr")]
    return completed, min(losses) if losses else None, rates[-1] if rates else None


def build_classifier(backbone, class_count):
    import tensorflow as tf
    inputs = tf.keras.Input((224, 224, 3), name="normalized_rgb")
    features = tf.keras.layers.Dropout(.2, seed=42)(backbone(inputs, training=False))
    probabilities = tf.keras.layers.Dense(class_count, activation="softmax", name="produce_probabilities",
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=42))(features)
    return tf.keras.Model(inputs, probabilities)


def augment_lighting(normalized_rgb):
    """RGB [-1,1] -> RGB [-1,1]; retain some clean views and preserve colour identity."""
    import tensorflow as tf

    def changed():
        pixels = tf.clip_by_value((normalized_rgb + 1.) * .5, 0., 1.)
        pixels = tf.image.adjust_gamma(pixels, tf.random.uniform([], .85, 1.15))
        pixels *= tf.pow(2., tf.random.uniform([], -.6, .6))
        warmth = tf.random.uniform([], -.08, .08)
        pixels *= tf.stack([1. + warmth, 1., 1. - warmth])
        pixels = tf.image.random_contrast(pixels, .85, 1.15)

        def shadowed():
            height, width = tf.shape(pixels)[0], tf.shape(pixels)[1]
            xx, yy = tf.meshgrid(tf.linspace(-1., 1., width), tf.linspace(-1., 1., height))
            angle = tf.random.uniform([], 0., 6.2831853)
            distance = xx * tf.cos(angle) + yy * tf.sin(angle) + tf.random.uniform([], -.5, .5)
            mask = tf.sigmoid(distance * 8.)[..., None]
            return pixels * (1. - tf.random.uniform([], .15, .45) * mask)

        pixels = tf.cond(tf.random.uniform([]) < .5, shadowed, lambda: pixels)
        pixels = tf.cond(tf.random.uniform([]) < .15,
            lambda: tf.nn.avg_pool2d(pixels[None, ...], 3, 1, "SAME")[0], lambda: pixels)
        return tf.clip_by_value(pixels, 0., 1.) * 2. - 1.

    return tf.cond(tf.random.uniform([]) < .8, changed, lambda: normalized_rgb)


def fit_stage(model, train, validation, output: Path, phase, epochs, learning_rate,
              status, class_weight=None, initial_epoch=0, resume=False):
    """Keep latest optimizer/epoch state for recovery and best weights for selection."""
    import tensorflow as tf
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / (phase + ".csv")
    checkpoint = output / (phase + ".weights.h5")
    _, best_loss, saved_lr = epoch_log_state(log_path)
    model.compile(optimizer=tf.keras.optimizers.Adam(
        saved_lr if initial_epoch > 0 and saved_lr else learning_rate, clipnorm=1.),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    if initial_epoch >= epochs:
        if checkpoint.exists():
            model.load_weights(checkpoint)
        return None

    class Progress(tf.keras.callbacks.Callback):
        def on_epoch_begin(self, epoch, logs=None):
            self.current_epoch = epoch

        def on_train_batch_end(self, batch, logs=None):
            if (batch + 1) % 64 == 0:
                status(phase, completed_epoch=self.current_epoch, current_epoch=self.current_epoch + 1,
                       completed_batches=batch + 1, total_batches=self.params.get("steps"))

        def on_epoch_end(self, epoch, logs=None):
            status(phase, completed_epoch=epoch + 1,
                   metrics={k: float(v) for k, v in (logs or {}).items()})

    pending = output / (phase + ".pending.weights.h5")
    pending.unlink(missing_ok=True)  # A partial write from an interrupted save is never reused.
    best = tf.keras.callbacks.ModelCheckpoint(str(pending), monitor="val_loss",
                                             save_best_only=True, save_weights_only=True)
    if initial_epoch > 0 and best_loss is not None:
        best.best = best_loss
    backup_dir = output / "training-state" / phase
    if not resume and backup_dir.exists() and any(backup_dir.iterdir()):
        raise ValueError("Training-state backup exists; use --resume or a new output directory")

    class PublishBest(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            if pending.exists():
                pending.replace(checkpoint)

    history = model.fit(train, validation_data=validation, initial_epoch=initial_epoch,
        epochs=epochs, class_weight=class_weight,
        callbacks=[tf.keras.callbacks.TerminateOnNaN(), best, PublishBest(),
                   tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=.5, min_lr=1e-7),
                   tf.keras.callbacks.BackupAndRestore(str(backup_dir), delete_checkpoint=False),
                   tf.keras.callbacks.CSVLogger(str(log_path), append=initial_epoch > 0), Progress()], verbose=2)
    model.load_weights(checkpoint)
    return history
