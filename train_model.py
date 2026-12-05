"""Train a CNN model on plant leaf images organized by class folder."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset"
MODEL_PATH = ROOT / "plant_disease_model.keras"
CLASSES_PATH = ROOT / "class_names.json"
HISTORY_PLOT_PATH = ROOT / "training_history.png"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 123


def build_model(num_classes: int) -> tf.keras.Model:
    """Create and compile the CNN classification model."""
    augment = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.12),
            layers.RandomZoom(0.12),
        ],
        name="data_augmentation",
    )

    model = models.Sequential(
        [
            layers.Input(shape=(*IMG_SIZE, 3)),
            augment,
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(256, 3, padding="same", activation="relu"),
            layers.MaxPooling2D(),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.35),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.25),
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plot(history: tf.keras.callbacks.History) -> None:
    """Save accuracy and loss curves from training history."""
    epochs_range = range(1, len(history.history["accuracy"]) + 1)

    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax_acc.plot(epochs_range, history.history["accuracy"], label="Training")
    ax_acc.plot(epochs_range, history.history["val_accuracy"], label="Validation")
    ax_acc.set_title("Model Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    ax_loss.plot(epochs_range, history.history["loss"], label="Training")
    ax_loss.plot(epochs_range, history.history["val_loss"], label="Validation")
    ax_loss.set_title("Model Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(HISTORY_PLOT_PATH, dpi=150)
    plt.close(fig)


def main() -> None:
    """Load dataset, train the CNN, and save model artifacts."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Create dataset folder: {DATA_DIR}")

    class_dirs = [p for p in DATA_DIR.iterdir() if p.is_dir()]
    if len(class_dirs) < 2:
        raise ValueError(
            "Add at least two disease/healthy class folders inside dataset/."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )

    class_names = train_ds.class_names
    if len(class_names) < 2:
        raise ValueError(
            "Add at least two class folders with images inside dataset/."
        )

    print("Classes:", class_names)
    CLASSES_PATH.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    model = build_model(len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    if not MODEL_PATH.exists():
        model.save(MODEL_PATH)

    save_training_plot(history)

    best_val_acc = max(history.history["val_accuracy"]) * 100
    final_train_acc = history.history["accuracy"][-1] * 100
    final_val_acc = history.history["val_accuracy"][-1] * 100

    print(f"Training complete. Model saved to {MODEL_PATH.name}.")
    print(f"Training plot saved to {HISTORY_PLOT_PATH.name}.")
    print(f"Final training accuracy: {final_train_acc:.2f} %")
    print(f"Final validation accuracy: {final_val_acc:.2f} %")
    print(f"Best validation accuracy: {best_val_acc:.2f} %")


if __name__ == "__main__":
    main()
