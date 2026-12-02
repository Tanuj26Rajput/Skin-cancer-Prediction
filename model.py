import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models


IMAGE_SIZE = (224, 224)
CLASS_NAMES = ("Non_Cancer", "Cancer")
DEFAULT_MODEL_PATH = Path(__file__).with_name("skin_cancer_model.keras")


def create_model() -> tf.keras.Model:
    model = models.Sequential(
        [
            layers.Input(shape=(*IMAGE_SIZE, 3)),
            layers.Rescaling(1.0 / 255),
            layers.Conv2D(6, kernel_size=3, activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPool2D(pool_size=2, strides=2),
            layers.Conv2D(16, kernel_size=3, activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPool2D(pool_size=2, strides=2),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.BatchNormalization(),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def train_model(dataset_dir: Path, output_path: Path, epochs: int) -> None:
    training_dir = dataset_dir / "Training"
    testing_dir = dataset_dir / "Testing"
    for split_dir in (training_dir, testing_dir):
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {split_dir}")

    tf.keras.utils.set_random_seed(42)
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        training_dir,
        image_size=IMAGE_SIZE,
        batch_size=32,
        label_mode="binary",
        class_names=list(CLASS_NAMES),
        validation_split=0.2,
        subset="training",
        seed=42,
        shuffle=True,
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        training_dir,
        image_size=IMAGE_SIZE,
        batch_size=32,
        label_mode="binary",
        class_names=list(CLASS_NAMES),
        validation_split=0.2,
        subset="validation",
        seed=42,
        shuffle=True,
    )
    test_dataset = tf.keras.utils.image_dataset_from_directory(
        testing_dir,
        image_size=IMAGE_SIZE,
        batch_size=32,
        label_mode="binary",
        class_names=list(CLASS_NAMES),
        shuffle=False,
    )

    model = create_model()
    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=2,
                restore_best_weights=True,
            )
        ],
    )
    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=0)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2%}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    inference_model = create_model()
    inference_model.set_weights(model.get_weights())
    inference_model.save(output_path)
    print(f"Saved trained model to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the skin cancer image classifier.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Dataset root containing Training and Testing class folders.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    train_model(args.dataset_dir, args.output, args.epochs)


if __name__ == "__main__":
    main()
