"""Train the course project's U-Net on paired road images and lane masks."""

import argparse
import random
from pathlib import Path


IMAGE_SIZE = (256, 256)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def index_files(directory):
    if not directory.is_dir():
        raise ValueError(f"Missing directory: {directory}")
    index = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in index:
                raise ValueError(f"Duplicate filename stem in {directory}: {path.stem}")
            index[path.stem] = path
    return index


def read_pairs(directory):
    images = index_files(directory / "images")
    masks = index_files(directory / "masks")
    unpaired = images.keys() ^ masks.keys()
    if unpaired:
        examples = ", ".join(sorted(unpaired)[:3])
        raise ValueError(f"Missing image or mask for {len(unpaired)} sample(s): {examples}")
    if not images:
        raise ValueError(f"No image/mask pairs found in {directory}")
    return [(images[key], masks[key]) for key in sorted(images)]


def split_pairs(data_dir, val_dir, val_fraction, seed):
    pairs = read_pairs(data_dir)
    if val_dir is not None:
        validation = read_pairs(val_dir)
        overlap = {image.stem for image, _ in pairs} & {image.stem for image, _ in validation}
        if overlap:
            raise ValueError(f"Sample appears in both training and validation: {min(overlap)}")
        return pairs, validation

    if len(pairs) < 2:
        raise ValueError("A validation split needs at least two pairs, or a separate --val-dir.")
    if not 0 < val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1 (exclusive).")
    random.Random(seed).shuffle(pairs)
    count = min(len(pairs) - 1, max(1, round(len(pairs) * val_fraction)))
    return pairs[count:], pairs[:count]


def preprocess_rgb(image, size=IMAGE_SIZE):
    """Resize a uint8 RGB image and scale its pixels to the model's input range."""
    import tensorflow as tf

    return tf.image.resize(image, size, antialias=True) / 255.0


def make_dataset(pairs, batch_size, *, shuffle=False, seed=42):
    import tensorflow as tf

    def load_pair(image_path, mask_path):
        image = tf.io.decode_image(tf.io.read_file(image_path), channels=3, expand_animations=False)
        mask = tf.io.decode_image(tf.io.read_file(mask_path), channels=1, expand_animations=False)
        image.set_shape([None, None, 3])
        mask.set_shape([None, None, 1])
        mask = tf.image.resize(mask, IMAGE_SIZE, method="nearest")
        return preprocess_rgb(image), tf.cast(mask >= 128, tf.float32)

    images = [str(image) for image, _ in pairs]
    masks = [str(mask) for _, mask in pairs]
    dataset = tf.data.Dataset.from_tensor_slices((images, masks))
    if shuffle:
        dataset = dataset.shuffle(len(pairs), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def soft_dice(y_true, y_pred):
    """Return one soft overlap score per image for Keras to average."""
    import tensorflow as tf

    axes = (1, 2, 3)
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    total = tf.reduce_sum(y_true, axis=axes) + tf.reduce_sum(y_pred, axis=axes)
    return (2.0 * intersection + 1e-6) / (total + 1e-6)


def dice_loss(y_true, y_pred):
    return 1.0 - soft_dice(y_true, y_pred)


def build_unet():
    from tensorflow import keras

    layers = keras.layers

    def conv_block(x, filters):
        x = layers.Conv2D(filters, 3, activation="relu", padding="same")(x)
        return layers.Conv2D(filters, 3, activation="relu", padding="same")(x)

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = inputs
    skips = []
    encoder_filters = (32, 64, 128, 256)
    for filters in encoder_filters:
        x = conv_block(x, filters)
        skips.append(x)
        x = layers.MaxPooling2D()(x)

    x = conv_block(x, 512)
    for filters, skip in zip(reversed(encoder_filters), reversed(skips)):
        x = layers.UpSampling2D()(x)
        x = layers.Concatenate()([x, skip])
        x = conv_block(x, filters)

    output = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return keras.Model(inputs, output, name="lane_unet")


def train_model(training, validation, model_out, *, seed=42, batch_size=2, epochs=30):
    """Fit U-Net and save the complete model with the lowest validation loss."""
    if model_out.suffix != ".keras":
        raise ValueError("The model destination must end in .keras")
    if batch_size < 1 or epochs < 1:
        raise ValueError("Batch size and epochs must be positive integers")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be between 0 and 4294967295")

    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    tf.keras.utils.register_keras_serializable("lane")(soft_dice)
    tf.keras.utils.register_keras_serializable("lane")(dice_loss)
    model = build_unet()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss=dice_loss,
        metrics=[soft_dice],
    )
    model_out.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(model_out), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4),
    ]
    print(f"Training: {len(training)} pairs. Validation: {len(validation)} pairs.")
    return model.fit(
        make_dataset(training, batch_size, shuffle=True, seed=seed),
        validation_data=make_dataset(validation, batch_size),
        epochs=epochs,
        shuffle=False,  # Training pairs are shuffled in the tf.data pipeline.
        callbacks=callbacks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with images/ and masks/.")
    parser.add_argument("--model-out", type=Path, required=True, help="Destination for the best .keras model.")
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument("--val-dir", type=Path, help="Separate validation directory with images/ and masks/.")
    validation.add_argument("--val-fraction", type=float, default=0.2, help="Fraction held out if --val-dir is omitted (default: 0.2).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    try:
        training, validation_pairs = split_pairs(args.data_dir, args.val_dir, args.val_fraction, args.seed)
        train_model(
            training, validation_pairs, args.model_out,
            seed=args.seed, batch_size=args.batch_size, epochs=args.epochs,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
