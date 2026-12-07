import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 5
PROJECT_DIR = Path(__file__).resolve().parent
TRAINING_DIR = PROJECT_DIR / "Images" / "training"
REFINED_CHECKPOINT = PROJECT_DIR / "refined_road_unet.keras"
LEGACY_CHECKPOINT = PROJECT_DIR / "best_road_unet.keras"


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def preprocess_image(image, img_size=IMAGE_SIZE):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA)


def load_images_and_masks(images_path, masks_path, img_size=IMAGE_SIZE):
    image_files = sorted(Path(images_path).glob("*.png"))
    if not image_files:
        raise ValueError(f"No PNG images found in {images_path}")

    images, masks = [], []
    for image_path in image_files:
        category, frame = image_path.stem.rsplit("_", 1)
        mask_path = Path(masks_path) / f"{category}_road_{frame}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing road mask: {mask_path}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
        if mask is None:
            raise ValueError(f"Could not read road mask: {mask_path}")
        mask = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
        # KITTI uses magenta for road, red for background, and black for unlabeled.
        blue, _, red = cv2.split(mask)
        target = np.where(red == 0, -1, blue > 0).astype(np.float32)
        masks.append(target[..., None])
        images.append(preprocess_image(read_image(image_path), img_size))

    return np.asarray(images, dtype=np.float32) / 255.0, np.stack(masks)


def dice_coef(y_true, y_pred, smooth=1e-6):
    valid = y_true >= 0
    target = tf.where(valid, y_true, 0.0)
    prediction = tf.where(valid, y_pred, 0.0)
    intersection = tf.reduce_sum(target * prediction)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(target) + tf.reduce_sum(prediction) + smooth
    )


@keras.utils.register_keras_serializable(package="RoadSegmentation")
def bce_dice_loss(y_true, y_pred):
    valid = y_true >= 0
    target = tf.where(valid, y_true, 0.0)
    bce = keras.losses.binary_crossentropy(target, y_pred)
    valid_pixels = tf.cast(tf.squeeze(valid, axis=-1), bce.dtype)
    masked_bce = tf.math.divide_no_nan(
        tf.reduce_sum(bce * valid_pixels), tf.reduce_sum(valid_pixels)
    )
    return masked_bce + 1.0 - dice_coef(y_true, y_pred)


def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return x


def unet_model(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)):
    inputs = keras.Input(input_shape)

    c1 = conv_block(inputs, 32)
    p1 = layers.MaxPooling2D()(c1)

    c2 = conv_block(p1, 64)
    p2 = layers.MaxPooling2D()(c2)

    c3 = conv_block(p2, 128)
    p3 = layers.MaxPooling2D()(c3)

    b = conv_block(p3, 256)

    u1 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(b)
    u1 = layers.concatenate([u1, c3])
    c4 = conv_block(u1, 128)

    u2 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c4)
    u2 = layers.concatenate([u2, c2])
    c5 = conv_block(u2, 64)

    u3 = layers.Conv2DTranspose(32, 2, strides=2, padding="same")(c5)
    u3 = layers.concatenate([u3, c1])
    c6 = conv_block(u3, 32)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(c6)

    return keras.Model(inputs, outputs)


def validation_split():
    images_path = TRAINING_DIR / "image_2"
    images, masks = load_images_and_masks(images_path, TRAINING_DIR / "gt_image_2")
    categories = [path.stem.rsplit("_", 1)[0] for path in sorted(images_path.glob("*.png"))]
    return train_test_split(
        images, masks, test_size=0.2, random_state=42, stratify=categories
    )


def report_metrics(model, images, masks):
    predicted = model.predict(images, batch_size=BATCH_SIZE, verbose=0) >= 0.5
    valid = masks >= 0
    actual = masks == 1
    true_positives = np.count_nonzero(predicted & actual)
    false_positives = np.count_nonzero(predicted & valid & ~actual)
    false_negatives = np.count_nonzero(~predicted & actual)
    union = true_positives + false_positives + false_negatives
    iou = true_positives / union if union else float("nan")
    dice = 2 * true_positives / (union + true_positives) if union else float("nan")
    print(f"Validation ({len(images)} images) | road IoU {iou:.4f} | Dice {dice:.4f}")


def train(checkpoint, epochs):
    keras.utils.set_random_seed(42)
    x_train, x_val, y_train, y_val = validation_split()
    model = unet_model()
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss=bce_dice_loss)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        callbacks=[
            keras.callbacks.ModelCheckpoint(checkpoint, save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
            keras.callbacks.EarlyStopping(patience=4),
        ],
    )
    print(f"Saved checkpoint to {checkpoint}")
    report_metrics(keras.models.load_model(checkpoint, compile=False), x_val, y_val)


def write_overlay(checkpoint, image_path, output_path):
    model = keras.models.load_model(checkpoint, compile=False)
    original = read_image(image_path)
    rgb = preprocess_image(original).astype(np.float32) / 255.0
    probabilities = model.predict(rgb[None], verbose=0)[0, :, :, 0]
    road = cv2.resize(probabilities, original.shape[1::-1], interpolation=cv2.INTER_LINEAR) >= 0.5
    overlay = original.copy()
    overlay[road] = (0.5 * original[road] + np.array([0, 127.5, 0])).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), overlay):
        raise OSError(f"Could not write overlay: {output_path}")
    print(f"Saved overlay to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate the KITTI road U-Net.")
    commands = parser.add_subparsers(dest="command")
    training = commands.add_parser("train", help="Train a road model (default command)")
    training.add_argument("--epochs", type=int, default=EPOCHS)
    training.add_argument("--checkpoint", type=Path, default=REFINED_CHECKPOINT)
    default_checkpoint = REFINED_CHECKPOINT if REFINED_CHECKPOINT.is_file() else LEGACY_CHECKPOINT
    evaluate = commands.add_parser("evaluate", help="Score a checkpoint on the validation split")
    evaluate.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    overlay = commands.add_parser("overlay", help="Save a road overlay for an image")
    overlay.add_argument("image", type=Path)
    overlay.add_argument("output", type=Path)
    overlay.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    args = parser.parse_args()

    if args.command is None:
        train(REFINED_CHECKPOINT, EPOCHS)
    elif args.command == "train":
        if args.epochs < 1:
            training.error("--epochs must be positive")
        train(args.checkpoint, args.epochs)
    elif args.command == "evaluate":
        _, x_val, _, y_val = validation_split()
        print(f"Evaluating {args.checkpoint}")
        report_metrics(keras.models.load_model(args.checkpoint, compile=False), x_val, y_val)
    else:
        write_overlay(args.checkpoint, args.image, args.output)


if __name__ == "__main__":
    main()
