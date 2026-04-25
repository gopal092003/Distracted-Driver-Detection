import tensorflow as tf


def get_train_augmentation(config: dict):
    """
    Build ImageDataGenerator for training using YAML config
    """
    aug_cfg = config.get("augmentations", {})

    return tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=aug_cfg.get("rotation_range", 0),
        width_shift_range=aug_cfg.get("width_shift_range", 0.0),
        height_shift_range=aug_cfg.get("height_shift_range", 0.0),
        shear_range=aug_cfg.get("shear_range", 0.0),
        zoom_range=aug_cfg.get("zoom_range", 0.0),
        horizontal_flip=aug_cfg.get("horizontal_flip", False),
        vertical_flip=aug_cfg.get("vertical_flip", False),
        brightness_range=aug_cfg.get("brightness_range", None),
        fill_mode=aug_cfg.get("fill_mode", "nearest"),
        validation_split=config.get("training", {}).get("validation_split", 0.2),
        preprocessing_function=None  # handled separately
    )


def get_test_augmentation():
    """
    No augmentation for validation/test
    """
    return tf.keras.preprocessing.image.ImageDataGenerator()