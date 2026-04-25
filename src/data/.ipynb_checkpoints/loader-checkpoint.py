import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from .augmentation import get_train_augmentation, get_test_augmentation
from .preprocessing import get_preprocessing_function


def get_data_generators(config: dict):
    """
    Creates train + validation generators from directory
    """

    paths = config["paths"]["data"]
    model_cfg = config["model"]
    training_cfg = config["training"]

    train_dir = paths["train_dir"]

    image_size = model_cfg["input"]["image_size"]
    batch_size = training_cfg["batch_size"]

    model_name = model_cfg["name"]

    preprocessing_fn = get_preprocessing_function(model_name)

    # ---------------------------
    # Train generator
    # ---------------------------
    train_datagen = get_train_augmentation(config)

    train_datagen.preprocessing_function = preprocessing_fn

    train_data = train_datagen.flow_from_directory(
        train_dir,
        target_size=(image_size, image_size),
        batch_size=batch_size,
        subset="training",
        class_mode="categorical",
        shuffle=training_cfg.get("shuffle", True),
        seed=config["project"].get("seed", 42)
    )

    # ---------------------------
    # Validation generator
    # ---------------------------
    val_datagen = get_test_augmentation()
    val_datagen.preprocessing_function = preprocessing_fn

    val_data = val_datagen.flow_from_directory(
        train_dir,
        target_size=(image_size, image_size),
        batch_size=batch_size,
        subset="validation",
        class_mode="categorical",
        shuffle=False,
        seed=config["project"].get("seed", 42)
    )

    return train_data, val_data


def get_test_generator(config: dict):
    """
    Separate test generator (no augmentation)
    """
    paths = config["paths"]["data"]
    model_cfg = config["model"]
    training_cfg = config["training"]

    test_dir = paths.get("test_dir", None)
    if test_dir is None or not os.path.exists(test_dir):
        return None

    image_size = model_cfg["input"]["image_size"]
    batch_size = training_cfg["batch_size"]
    model_name = model_cfg["name"]

    preprocessing_fn = get_preprocessing_function(model_name)

    test_datagen = get_test_augmentation()
    test_datagen.preprocessing_function = preprocessing_fn

    test_data = test_datagen.flow_from_directory(
        test_dir,
        target_size=(image_size, image_size),
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False
    )

    return test_data