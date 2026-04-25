from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model


def build_efficientnet(config: dict):
    model_cfg = config["model"]

    img_size = model_cfg["input"]["image_size"]
    channels = model_cfg["input"]["channels"]
    weights = model_cfg.get("weights", "imagenet")

    base_model = EfficientNetB3(
        include_top=False,
        weights=weights,
        input_shape=(img_size, img_size, channels)
    )

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(model_cfg["architecture"]["dense_units"], activation='relu')(x)
    x = Dropout(model_cfg["architecture"]["dropout"])(x)
    outputs = Dense(config["model"].get("num_classes", 10), activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=outputs)

    # Freeze / unfreeze logic
    freeze_cfg = model_cfg.get("freeze", {})

    if freeze_cfg.get("freeze_all", True):
        for layer in base_model.layers:
            layer.trainable = False

    unfreeze_last_n = freeze_cfg.get("unfreeze_last_n", 0)
    if unfreeze_last_n > 0:
        for layer in base_model.layers[-unfreeze_last_n:]:
            layer.trainable = True

    return model