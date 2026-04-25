from tensorflow.keras.layers import (
    Input, Conv2D, BatchNormalization,
    MaxPooling2D, Flatten, Dense, Dropout
)
from tensorflow.keras.models import Model


def build_cnn(config: dict):
    model_cfg = config["model"]

    img_size = model_cfg["input"]["image_size"]
    channels = model_cfg["input"]["channels"]

    conv_layers = model_cfg["architecture"]["conv_layers"]
    kernel_size = model_cfg["architecture"]["kernel_size"]

    dense_units = model_cfg["architecture"]["dense_units"]
    dropout_conv = model_cfg["architecture"]["dropout_conv"]
    dropout_dense = model_cfg["architecture"]["dropout_dense"]

    num_classes = config["model"].get("num_classes", 10)

    inputs = Input(shape=(img_size, img_size, channels))
    x = inputs

    # Convolutional blocks
    for filters in conv_layers:
        x = Conv2D(filters, (kernel_size, kernel_size), activation='relu')(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=(2, 2))(x)
        x = Dropout(dropout_conv)(x)

    x = Flatten()(x)

    # Dense layers
    for units in dense_units:
        x = Dense(units, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(dropout_dense)(x)

    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    return model