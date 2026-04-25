import tensorflow as tf


def compile_model(model, config: dict):
    model_cfg = config["model"]

    optimizer_cfg = model_cfg.get("optimizer", {})
    opt_type = optimizer_cfg.get("type", "adam")
    lr = optimizer_cfg.get("learning_rate", 1e-4)

    # Optimizer selection
    if opt_type == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    elif opt_type == "rmsprop":
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=lr)
    else:
        raise ValueError(f"Unsupported optimizer: {opt_type}")

    loss = model_cfg.get("loss", "categorical_crossentropy")
    metrics = model_cfg.get("metrics", ["accuracy"])

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics
    )

    return model


def train_one_run(model, train_data, val_data, config, callbacks=None, class_weights=None):
    training_cfg = config["training"]

    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=training_cfg["epochs"],
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )

    return history