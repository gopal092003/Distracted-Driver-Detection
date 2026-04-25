from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import os


def get_callbacks(config: dict):
    callbacks_cfg = config["training"].get("callbacks", {})
    paths_cfg = config["paths"]["models"]

    checkpoint_dir = paths_cfg["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    callbacks = []

    # Early Stopping
    if "early_stopping" in callbacks_cfg:
        es_cfg = callbacks_cfg["early_stopping"]
        callbacks.append(
            EarlyStopping(
                monitor=es_cfg.get("monitor", "val_loss"),
                patience=es_cfg.get("patience", 5),
                restore_best_weights=True
            )
        )

    # Model Checkpoint
    if "model_checkpoint" in callbacks_cfg:
        ck_cfg = callbacks_cfg["model_checkpoint"]
        filepath = os.path.join(checkpoint_dir, "best_model.h5")

        callbacks.append(
            ModelCheckpoint(
                filepath=filepath,
                monitor=ck_cfg.get("monitor", "val_loss"),
                save_best_only=ck_cfg.get("save_best_only", True),
                mode="min",
                verbose=1
            )
        )

    # Reduce LR
    if "reduce_lr" in callbacks_cfg:
        lr_cfg = callbacks_cfg["reduce_lr"]
        callbacks.append(
            ReduceLROnPlateau(
                monitor=lr_cfg.get("monitor", "val_loss"),
                factor=lr_cfg.get("factor", 0.3),
                patience=lr_cfg.get("patience", 3),
                verbose=1
            )
        )

    return callbacks