import os
import pickle

from src.models.cnn import build_cnn
from src.models.vgg import build_vgg
from src.models.efficientnet import build_efficientnet

from src.data.loader import get_data_generators
from src.training.callbacks import get_callbacks
from src.training.trainer import compile_model, train_one_run

from src.utils.helpers import get_class_weights, save_model
from src.utils.logger import get_logger, log_config


def build_model_from_config(config):
    model_name = config["model"]["name"].lower()

    if "efficientnet" in model_name:
        return build_efficientnet(config)

    elif "vgg" in model_name:
        return build_vgg(config)

    elif "cnn" in model_name:
        return build_cnn(config)

    else:
        raise ValueError(f"Unknown model: {model_name}")


def run_training(config):
    # ---------------------------
    # Logger
    # ---------------------------
    logger = get_logger("train", config["logging"]["save_dir"])
    log_config(logger, config)

    # ---------------------------
    # Data
    # ---------------------------
    logger.info("Loading data...")
    train_data, val_data = get_data_generators(config)

    model_dir = config["paths"]["models"]["final_dir"]
    os.makedirs(model_dir, exist_ok=True)
    
    ci_path = os.path.join(model_dir, "class_indices.pkl")
    
    with open(ci_path, "wb") as f:
        pickle.dump(train_data.class_indices, f)

    # ---------------------------
    # Model
    # ---------------------------
    logger.info("Building model...")
    model = build_model_from_config(config)

    # ---------------------------
    # Compile
    # ---------------------------
    logger.info("Compiling model...")
    model = compile_model(model, config)

    # ---------------------------
    # Class weights
    # ---------------------------
    cw_cfg = {}
    if "class_weights" in config:
        cw_cfg = config["class_weights"]

    class_weights = get_class_weights(train_data, cw_cfg)

    # ---------------------------
    # Callbacks
    # ---------------------------
    callbacks = get_callbacks(config)

    # ---------------------------
    # Train
    # ---------------------------
    logger.info("Starting training...")
    history = train_one_run(
        model,
        train_data,
        val_data,
        config,
        callbacks=callbacks,
        class_weights=class_weights
    )

    # ---------------------------
    # Save final model
    # ---------------------------
    final_dir = config["paths"]["models"]["final_dir"]
    os.makedirs(final_dir, exist_ok=True)

    model_path = os.path.join(final_dir, "final_model.h5")
    save_model(model, model_path)

    logger.info(f"Model saved to {model_path}")

    return model, history