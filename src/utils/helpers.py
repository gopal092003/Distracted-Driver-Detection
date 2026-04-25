import os
import random
import numpy as np
import tensorflow as tf
import yaml


# ---------------------------
# 🔹 Reproducibility
# ---------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ---------------------------
# 🔹 Device selection
# ---------------------------
def get_device():
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        return "gpu"
    return "cpu"


# ---------------------------
# 🔹 YAML Loader
# ---------------------------
def load_yaml(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------
# 🔹 Config Merger
# ---------------------------
def merge_configs(base: dict, override: dict):
    """
    Recursively merge two dictionaries
    """
    for key, value in override.items():
        if isinstance(value, dict) and key in base:
            base[key] = merge_configs(base.get(key, {}), value)
        else:
            base[key] = value
    return base


# ---------------------------
# 🔹 Load Full Config Pipeline
# ---------------------------
def load_full_config(config_path: str):
    """
    Loads main config + sub configs (model, training, etc.)
    """
    base_config = load_yaml(config_path)

    configs_dir = os.path.dirname(config_path)

    # Resolve defaults
    defaults = base_config.get("defaults", {})

    for key, file_name in defaults.items():
        sub_path = os.path.join(configs_dir, key, f"{file_name}.yaml")

        # Special case: paths.yaml not in subfolder
        if key == "paths":
            sub_path = os.path.join(configs_dir, f"{file_name}.yaml")

        if os.path.exists(sub_path):
            sub_config = load_yaml(sub_path)
            base_config[key] = sub_config

    return base_config


# ---------------------------
# 🔹 Class Weights
# ---------------------------
def get_class_weights(train_data, config):
    """
    Compute class weights based on config
    """
    if not config.get("use_class_weights", False):
        return None

    strategy = config.get("strategy", "balanced")

    if strategy == "balanced":
        from sklearn.utils.class_weight import compute_class_weight

        classes = np.unique(train_data.classes)
        weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=train_data.classes
        )

        return dict(enumerate(weights))

    elif strategy == "manual":
        manual = config.get("manual_weights", {})
        return {int(k[1]): v for k, v in manual.items()}  # c0 → 0

    return None


# ---------------------------
# 🔹 Model Save/Load
# ---------------------------
def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)


def load_model(path: str):
    from tensorflow.keras.models import load_model
    return load_model(path)


# ---------------------------
# 🔹 Directory Utility
# ---------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)