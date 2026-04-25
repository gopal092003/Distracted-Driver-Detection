def validate_config(config: dict):
    """
    Basic sanity checks for required fields
    """

    required_top_keys = ["project", "defaults", "system", "logging"]

    for key in required_top_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: '{key}'")

    # Model checks
    if "model" not in config:
        raise ValueError("Model config not loaded")

    model_keys = ["name", "input"]
    for key in model_keys:
        if key not in config["model"]:
            raise ValueError(f"Missing model key: '{key}'")

    # Training checks
    if "training" not in config:
        raise ValueError("Training config missing")

    training_keys = ["batch_size", "epochs"]
    for key in training_keys:
        if key not in config["training"]:
            raise ValueError(f"Missing training key: '{key}'")

    # Paths checks
    if "paths" not in config:
        raise ValueError("Paths config missing")

    if "data" not in config["paths"]:
        raise ValueError("Paths must include data section")

    print("✅ Config validation passed")


def print_config_summary(config: dict):
    """
    Clean summary for debugging/logging
    """
    print("\n===== CONFIG SUMMARY =====")

    print("\nProject:")
    print(config.get("project", {}))

    print("\nModel:")
    print(config.get("model", {}).get("name"))

    print("\nTraining:")
    print(config.get("training", {}))

    print("\nData Paths:")
    print(config.get("paths", {}).get("data", {}))

    print("\n==========================\n")