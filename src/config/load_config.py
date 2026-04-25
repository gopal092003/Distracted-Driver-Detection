import os
import yaml
from copy import deepcopy


# ---------------------------
# 🔹 YAML Loader
# ---------------------------
def load_yaml(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------
# 🔹 Recursive Merge
# ---------------------------
def merge_dicts(base: dict, override: dict):
    """
    Recursively merge override into base
    """
    result = deepcopy(base)

    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = value

    return result


# ---------------------------
# 🔹 Resolve Default Configs
# ---------------------------
def resolve_defaults(base_config: dict, configs_dir: str):
    """
    Loads and merges sub-configs defined in 'defaults'
    """
    defaults = base_config.get("defaults", {})
    final_config = deepcopy(base_config)

    for key, name in defaults.items():
        # Handle special case: paths.yaml is directly inside configs/
        if key == "paths":
            sub_path = os.path.join(configs_dir, f"{name}.yaml")
        else:
            sub_path = os.path.join(configs_dir, key, f"{name}.yaml")

        if not os.path.exists(sub_path):
            raise FileNotFoundError(f"Missing config: {sub_path}")

        sub_config = load_yaml(sub_path)

        # Merge under its key
        final_config[key] = merge_dicts(final_config.get(key, {}), sub_config)

    return final_config


# ---------------------------
# 🔹 Load Full Config
# ---------------------------
def load_config(config_path: str):
    """
    Full pipeline:
    1. Load base config
    2. Resolve defaults
    3. Return final merged config
    """
    base_config = load_yaml(config_path)
    configs_dir = os.path.dirname(config_path)

    final_config = resolve_defaults(base_config, configs_dir)

    return final_config