from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
from tensorflow.keras.applications.vgg19 import preprocess_input as vgg_preprocess


def get_preprocessing_function(model_name: str):
    """
    Return correct preprocessing function based on model
    """

    model_name = model_name.lower()

    if "efficientnet" in model_name:
        return eff_preprocess

    elif "vgg" in model_name:
        return vgg_preprocess

    else:
        # custom CNN → normalize manually later
        return None