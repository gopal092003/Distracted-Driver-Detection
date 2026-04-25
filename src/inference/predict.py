import numpy as np
import cv2

from src.data.preprocessing import get_preprocessing_function


def load_and_preprocess_image(img_path, image_size, preprocessing_fn=None):
    """
    Load and preprocess a single image
    """
    img = cv2.imread(img_path)

    if img is None:
        raise ValueError(f"Unable to read image: {img_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size, image_size))

    img = img.astype("float32")

    if preprocessing_fn:
        img = preprocessing_fn(img)
    else:
        img = img / 255.0  # fallback for custom CNN

    img = np.expand_dims(img, axis=0)

    return img


def predict_image(model, img_path, config, class_indices):
    """
    Predict class for a single image
    """

    model_name = config["model"]["name"]
    image_size = config["model"]["input"]["image_size"]

    preprocessing_fn = get_preprocessing_function(model_name)

    img = load_and_preprocess_image(
        img_path,
        image_size,
        preprocessing_fn
    )

    preds = model.predict(img, verbose=0)
    class_id = np.argmax(preds)
    confidence = float(np.max(preds))

    # Reverse class_indices
    idx_to_class = {v: k for k, v in class_indices.items()}
    label = idx_to_class[class_id]

    return {
        "class_id": int(class_id),
        "label": label,
        "confidence": confidence
    }