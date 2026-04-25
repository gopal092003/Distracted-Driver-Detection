import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

from src.data.preprocessing import get_preprocessing_function


# ---------------------------
# 🔹 Find Last Conv Layer
# ---------------------------
def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in model")


# ---------------------------
# 🔹 Grad-CAM
# ---------------------------
def generate_gradcam(model, img_path, config, class_indices):
    """
    Generates Grad-CAM heatmap
    """

    model_name = config["model"]["name"]
    image_size = config["model"]["input"]["image_size"]

    preprocessing_fn = get_preprocessing_function(model_name)

    # Load image
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (image_size, image_size)).astype("float32")

    if preprocessing_fn:
        img_input = preprocessing_fn(img_resized)
    else:
        img_input = img_resized / 255.0

    img_input = np.expand_dims(img_input, axis=0)

    # Get last conv layer
    last_conv_layer_name = get_last_conv_layer(model)

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_input)
        class_idx = tf.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()

    return img, heatmap


# ---------------------------
# 🔹 Overlay Heatmap
# ---------------------------
def overlay_gradcam(img, heatmap, alpha=0.4):
    """
    Overlay heatmap on original image
    """
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)

    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    superimposed = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)

    return superimposed


# ---------------------------
# 🔹 Display Grad-CAM
# ---------------------------
def show_gradcam(model, img_path, config, class_indices):
    img, heatmap = generate_gradcam(model, img_path, config, class_indices)
    overlay = overlay_gradcam(img, heatmap)

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title("Grad-CAM")
    plt.axis("off")

    plt.show()