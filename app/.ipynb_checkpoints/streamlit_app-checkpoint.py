import streamlit as st
import pickle
from PIL import Image

from src.config.load_config import load_config
from src.models.efficientnet import build_efficientnet
from src.models.vgg import build_vgg
from src.models.cnn import build_cnn
from src.utils.helpers import load_model
from src.inference.predict import predict_image


# ---------------------------
# 🔹 Load Config
# ---------------------------
CONFIG_PATH = "configs/config.yaml"
config = load_config(CONFIG_PATH)


# ---------------------------
# 🔹 Load Model
# ---------------------------
@st.cache_resource
def load_trained_model():
    model_path = config["paths"]["models"]["final_dir"] + "/final_model.h5"
    return load_model(model_path)


# ---------------------------
# 🔹 Load Class Indices
# ---------------------------
@st.cache_resource
def load_class_indices():
    ci_path = config["paths"]["models"]["final_dir"] + "/class_indices.pkl"

    with open(ci_path, "rb") as f:
        class_indices = pickle.load(f)


model = load_trained_model()
class_indices = load_class_indices()


# ---------------------------
# 🔹 UI
# ---------------------------
st.title("🚗 Driver Behavior Detection")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Save temp file
    temp_path = "temp.jpg"
    image.save(temp_path)

    # Predict
    result = predict_image(model, temp_path, config, class_indices)

    st.subheader("Prediction")
    st.write(f"Class: {result['label']}")
    st.write(f"Confidence: {result['confidence']:.2f}")