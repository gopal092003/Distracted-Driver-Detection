# 🚗 Driver Behavior Detection (Distraction Detection)

A scalable deep learning system for detecting driver distractions using CNNs and transfer learning models such as EfficientNet and VGG19.

This project is an improved, production-style version of the original work from:
👉 https://github.com/venkatavamsi01/CNN_VGG19_EfficientNet_Distraction_Detection

---

## 📌 Overview

Driver distraction is a major cause of road accidents. This project classifies driver behavior into 10 categories such as:

* Safe driving
* Texting (left/right)
* Talking on phone (left/right)
* Drinking
* Reaching behind
* Hair & makeup
* Talking to passenger

The system is designed to be:

* Modular
* Config-driven
* Scalable
* Deployment-ready

---

## 🧠 Models Used

* Custom CNN
* Transfer Learning:

  * EfficientNetB3
  * VGG19

Supports fine-tuning and configurable architectures via YAML.

---

## 🏗️ Project Structure

```
driver-behavior-detection/
│
├── configs/              # YAML configs
├── src/                  # Core source code
│   ├── data/             # Data pipeline
│   ├── models/           # Model definitions
│   ├── training/         # Training pipeline
│   ├── evaluation/       # Metrics & evaluation
│   ├── inference/        # Prediction logic
│   ├── visualization/    # Plots & Grad-CAM
│   └── utils/            # Helpers & logger
│
├── app/                  # Streamlit app
├── models/               # Saved models
├── outputs/              # Logs, reports, figures
├── main.py               # Training entry point
```

---

## ⚙️ Installation

```bash
git clone -b refactor-architecture --single-branch https://github.com/gopal092003/Distracted-Driver-Detection.git
cd driver-behavior-detection

pip install -r requirements.txt
```

---

## 📂 Dataset

The dataset should follow this structure:

```
data/splits/train/
    c0/
    c1/
    ...
    c9/
```

Each folder contains images for one class.

> ⚠️ Dataset is not included in this repo due to size.

---

## 🚀 Training

Run training using:

```bash
python main.py
```

This will:

* Load config
* Train model
* Save checkpoints
* Save final model

---

## 📊 Evaluation

Evaluation runs automatically after training (if test set exists).

Outputs:

* Classification report (JSON)
* Confusion matrix (NumPy file)

---

## 🔍 Inference

### Single Image

```python
from src.inference.predict import predict_image

result = predict_image(model, "image.jpg", config, class_indices)
print(result)
```

---

### Real-Time (Webcam)

```python
from src.inference.realtime import run_realtime_inference

run_realtime_inference(model, config, class_indices)
```

---

## 🌐 Web App (Streamlit)

```bash
streamlit run app/streamlit_app.py
```

Features:

* Upload image
* Get prediction + confidence

---

## 📈 Visualization

* Training curves
* Confusion matrix
* Grad-CAM (model explainability)

---

## 🔧 Configuration

All parameters are controlled via YAML:

* `configs/model/` → model configs
* `configs/training/` → training configs
* `configs/paths.yaml` → paths

Example:

```yaml
model:
  name: EfficientNetB3

training:
  batch_size: 32
  epochs: 25
```

---

## 🔥 Improvements Over Original Repo

* Modular architecture (no notebook dependency)
* YAML-based configuration
* Proper preprocessing for pretrained models
* Inference pipeline (missing in original)
* Real-time detection support
* Evaluation metrics beyond accuracy
* Visualization (Grad-CAM)
* Streamlit deployment

---

## 📌 Future Improvements

* Hyperparameter tuning
* Model ensembling
* Mobile deployment
* API deployment (FastAPI)

---

## 🤝 Acknowledgement

Original implementation inspiration:
👉 https://github.com/venkatavamsi01/CNN_VGG19_EfficientNet_Distraction_Detection

---

## 📜 License

This project is for educational and research purposes.
