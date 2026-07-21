# Driver Behavior Detection

A deep learning system for classifying driver behaviors from images using convolutional neural networks and transfer learning models. The project follows a modular, configuration-driven architecture designed for experimentation, training, inference, and deployment.

This repository is a refactored and production-oriented implementation inspired by the original work:

https://github.com/venkatavamsi01/CNN_VGG19_EfficientNet_Distraction_Detection

---

## Overview

Driver distraction is one of the leading causes of road accidents. This project aims to classify driver behavior into one of ten categories using image classification models.

Supported classes include:

- Safe driving
- texting (left)
- texting (right)
- Talking on the phone (left)
- Talking on the phone (right)
- Drinking
- Reaching behind
- Hair and makeup
- Talking to a passenger
- Other distracted activities

The project is organized as a reusable machine learning system with separate modules for data processing, model training, evaluation, inference, and visualization.

---

## Features

- Modular training pipeline
- Configuration-driven experiments using YAML
- Support for multiple model architectures
- Transfer learning with pretrained networks
- Image inference
- Real-time webcam inference
- Training and evaluation utilities
- Grad-CAM visualizations
- Streamlit web application

---

## Models

The project currently supports:

- Custom CNN
- EfficientNetB3
- VGG19

Model architecture and training parameters can be changed through configuration files without modifying the training code.

---

## Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib
- Streamlit
- YAML

---

## Project Structure

```
driver-behavior-detection/
│
├── app/                    # Streamlit application
├── configs/                # YAML configuration files
├── models/                 # Saved models
├── outputs/                # Logs and evaluation outputs
│
├── src/
│   ├── data/               # Data pipeline
│   ├── evaluation/         # Evaluation metrics
│   ├── inference/          # Prediction modules
│   ├── models/             # Model definitions
│   ├── training/           # Training pipeline
│   ├── utils/              # Utility functions
│   └── visualization/      # Grad-CAM and plots
│
├── main.py
└── README.md
```

---

## Dataset

The project expects the dataset to follow the structure below:

```
data/
└── splits/
    ├── train/
    │   ├── c0
    │   ├── c1
    │   └── ...
    └── test/
```

Each folder represents one driver behavior class.

The dataset is not included in this repository due to its size.

---

## Installation

Clone the repository:

```bash
git clone -b refactor-architecture --single-branch https://github.com/gopal092003/Distracted-Driver-Detection.git

cd driver-behavior-detection
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## Training

Run the training pipeline:

```bash
python main.py
```

The pipeline will:

- load configuration files
- preprocess the dataset
- train the selected model
- save checkpoints
- evaluate model performance
- save the trained model

---

## Evaluation

If a test dataset is available, evaluation is performed automatically after training.

Generated outputs include:

- Classification report
- Confusion matrix
- Performance metrics

---

## Inference

### Predict a Single Image

```python
from src.inference.predict import predict_image

result = predict_image(model, "image.jpg", config, class_indices)

print(result)
```

### Real-Time Webcam Inference

```python
from src.inference.realtime import run_realtime_inference

run_realtime_inference(model, config, class_indices)
```

---

## Streamlit Application

Launch the web interface:

```bash
streamlit run app/streamlit_app.py
```

The application allows users to:

- Upload an image
- View the predicted driver behavior
- Display prediction confidence

---

## Visualization

The project includes utilities for visualizing model performance and predictions.

Available visualizations include:

- Training and validation curves
- Confusion matrix
- Grad-CAM activation maps

---

## Configuration

Training parameters are managed through YAML configuration files.

Examples include:

- Model architecture
- Batch size
- Number of epochs
- Dataset paths
- Learning rate

Example:

```yaml
model:
  name: EfficientNetB3

training:
  batch_size: 32
  epochs: 25
```

---

## Future Improvements

- Hyperparameter optimization
- Model ensembling
- FastAPI deployment
- Mobile deployment
- Experiment tracking with MLflow

---

## Acknowledgements

This project is inspired by the work of:

https://github.com/venkatavamsi01/CNN_VGG19_EfficientNet_Distraction_Detection

The original implementation has been significantly refactored into a modular and production-oriented architecture with support for configurable training, inference, visualization, and deployment.

---

## Author

**Gopal Gupta**

GitHub: https://github.com/gopal092003

---

## License

This project is intended for educational and research purposes.
