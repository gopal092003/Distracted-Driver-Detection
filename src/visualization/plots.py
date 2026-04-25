import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------
# 🔹 Training History Plot
# ---------------------------
def plot_training_history(history, save_dir=None):
    """
    Plots accuracy and loss curves
    """
    hist = history.history

    plt.figure()

    # Accuracy
    if "accuracy" in hist:
        plt.plot(hist["accuracy"], label="train_accuracy")
    if "val_accuracy" in hist:
        plt.plot(hist["val_accuracy"], label="val_accuracy")

    # Loss
    if "loss" in hist:
        plt.plot(hist["loss"], label="train_loss")
    if "val_loss" in hist:
        plt.plot(hist["val_loss"], label="val_loss")

    plt.title("Training History")
    plt.xlabel("Epochs")
    plt.ylabel("Value")
    plt.legend()
    plt.grid()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, "training_history.png"))

    plt.show()


# ---------------------------
# 🔹 Confusion Matrix Plot
# ---------------------------
def plot_confusion_matrix(cm, class_labels, save_dir=None):
    """
    Plots confusion matrix
    """
    plt.figure(figsize=(10, 8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels
    )

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, "confusion_matrix.png"))

    plt.show()