import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def get_predictions(model, data_generator):
    """
    Generate predictions and true labels from a generator
    """
    preds = model.predict(data_generator, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = data_generator.classes

    return y_true, y_pred, preds


def compute_metrics(y_true, y_pred, class_indices):
    """
    Compute classification metrics
    """
    class_labels = list(class_indices.keys())

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_labels,
        output_dict=True
    )

    conf_matrix = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)

    return {
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": conf_matrix
    }