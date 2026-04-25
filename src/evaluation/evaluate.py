import os
import json
import numpy as np

from src.evaluation.metrics import get_predictions, compute_metrics


def evaluate_model(model, data_generator, config):
    """
    Full evaluation pipeline
    """

    # ---------------------------
    # Predictions
    # ---------------------------
    y_true, y_pred, preds = get_predictions(model, data_generator)

    # ---------------------------
    # Metrics
    # ---------------------------
    results = compute_metrics(
        y_true,
        y_pred,
        data_generator.class_indices
    )

    # ---------------------------
    # Save results
    # ---------------------------
    output_dir = config["paths"]["outputs"]["reports"]
    os.makedirs(output_dir, exist_ok=True)

    # Save classification report
    report_path = os.path.join(output_dir, "classification_report.json")
    with open(report_path, "w") as f:
        json.dump(results["classification_report"], f, indent=4)

    # Save confusion matrix
    cm_path = os.path.join(output_dir, "confusion_matrix.npy")
    np.save(cm_path, results["confusion_matrix"])

    return results