from src.config.load_config import load_config
from src.config.schema import validate_config

from src.training.train import run_training
from src.data.loader import get_test_generator
from src.evaluation.evaluate import evaluate_model


def main():
    # ---------------------------
    # Load config
    # ---------------------------
    config = load_config("configs/config.yaml")
    validate_config(config)

    # ---------------------------
    # Train
    # ---------------------------
    model, history = run_training(config)

    # ---------------------------
    # Evaluate
    # ---------------------------
    test_data = get_test_generator(config)

    if test_data is not None:
        results = evaluate_model(model, test_data, config)
        print("Evaluation Results:", results)


if __name__ == "__main__":
    main()