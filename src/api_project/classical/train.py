from pathlib import Path
import json
import warnings

import joblib
from sklearn.metrics import accuracy_score

from api_project.classical.models import get_models
from api_project.data_preprocessing.dataset import load_preprocessed_data


warnings.filterwarnings(
    "ignore",
    message="The `probability` parameter was deprecated.*",
    category=FutureWarning,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_DIR = PROJECT_ROOT / "models" / "classical"


def main() -> None:
    # Load all preprocessed data
    X, y, folds, _ = load_preprocessed_data("features")

    # Use folds 1-4 for training and fold 5 for testing
    train_mask = folds <= 4
    test_mask = folds == 5

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]

    # Load tuning results
    tuning_path = RESULTS_DIR / "classical_tuning.json"

    with open(tuning_path, "r") as f:
        tuning_results = json.load(f)

    models = get_models()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, config in models.items():
        best_params = tuning_results[model_name]["best_params"]

        print()
        print("=" * 60)
        print(f"Training final {model_name}")
        print(f"Parameters: {best_params}")
        print("=" * 60)

        model = config["model"]
        model.set_params(**best_params)

        model.fit(
            X_train,
            y_train,
        )

        y_pred = model.predict(X_test)

        test_accuracy = accuracy_score(
            y_test,
            y_pred,
        )

        print(f"Test accuracy: {test_accuracy:.4f}")

        model_path = MODEL_DIR / f"{model_name}.joblib"

        joblib.dump(
            model,
            model_path,
        )

        print(f"Saved to: {model_path}")


if __name__ == "__main__":
    main()
