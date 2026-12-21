from pathlib import Path
import json
import warnings

from sklearn.model_selection import RandomizedSearchCV, PredefinedSplit

from api_project.classical.models import get_models
from api_project.data_preprocessing.dataset import load_preprocessed_data


warnings.filterwarnings(
    "ignore",
    message="The `probability` parameter was deprecated.*",
    category=FutureWarning,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    # Load all preprocessed data
    X, y, folds, _ = load_preprocessed_data("features")

    # Only use the first 4 folds for hyperparameter tuning
    dev_mask = folds <= 4

    X_dev = X[dev_mask]
    y_dev = y[dev_mask]
    fold_ids = folds[dev_mask]

    cv = PredefinedSplit(test_fold=fold_ids - 1)
    models = get_models()
    results = {}

    best_model_name = None
    best_cv_accuracy = -1.0

    for model_name, config in models.items():
        print()
        print("=" * 60)
        print(f"Tuning: {model_name}")
        print("=" * 60)

        # Perform hyperparameter optimization using 4-fold CV
        search = RandomizedSearchCV(
            estimator=config["model"],
            param_distributions=config["params"],
            n_iter=100,
            scoring="accuracy",
            cv=cv,
            n_jobs=-1,
            random_state=42,
            refit=False,
        )

        search.fit(X_dev, y_dev)

        # Get the best configuration and its CV performance
        best_params = search.best_params_
        mean_accuracy = float(search.best_score_)
        std_accuracy = float(
            search.cv_results_["std_test_score"][search.best_index_]
        )

        results[model_name] = {
            "best_params": best_params,
            "cv_mean_accuracy": mean_accuracy,
            "cv_std_accuracy": std_accuracy,
        }

        print(f"Best parameters: {best_params}")
        print(f"Mean CV accuracy: {mean_accuracy:.4f}")
        print(f"Std CV accuracy:  {std_accuracy:.4f}")

        # Track the overall best model
        if mean_accuracy > best_cv_accuracy:
            best_cv_accuracy = mean_accuracy
            best_model_name = model_name

    # Store the best model
    results["overall_best"] = {
        "model": best_model_name,
        "best_params": results[best_model_name]["best_params"],
        "cv_mean_accuracy": best_cv_accuracy,
    }

    print()
    print("=" * 60)
    print("OVERALL BEST MODEL")
    print("=" * 60)
    print(f"Model: {best_model_name}")
    print(f"Parameters: {results[best_model_name]['best_params']}")
    print(f"Mean CV accuracy: {best_cv_accuracy:.4f}")

    # Save tuning results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RESULTS_DIR / "classical_tuning.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
